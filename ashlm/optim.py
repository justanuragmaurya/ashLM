"""The optimizer: Muon for the transformer's weight matrices, AdamW for everything else.

Why two optimizers?
- AdamW scales each number's update by that number's own gradient history. That suits lookup tables
  (embeddings: only the rows of tokens in the batch get gradient), the output head, and the handful
  of scalar knobs (resid_lambdas, ...).
- Muon treats a weight matrix as a whole. It takes the (momentum-smoothed) gradient matrix and
  replaces it with the nearest *orthogonal* matrix: same "directions", but every direction gets an
  equal-sized step. Plain gradients are dominated by a few huge directions; orthogonalizing lets the
  rare directions learn too. For the hidden matrices of a transformer this trains measurably faster
  than AdamW, and it needs only one state buffer instead of two.

Multi-GPU design (deliberately simpler than nanochat's, at a small memory cost):
- There is NO DistributedDataParallel wrapper. Each GPU runs forward/backward on its own batch, and
  the gradients are averaged across GPUs here, inside `step()`.
- AdamW parameters: each gradient is all-reduced (averaged), then EVERY GPU does the same full AdamW
  update. Its state (exp_avg, exp_avg_sq) is therefore replicated on every GPU. That costs a few GB
  but needs no rules about how to slice tensors between GPUs.
- Muon parameters: Muon's orthogonalization is the expensive part, so it is split across GPUs. The
  K same-shaped matrices of a group are stacked; with N GPUs each GPU averages, updates and keeps
  momentum for only ceil(K/N) of them, then all GPUs swap their updated matrices so everyone ends up
  with all K. Muon's state is therefore sharded: each GPU stores 1/N of it.
- Every reduction is launched up front (asynchronously); the updates then run group by group while
  later reductions are still in flight, so communication overlaps computation.

Checkpoints: the stock `state_dict()` / `load_state_dict()` work. In multi-GPU runs every rank saves
its own file (the Muon state differs per rank) and must resume with the same number of GPUs.
"""

import torch
import torch.distributed as dist
from torch import Tensor

from ashlm.common import COMPUTE_DTYPE

# Polar Express coefficients (Amsel, Persson, Musco & Gower, arXiv 2505.16932): one (a, b, c) per
# iteration of X <- a*X + b*(X X^T) X + c*(X X^T)^2 X. Each odd polynomial pushes every singular value
# of X toward 1. The paper optimized the five polynomials as a sequence, so the early ones are
# aggressive (lift tiny singular values fast) and the late ones gentle (settle near 1 without overshoot).
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


# ----- the math, as plain functions (testable on their own) -----

def adamw_update(p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, step: Tensor, lr: Tensor,
                 beta1: Tensor, beta2: Tensor, eps: Tensor, weight_decay: Tensor) -> None:
    """One AdamW step on one parameter, in place. Hyperparameters are 0-D tensors (see MuonAdamW)."""
    # Embedding tables may be stored in bf16 (see GPT.init_weights). bf16 has only ~3 significant
    # digits: "1 - 0.995" or a tiny update added to a big weight would round to garbage. So upcast
    # everything to fp32, do the math there, and cast back once at the end.
    p32, g32 = p.float(), grad.float()
    m32, v32 = exp_avg.float(), exp_avg_sq.float()

    # Decoupled weight decay: shrink the weight directly, rather than adding wd*p to the gradient
    # (which Adam's per-coordinate scaling would then distort). Applied before the Adam update.
    p32.mul_(1 - lr * weight_decay)

    # Running averages of the gradient and its square. lerp_(x, w) means m = m + w*(x - m), i.e.
    # m = beta*m + (1-beta)*x.
    m32.lerp_(g32, 1 - beta1)
    v32.lerp_(g32.square(), 1 - beta2)

    # Both averages start at 0, so early on they are biased toward 0; dividing by (1 - beta^t)
    # undoes that (at step 1 it exactly recovers g and g^2).
    bias1 = 1 - beta1 ** step
    bias2 = 1 - beta2 ** step
    denom = (v32 / bias2).sqrt() + eps
    p32.add_(-(lr / bias1) * m32 / denom)

    # For fp32 tensors .float() returned the tensor itself, so the math above already happened in
    # place and these copies are no-ops. For bf16 ones they write the fp32 result back, rounded.
    p.copy_(p32)
    exp_avg.copy_(m32)
    exp_avg_sq.copy_(v32)


def orthogonalize(g: Tensor, ns_steps: int = 5) -> Tensor:
    """Approximately replace each matrix in g (shape (..., m, n)) by the nearest semi-orthogonal one.

    "Nearest semi-orthogonal" = keep the singular vectors, set every singular value to 1 (U V^T from
    the SVD U S V^T). An exact SVD is far too slow on a GPU, so instead we run a few matrix-multiply-
    only polynomial iterations (Polar Express) that push all singular values toward 1. They don't land
    exactly on 1 (roughly 0.7-1.2 after 5 steps), which in practice trains just as well.

    Returns a tensor with g's shape and dtype whose Frobenius norm is exactly sqrt(min(m, n)).
    """
    m, n = g.size(-2), g.size(-1)
    # On the GPU the iterations run in bf16: they are matmul-bound, and the result is only approximate
    # anyway. (fp16 would be unsafe here: its small exponent range overflows in X X^T.) On CPU: fp32.
    X = g.to(torch.bfloat16) if COMPUTE_DTYPE == torch.bfloat16 else g

    # MuonEq row equilibration: give every row the same norm (the average row norm), so no single
    # neuron with a huge gradient dominates. Better-conditioned input = iterations converge better.
    target_row_norm = X.float().norm(dim=(-2, -1), keepdim=True) / m ** 0.5
    row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target_row_norm / row_norm).to(X.dtype)

    # The iterations only converge when every singular value starts in [0, 1]. The largest singular
    # value is at most the Frobenius norm, so dividing by it (with 1% slack for bf16 rounding) is safe.
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)

    # Each iteration is X <- a*X + b*(X X^T)X + c*(X X^T)^2 X. Build the Gram matrix on the SMALL
    # side: for a tall matrix (m > n) X^T X is n x n, much cheaper than the m x m X X^T. Same result.
    for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
        if m > n:
            gram = X.mT @ X  # (n, n)
            X = a * X + X @ (b * gram + c * (gram @ gram))
        else:
            gram = X @ X.mT  # (m, m)
            X = a * X + (b * gram + c * (gram @ gram)) @ X
    X = X.to(g.dtype)

    # Muon+ renormalization: an exactly semi-orthogonal m x n matrix has min(m, n) singular values of
    # 1, so its Frobenius norm is sqrt(min(m, n)). The iterations under/overshoot a bit, so snap the
    # overall size to that exact value; the update size then no longer depends on how well they converged.
    current_norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return X * (min(m, n) ** 0.5 / current_norm).to(X.dtype)


def muon_update(grads: Tensor, params: Tensor, momentum_buffer: Tensor, second_moment: Tensor, momentum: Tensor,
                lr: Tensor, weight_decay: Tensor, beta2: Tensor, ns_steps: int, reduce_dim: int) -> None:
    """One Muon step on a stack of K same-shaped matrices: params, grads, momentum_buffer are (K, m, n).

    second_moment is NorMuon's factored variance estimate: (K, m, 1) per row (reduce_dim=-1) or
    (K, 1, n) per column (reduce_dim=-2). Updates params, momentum_buffer and second_moment in place.
    """
    # 1. Nesterov momentum. The buffer is a running average of gradients; the step uses a look-ahead
    #    blend of the fresh gradient and the buffer (Nesterov), which reacts faster than the buffer alone.
    mu = momentum.to(grads.dtype)
    momentum_buffer.lerp_(grads, 1 - mu)
    g = grads.lerp(momentum_buffer, mu)

    # 2. Orthogonalize (MuonEq -> Polar Express -> Muon+): all directions get equal-sized steps.
    g = orthogonalize(g, ns_steps)

    # 3. NorMuon variance reduction (arXiv 2510.05491). After orthogonalization some neurons (rows, or
    #    columns for wide matrices) still get consistently bigger updates than others. Track a running
    #    average of each neuron's mean squared update and divide by its square root - like Adam, but
    #    one number per neuron rather than per weight. Then rescale the whole matrix so its total norm
    #    is what it was before: this only redistributes the step between neurons, never resizes it.
    reduce_size = g.size(reduce_dim)
    v_mean = g.float().square().mean(dim=reduce_dim, keepdim=True)  # mean square per neuron
    norm_before = (v_mean.sum(dim=(-2, -1), keepdim=True) * reduce_size).sqrt()  # = ||g||_F
    second_moment.lerp_(v_mean.to(second_moment.dtype), 1 - beta2.to(second_moment.dtype))
    per_neuron_scale = second_moment.clamp_min(1e-10).rsqrt()
    norm_after = (v_mean * reduce_size * per_neuron_scale.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    g = g * (per_neuron_scale * (norm_before / norm_after.clamp_min(1e-10))).to(g.dtype)

    # 4. Cautious weight decay: only decay a weight when the update is already pushing it toward zero
    #    (update and weight have the same sign, so subtracting the update shrinks |w|). Decay then never
    #    fights the gradient's direction.
    lr, weight_decay = lr.to(g.dtype), weight_decay.to(g.dtype)
    agrees = (g * params) >= 0
    params.sub_(lr * g + lr * weight_decay * params * agrees)


# torch.compile fuses each function's dozens of small ops into a few GPU kernels. We only do it on CUDA:
# on a Mac CPU compiling is slow and unreliable, and the eager functions compute the same thing.
# dynamic=False: compile for the exact shapes seen (one graph per Muon shape group).
# fullgraph=True: error out rather than silently fall back to slow Python if something can't compile.
if torch.cuda.is_available():
    _adamw_kernel = torch.compile(adamw_update, dynamic=False, fullgraph=True)
    _muon_kernel = torch.compile(muon_update, dynamic=False, fullgraph=True)
else:
    _adamw_kernel, _muon_kernel = adamw_update, muon_update


# ----- the optimizer -----

def _hyperparameter() -> Tensor:
    return torch.tensor(0.0, dtype=torch.float32, device="cpu")


class MuonAdamW(torch.optim.Optimizer):
    """Muon + AdamW in one optimizer. Each param group has kind="adamw" or kind="muon".

    AdamW groups: lr, betas, eps, weight_decay.
    Muon groups:  lr, momentum, ns_steps, beta2, weight_decay; all params 2-D and the SAME shape
                  (they are stacked into one (K, m, n) tensor and updated together).
    """

    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        for group in self.param_groups:
            assert group["kind"] in ("adamw", "muon"), f"unknown group kind {group['kind']!r}"
            if group["kind"] == "muon":
                shapes = {p.shape for p in group["params"]}
                assert len(shapes) == 1 and len(next(iter(shapes))) == 2, f"a Muon group needs one 2-D shape, got {shapes}"
        # Hyperparameters are handed to the kernels as 0-D CPU tensors, refilled every step. A compiled
        # function treats a Python float as a constant baked into the graph, so a changing lr would
        # trigger a recompile every step; a tensor is an input, so the same graph is reused.
        self._step_t, self._lr_t, self._beta1_t, self._beta2_t = (_hyperparameter() for _ in range(4))
        self._eps_t, self._wd_t, self._momentum_t = (_hyperparameter() for _ in range(3))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if dist.is_available() and dist.is_initialized():
            rank, world_size = dist.get_rank(), dist.get_world_size()
        else:
            rank, world_size = 0, 1

        for group in self.param_groups:
            for p in group["params"]:
                assert p.grad is not None, "every parameter needs a gradient (ranks must agree on what to reduce)"

        # Phase 1: launch every gradient reduction, without waiting for any of them.
        pending = [self._launch_adamw_reduce(g, world_size) if g["kind"] == "adamw"
                   else self._launch_muon_reduce(g, world_size) for g in self.param_groups]
        # Phase 2: group by group, wait for that group's gradients, update, and (Muon) launch the gather
        # of updated weights. Later groups' reductions keep flowing while earlier groups compute.
        gathers = []
        for group, reduce_info in zip(self.param_groups, pending):
            if group["kind"] == "adamw":
                self._adamw_group_step(group, reduce_info)
            else:
                gathers.append(self._muon_group_step(group, reduce_info, rank, world_size))
        # Phase 3: wait for the updated Muon weights and copy them into the model's parameters.
        for handle, stacked, params in gathers:
            if handle is not None:
                handle.wait()
            for p, new_value in zip(params, stacked):  # stacked may have extra zero-padding rows at the end
                p.copy_(new_value)
        return loss

    # ----- AdamW -----

    def _launch_adamw_reduce(self, group: dict, world_size: int) -> list:
        """Average each gradient across ranks, in place. Returns the async handles (None on one rank)."""
        if world_size == 1:
            return [None] * len(group["params"])
        # ReduceOp.AVG works on NCCL and (verified, torch 2.9.1) on gloo too, so no SUM-then-divide.
        return [dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True) for p in group["params"]]

    def _adamw_group_step(self, group: dict, handles: list) -> None:
        self._lr_t.fill_(group["lr"])
        self._beta1_t.fill_(group["betas"][0])
        self._beta2_t.fill_(group["betas"][1])
        self._eps_t.fill_(group["eps"])
        self._wd_t.fill_(group["weight_decay"])
        for p, handle in zip(group["params"], handles):
            if handle is not None:
                handle.wait()
            state = self.state[p]
            if not state:
                state["step"] = 0
                # Same dtype as the parameter (bf16 for embeddings on GPU): halves their memory.
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            self._step_t.fill_(state["step"])
            _adamw_kernel(p, p.grad, state["exp_avg"], state["exp_avg_sq"], self._step_t, self._lr_t,
                          self._beta1_t, self._beta2_t, self._eps_t, self._wd_t)

    # ----- Muon -----

    @staticmethod
    def _muon_chunk_size(num_params: int, world_size: int) -> int:
        """How many of the group's matrices each rank owns: ceil(K / N)."""
        return -(-num_params // world_size)

    def _launch_muon_reduce(self, group: dict, world_size: int) -> dict:
        """Stack the K gradients; on N ranks, start averaging them so each rank receives only its chunk.

        reduce_scatter needs the stack to split evenly into N chunks, so it is zero-padded from K up to
        a multiple of N. Rank r receives (the average of) matrices r*chunk ... (r+1)*chunk - 1.
        """
        params = group["params"]
        grads = torch.stack([p.grad for p in params])  # (K, m, n)
        if world_size == 1:
            return dict(handle=None, grad_chunk=grads, buffer=None)
        chunk = self._muon_chunk_size(len(params), world_size)
        buffer = grads.new_zeros(chunk * world_size, *grads.shape[1:])
        buffer[: len(params)] = grads
        grad_chunk = grads.new_empty(chunk, *grads.shape[1:])
        handle = dist.reduce_scatter_tensor(grad_chunk, buffer, op=dist.ReduceOp.AVG, async_op=True)
        # `buffer` is kept: once the scatter is done it's free, and is reused to receive the gather.
        return dict(handle=handle, grad_chunk=grad_chunk, buffer=buffer)

    def _muon_group_step(self, group: dict, reduce_info: dict, rank: int, world_size: int):
        """Update the matrices this rank owns; returns (gather handle, stacked new values, params)."""
        params = group["params"]
        K, (m, n) = len(params), params[0].shape
        chunk = self._muon_chunk_size(K, world_size)
        first = rank * chunk
        num_owned = max(0, min(chunk, K - first))  # the last rank(s) may own fewer, or none

        # The group's state lives on its first parameter (an Optimizer keys state by parameter), and
        # covers only this rank's chunk. NorMuon's second moment is per row for tall/square matrices
        # (m >= n) and per column for wide ones: whichever side has more neurons gets its own scale.
        state = self.state[params[0]]
        reduce_dim = -1 if m >= n else -2
        if not state:
            state["momentum_buffer"] = params[0].new_zeros(chunk, m, n)
            state["second_moment"] = params[0].new_zeros((chunk, m, 1) if m >= n else (chunk, 1, n))
        assert state["momentum_buffer"].size(0) == chunk, "Muon state was saved with a different number of GPUs"

        if reduce_info["handle"] is not None:
            reduce_info["handle"].wait()

        if num_owned > 0:
            owned = torch.stack(params[first : first + num_owned])
            self._momentum_t.fill_(group["momentum"])
            self._beta2_t.fill_(group["beta2"])
            # A tall matrix (more outputs than inputs) gets a larger step: an orthogonal m x n matrix's
            # entries are ~1/sqrt(m) in size, so scale by sqrt(m/n) to keep per-input change comparable.
            self._lr_t.fill_(group["lr"] * max(1.0, m / n) ** 0.5)
            self._wd_t.fill_(group["weight_decay"])
            _muon_kernel(reduce_info["grad_chunk"][:num_owned], owned, state["momentum_buffer"][:num_owned],
                         state["second_moment"][:num_owned], self._momentum_t, self._lr_t, self._wd_t,
                         self._beta2_t, group["ns_steps"], reduce_dim)
        else:
            owned = params[0].new_zeros(0, m, n)

        if world_size == 1:
            return None, owned, params

        # Share the updated matrices: every rank contributes its chunk (zero-padded if it owns fewer),
        # and every rank receives the full padded stack, in rank order = the group's parameter order.
        updated_chunk = params[0].new_zeros(chunk, m, n)
        updated_chunk[:num_owned] = owned
        everything = reduce_info["buffer"]
        handle = dist.all_gather_into_tensor(everything, updated_chunk, async_op=True)
        return handle, everything, params


# ----- nanochat's tuned parameter groups, for our GPT -----

def build_optimizer(model, *, embedding_lr: float = 0.3, unembedding_lr: float = 0.008, matrix_lr: float = 0.02,
                    scalar_lr: float = 0.5, weight_decay: float = 0.28) -> MuonAdamW:
    """Assign every parameter of `model` (an ashlm.model.GPT) to an optimizer group.

    The learning rates and betas are nanochat's tuned values. Every group gets group["initial_lr"], so
    the training loop can set lr = initial_lr * schedule(step) without remembering the base values.
    """
    # The AdamW learning rates were tuned at width 768. Wider models get smaller steps, ~1/sqrt(width):
    # with more coordinates contributing to each output, the same per-weight step moves outputs more.
    dmodel_lr_scale = (model.config.n_embd / 768) ** -0.5

    def adamw(params, lr, betas, weight_decay):
        return dict(kind="adamw", params=list(params), lr=lr, betas=betas, eps=1e-10, weight_decay=weight_decay)

    groups = [
        adamw(model.lm_head.parameters(), unembedding_lr * dmodel_lr_scale, (0.8, 0.96), 0.01),
        adamw(model.wte.parameters(), embedding_lr * dmodel_lr_scale, (0.8, 0.995), 0.001),
        adamw(model.value_embeds.parameters(), embedding_lr * dmodel_lr_scale * 0.5, (0.8, 0.995), 0.01),
        adamw([model.resid_lambdas], scalar_lr * 0.01, (0.8, 0.95), 0.05),
        # x0_lambdas use a high beta1 (0.96): they're few, shared by every token, and their gradient
        # is noisy, so more smoothing helps.
        adamw([model.x0_lambdas], scalar_lr, (0.96, 0.95), 0.0),
        adamw([model.smear_gate.weight, model.smear_lambda, model.backout_lambda], 0.2, (0.8, 0.95), 0.0),
    ]

    # Every matrix inside the transformer blocks goes to Muon, one group per shape (Muon stacks a group's
    # matrices). Sorted so every rank builds the groups in the same order (the collectives must match up).
    matrices = list(model.blocks.parameters())
    for shape in sorted({tuple(p.shape) for p in matrices}):
        groups.append(dict(kind="muon", params=[p for p in matrices if tuple(p.shape) == shape], lr=matrix_lr,
                           momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay))

    # Every parameter in exactly one group: a forgotten parameter would silently never train.
    grouped = [id(p) for g in groups for p in g["params"]]
    assert len(grouped) == len(set(grouped)), "a parameter is in two optimizer groups"
    assert set(grouped) == {id(p) for p in model.parameters()}, "some parameter is in no optimizer group"

    optimizer = MuonAdamW(groups)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer
