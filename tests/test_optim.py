"""Optimizer tests on CPU: the orthogonalization math, the parameter groups, that it actually trains,
that checkpoints resume exactly, and that 2-process training matches 1-process training."""

import io
import math

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from ashlm.model import GPT, ModelConfig
from ashlm.optim import MuonAdamW, build_optimizer, orthogonalize

VOCAB = 300


def tiny_model() -> GPT:
    torch.manual_seed(0)
    model = GPT(ModelConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=VOCAB, sequence_len=32,
                            short_window=6))
    model.init_weights()
    return model


def fixed_batch(seed: int = 0, batch_size: int = 4, seq_len: int = 32):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, VOCAB, (batch_size, seq_len + 1), generator=g)
    return tokens[:, :-1], tokens[:, 1:]


def train_step(model, optimizer, batch) -> float:
    loss = model(*batch)
    loss.backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    return loss.item()


# ----- the math -----

def test_orthogonalize_tall_and_wide():
    """Muon+ makes the norm exact; the singular values must all be pushed near 1 (not exactly)."""
    torch.manual_seed(0)
    for m, n in [(96, 32), (32, 96), (48, 48)]:
        g = torch.randn(m, n)
        g[0] *= 100  # one huge row, the case MuonEq row equilibration is there for
        out = orthogonalize(g)
        assert out.shape == g.shape and out.dtype == g.dtype
        assert math.isclose(out.norm().item(), math.sqrt(min(m, n)), rel_tol=1e-5)
        s = torch.linalg.svdvals(out)
        assert s.min() > 0.3 and s.max() < 1.7, (m, n, s.min().item(), s.max().item())


def test_orthogonalize_is_per_matrix_on_stacks():
    """A stack (K, m, n) must be orthogonalized matrix by matrix, never mixed together."""
    torch.manual_seed(0)
    g = torch.randn(3, 40, 24)
    stacked = orthogonalize(g)
    for k in range(3):
        torch.testing.assert_close(stacked[k], orthogonalize(g[k]))


# ----- parameter groups -----

def test_every_parameter_in_exactly_one_group():
    model = tiny_model()
    optimizer = build_optimizer(model)
    seen = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert sorted(seen) == sorted(id(p) for p in model.parameters())
    muon_params = set()
    for group in optimizer.param_groups:
        assert group["initial_lr"] == group["lr"]
        if group["kind"] == "muon":
            assert len({p.shape for p in group["params"]}) == 1
            muon_params |= {id(p) for p in group["params"]}
    assert muon_params == {id(p) for p in model.blocks.parameters()}  # Muon = exactly the block matrices


# ----- it trains -----

def test_memorizes_one_batch():
    model = tiny_model()
    optimizer = build_optimizer(model)
    batch = fixed_batch()
    losses = [train_step(model, optimizer, batch) for _ in range(100)]
    print(f"\nloss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert math.isclose(losses[0], math.log(VOCAB), rel_tol=0.05)
    assert losses[-1] < 0.25 * losses[0]


# ----- checkpoints -----

def test_state_dict_round_trip_is_exact():
    """Save after 3 steps, restore into a fresh model + optimizer: step 4 must be bitwise identical."""
    model = tiny_model()
    optimizer = build_optimizer(model)
    for i in range(3):
        train_step(model, optimizer, fixed_batch(i))
    saved = io.BytesIO()  # through real serialization, as a checkpoint file would be
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, saved)
    train_step(model, optimizer, fixed_batch(3))

    saved.seek(0)
    checkpoint = torch.load(saved)
    resumed = tiny_model()
    resumed.load_state_dict(checkpoint["model"])
    resumed_optimizer = build_optimizer(resumed)
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    train_step(resumed, resumed_optimizer, fixed_batch(3))

    for (name, a), b in zip(model.named_parameters(), resumed.parameters()):
        assert torch.equal(a, b), name


# ----- multi-process -----

# Shapes chosen to exercise the sharding edge cases with 2 ranks: a Muon group of 3 (odd: padded to 4,
# rank 1 owns one real matrix plus padding), a Muon group of 1 (rank 1 owns nothing), a square group of
# 2 (splits evenly), plus AdamW params of several ranks.
ADAMW_SHAPES = [(5,), (6, 4), (1,)]
MUON_SHAPES = [[(12, 5)] * 3, [(5, 12)], [(6, 6)] * 2]


def make_params() -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    shapes = ADAMW_SHAPES + [s for group in MUON_SHAPES for s in group]
    return [torch.randn(s, generator=g).requires_grad_() for s in shapes]


def make_optimizer(params) -> MuonAdamW:
    n = len(ADAMW_SHAPES)
    groups = [dict(kind="adamw", params=params[:n], lr=0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.1)]
    for group_shapes in MUON_SHAPES:
        groups.append(dict(kind="muon", params=params[n : n + len(group_shapes)], lr=0.02, momentum=0.95,
                           ns_steps=5, beta2=0.9, weight_decay=0.2))
        n += len(group_shapes)
    return MuonAdamW(groups)


def rank_grads(rank: int, step: int, params) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(1000 * step + rank)
    return [torch.randn(p.shape, generator=g) for p in params]


NUM_STEPS = 3  # more than one, so momentum and second-moment state are exercised too


def distributed_worker(rank: int, world_size: int, init_file: str, out_dir: str):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        params = make_params()
        optimizer = make_optimizer(params)
        for step in range(NUM_STEPS):
            for p, g in zip(params, rank_grads(rank, step, params)):
                p.grad = g
            optimizer.step()
        torch.save([p.detach() for p in params], f"{out_dir}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_two_processes_match_one_process(tmp_path):
    world_size = 2
    mp.spawn(distributed_worker, args=(world_size, str(tmp_path / "init"), str(tmp_path)), nprocs=world_size)
    results = [torch.load(tmp_path / f"rank{r}.pt") for r in range(world_size)]

    # One process, fed the average of the ranks' gradients, is what both ranks must reproduce.
    params = make_params()
    optimizer = make_optimizer(params)
    for step in range(NUM_STEPS):
        per_rank = [rank_grads(r, step, params) for r in range(world_size)]
        for i, p in enumerate(params):
            p.grad = torch.stack([grads[i] for grads in per_rank]).mean(0)
        optimizer.step()

    for i, p in enumerate(params):
        assert torch.equal(results[0][i], results[1][i]), f"ranks disagree on param {i}"
        torch.testing.assert_close(results[0][i], p.detach(), rtol=1e-5, atol=1e-6, msg=f"param {i}")
    # And the step really did something (guards against a test that passes because nothing moved).
    assert not torch.equal(results[0][-1], make_params()[-1])
