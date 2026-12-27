"""The ashLM transformer.

A decoder-only transformer in the modern "speedrun" style:
- pre-norm RMSNorm with no learned weights; rotary position embeddings (RoPE); QK-norm
- ReLU-squared MLP; no biases; separate (untied) input embedding and output head
- sliding-window attention: 3 of every 4 layers see only the last 512 tokens
- value embeddings: every other layer adds a per-token vector to attention's values
- residual lambdas: each layer mixes the running state with the original embedding
- smear (previous token's embedding mixed in) and backout (mid-network state subtracted at the end)
- logit soft-cap at 15

Everything is derived from one number, the depth: d26 = 26 layers x 1664 wide, 13 heads of 128.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ashlm.attention import attend, attend_with_cache
from ashlm.common import COMPUTE_DTYPE

SOFTCAP = 15.0  # logits are squashed into (-15, 15)
ROPE_BASE = 100_000  # bigger base = slower rotations = long distances stay distinguishable
SMEAR_CHANNELS = 24  # the smear gate looks at the first 24 channels of the embedding
VE_GATE_CHANNELS = 12  # the value-embedding gate looks at the first 12 channels of its input


@dataclass
class ModelConfig:
    n_layer: int
    n_embd: int
    n_head: int
    n_kv_head: int
    vocab_size: int = 32768
    sequence_len: int = 2048
    window_pattern: str = "SSSL"  # tiled over layers: S = short window, L = full context
    short_window: int = -1  # -1 = default: a quarter of the context, rounded up to FA3's 128-token tile

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0 and self.n_head % self.n_kv_head == 0
        assert set(self.window_pattern) <= {"S", "L"}
        if self.short_window < 0:
            self.short_window = math.ceil(self.sequence_len / 4 / 128) * 128  # 2048 -> 512

    @classmethod
    def from_depth(cls, depth: int, aspect_ratio: int = 64, head_dim: int = 128, **kwargs) -> "ModelConfig":
        """The one-knob recipe: width = 64 x depth, rounded up to whole 128-wide heads."""
        width = math.ceil(depth * aspect_ratio / head_dim) * head_dim
        n_head = width // head_dim
        return cls(n_layer=depth, n_embd=width, n_head=n_head, n_kv_head=n_head, **kwargs)

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Rescale each vector to root-mean-square 1. No learned scale: it adds nothing at this size."""
    return F.rms_norm(x, (x.size(-1),))


def has_value_embedding(layer: int, n_layer: int) -> bool:
    """Every other layer, counted back from the last one (so the last layer always has one)."""
    return layer % 2 == (n_layer - 1) % 2


class Linear(nn.Linear):
    """A bias-free linear layer whose weight is stored in fp32 but used in the activations' dtype.

    The optimizer updates the fp32 "master" copy, so tiny updates aren't rounded away, while the
    matmul itself runs in bf16 on the GPU at full speed.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


def rotary_tables(seq_len: int, head_dim: int, device=None):
    """cos/sin tables for RoPE, shaped (1, seq_len, 1, head_dim/2) to broadcast over batch and heads.

    Channel pair c rotates at frequency base^(-2c/head_dim): the first pairs spin fast (fine,
    nearby positions), the last pairs barely move (coarse, far positions).
    """
    inv_freq = ROPE_BASE ** -(torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    angles = torch.outer(torch.arange(seq_len, dtype=torch.float32, device=device), inv_freq)
    return angles.cos()[None, :, None, :].to(COMPUTE_DTYPE), angles.sin()[None, :, None, :].to(COMPUTE_DTYPE)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each (first half, second half) channel pair of x by its position's angle."""
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, layer: int):
        super().__init__()
        self.layer = layer
        self.n_head, self.n_kv_head, self.head_dim = config.n_head, config.n_kv_head, config.head_dim
        self.c_q = Linear(config.n_embd, config.n_head * config.head_dim)
        self.c_k = Linear(config.n_embd, config.n_kv_head * config.head_dim)
        self.c_v = Linear(config.n_embd, config.n_kv_head * config.head_dim)
        self.c_proj = Linear(config.n_embd, config.n_embd)
        # One gate per KV head deciding how much of the value embedding to add.
        self.ve_gate = Linear(VE_GATE_CHANNELS, config.n_kv_head) if has_value_embedding(layer, config.n_layer) else None

    def forward(self, x, value_emb, cos, sin, window: int, kv_cache):
        B, T, _ = x.shape
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        if value_emb is not None:  # re-inject the token's identity into what attention reads out
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :VE_GATE_CHANNELS]))  # (B, T, n_kv_head), in (0, 3)
            v = v + gate.unsqueeze(-1) * value_emb.view(B, T, self.n_kv_head, self.head_dim)

        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        q, k = rms_norm(q) * 1.2, rms_norm(k) * 1.2  # QK-norm bounds the scores; 1.2 sharpens them back

        if kv_cache is None:
            y = attend(q, k, v, window)
        else:
            k_cache, v_cache = kv_cache.layer(self.layer)
            y = attend_with_cache(q, k, v, k_cache, v_cache, kv_cache.pos, kv_cache.seqlens, window)
        return self.c_proj(y.contiguous().view(B, T, -1))


class MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, config: ModelConfig, layer: int):
        super().__init__()
        self.attn = Attention(config, layer)
        self.mlp = MLP(config)

    def forward(self, x, value_emb, cos, sin, window, kv_cache):
        x = x + self.attn(rms_norm(x), value_emb, cos, sin, window, kv_cache)
        x = x + self.mlp(rms_norm(x))
        return x


class KVCache:
    """Keys and values of every token generated so far, so each new token costs one position, not T."""

    def __init__(self, config: ModelConfig, batch_size: int, max_len: int, device, dtype=COMPUTE_DTYPE):
        shape = (config.n_layer, batch_size, max_len, config.n_kv_head, config.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)  # FA3 wants it per row
        self.pos = 0
        self.prev_embedding = None  # for smear: the previous token's embedding

    def layer(self, i: int):
        return self.k[i], self.v[i]

    def advance(self, t: int):
        self.pos += t
        self.seqlens += t


class GPT(nn.Module):
    """Build on the meta device for big models, then `to_empty(device)` and `init_weights()`.

    __init__ only declares shapes; all values are set in init_weights(), in one readable place.
    """

    def __init__(self, config: ModelConfig, pad_vocab_to: int = 64):
        super().__init__()
        self.config = config
        L, C = config.n_layer, config.n_embd
        # Round the vocab up to a multiple of 64 (GPU-friendly); the extra rows are never used.
        self.padded_vocab = math.ceil(config.vocab_size / pad_vocab_to) * pad_vocab_to
        windows = [config.short_window if c == "S" else -1 for c in config.window_pattern]
        self.windows = [windows[i % len(windows)] for i in range(L)]
        self.windows[-1] = -1  # the last layer always sees the full context

        self.wte = nn.Embedding(self.padded_vocab, C)
        self.blocks = nn.ModuleList(Block(config, i) for i in range(L))
        self.value_embeds = nn.ModuleDict(
            {str(i): nn.Embedding(self.padded_vocab, config.n_kv_head * config.head_dim)
             for i in range(L) if has_value_embedding(i, L)}
        )
        self.lm_head = Linear(C, self.padded_vocab)
        self.resid_lambdas = nn.Parameter(torch.ones(L))
        self.x0_lambdas = nn.Parameter(torch.zeros(L))
        self.smear_gate = Linear(SMEAR_CHANNELS, 1)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(torch.zeros(1))
        # 10x the context, so generation never runs off the end of the table. Not saved in checkpoints.
        cos, sin = rotary_tables(10 * config.sequence_len, config.head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        """Every initial value, in one place. Values follow nanochat's tuned recipe."""
        C, L = self.config.n_embd, self.config.n_layer
        s = math.sqrt(3) / math.sqrt(C)  # uniform(-s, s) has std 1/sqrt(C), with no outliers

        nn.init.normal_(self.wte.weight, std=0.8)
        nn.init.normal_(self.lm_head.weight, std=0.001)  # near-uniform first predictions: loss = ln(vocab)
        for block in self.blocks:
            for w in (block.attn.c_q.weight, block.attn.c_k.weight, block.attn.c_v.weight):
                nn.init.uniform_(w, -s, s)
            nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
            # Output projections start at zero: every block initially adds nothing to the residual
            # stream, and "switches on" as it learns. A very stable start.
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.zeros_(block.mlp.c_proj.weight)
            if block.attn.ve_gate is not None:
                nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)
        for emb in self.value_embeds.values():
            nn.init.uniform_(emb.weight, -s, s)

        frac = torch.arange(L, dtype=torch.float32, device=self.resid_lambdas.device) / max(L - 1, 1)
        self.resid_lambdas.copy_(1.15 - 0.10 * frac)  # 1.15 at the first layer -> 1.05 at the last
        self.x0_lambdas.copy_(0.20 - 0.15 * frac)  # 0.20 -> 0.05: early layers lean more on the embedding
        nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)
        nn.init.zeros_(self.smear_lambda)  # smear starts off and only turns on if it helps
        nn.init.constant_(self.backout_lambda, 0.2)

        self.cos, self.sin = rotary_tables(10 * self.config.sequence_len, self.config.head_dim, self.wte.weight.device)
        # Embedding tables are pure lookups: keeping them in bf16 halves their memory (and their
        # optimizer state's). On CPU COMPUTE_DTYPE is fp32, so this does nothing there.
        self.wte.to(COMPUTE_DTYPE)
        self.value_embeds.to(COMPUTE_DTYPE)

    def _smear(self, x: torch.Tensor, kv_cache) -> torch.Tensor:
        """Add a gated fraction of the previous token's embedding to each token's embedding."""
        gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[..., :SMEAR_CHANNELS]))  # (B, T, 1)
        prev = None if kv_cache is None else kv_cache.prev_embedding
        if kv_cache is not None:
            kv_cache.prev_embedding = x[:, -1:]  # remembered for the next call
        if prev is None:  # start of a sequence: the first token has no previous token
            return torch.cat([x[:, :1], x[:, 1:] + gate[:, 1:] * x[:, :-1]], dim=1)
        # continuing a cached sequence: the first token's previous token is the cached one
        return x + gate * torch.cat([prev, x[:, :-1]], dim=1)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, kv_cache: KVCache | None = None,
                loss_reduction: str = "mean"):
        """idx: (B, T) token IDs. Returns the loss if targets are given (-1 = ignore), else logits."""
        B, T = idx.shape
        start = 0 if kv_cache is None else kv_cache.pos
        assert start + T <= self.cos.size(1), "sequence longer than the rotary table"
        cos, sin = self.cos[:, start : start + T], self.sin[:, start : start + T]

        x = rms_norm(self.wte(idx).to(COMPUTE_DTYPE))
        x = self._smear(x, kv_cache)
        x0 = x  # the clean embedding every layer can reach back to
        middle = self.config.n_layer // 2
        x_middle = x
        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos, sin, self.windows[i], kv_cache)
            if i == middle:
                x_middle = x
        if kv_cache is not None:
            kv_cache.advance(T)

        x = rms_norm(x - self.backout_lambda.to(x.dtype) * x_middle)
        logits = self.lm_head(x)[..., : self.config.vocab_size].float()  # fp32 for a stable softmax
        logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1,
                               reduction=loss_reduction)

    # ----- accounting -----

    def param_counts(self) -> dict[str, int]:
        counts = {
            "embedding": self.wte.weight.numel(),
            "value_embeds": sum(p.numel() for p in self.value_embeds.parameters()),
            "blocks": sum(p.numel() for p in self.blocks.parameters()),
            "lm_head": self.lm_head.weight.numel(),
            "scalars": sum(p.numel() for p in (self.resid_lambdas, self.x0_lambdas, self.smear_gate.weight,
                                               self.smear_lambda, self.backout_lambda)),
        }
        counts["total"] = sum(counts.values())
        assert counts["total"] == sum(p.numel() for p in self.parameters())
        counts["matmul"] = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))
        return counts

    def flops_per_token(self) -> float:
        """Training FLOPs per token: 6 per matmul weight (2 forward + 4 backward), plus attention.

        Attention scores and the weighted sum cost 12 x heads x head_dim x (positions looked at)
        per layer; sliding-window layers look at fewer positions, which is where they save.
        """
        c = self.config
        attn = sum(12 * c.n_head * c.head_dim * (c.sequence_len if w < 0 else min(w, c.sequence_len))
                   for w in self.windows)
        return 6 * self.param_counts()["matmul"] + attn
