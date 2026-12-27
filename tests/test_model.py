"""Model tests on CPU with a tiny configuration: each checks a property a subtle bug would break."""

import math

import pytest
import torch

from ashlm.attention import attend
from ashlm.model import GPT, KVCache, ModelConfig

VOCAB = 300  # deliberately not a multiple of 64, to exercise vocab padding


def tiny_config(**overrides) -> ModelConfig:
    kwargs = dict(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=VOCAB, sequence_len=32, short_window=6)
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


def tiny_model(randomize: bool = False, **overrides) -> GPT:
    torch.manual_seed(0)
    model = GPT(tiny_config(**overrides))
    model.init_weights()
    if randomize:  # zero-initialized projections make blocks no-ops; randomize to exercise every path
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(std=0.1)
    return model.eval()


# ----- the d26 recipe -----

def test_d26_shape():
    c = ModelConfig.from_depth(26)
    assert (c.n_layer, c.n_embd, c.n_head, c.head_dim, c.short_window) == (26, 1664, 13, 128, 512)


def test_d26_parameter_counts():
    with torch.device("meta"):  # shapes only, no memory: we can "build" 1.68B parameters instantly
        model = GPT(ModelConfig.from_depth(26))
    n = model.param_counts()
    C, V = 1664, 32768
    ve_gates = 13 * (12 * 13)  # 13 layers with value embeddings, each a 12 -> 13 gate
    assert n["blocks"] == 26 * 12 * C * C + ve_gates
    assert n["value_embeds"] == 13 * V * C
    assert n["embedding"] == n["lm_head"] == V * C
    print(f"\nd26: total {n['total'] / 1e9:.3f}B, blocks + lm_head {(n['blocks'] + n['lm_head']) / 1e6:.1f}M")
    assert sum(w < 0 for w in model.windows) == 7  # layers 3, 7, 11, 15, 19, 23 and the last (25)


# ----- behaviour -----

def test_output_shapes():
    logits = tiny_model()(torch.randint(0, VOCAB, (2, 16)))
    assert logits.shape == (2, 16, VOCAB)  # padding (300 -> 320) is cropped away


def test_initial_loss_is_ln_vocab():
    """With the tiny output-head init every token is about equally likely: loss = ln(vocab)."""
    idx = torch.randint(0, VOCAB, (4, 32))
    loss = tiny_model()(idx, targets=idx)
    assert abs(loss.item() - math.log(VOCAB)) < 0.02


def test_ignore_index():
    model = tiny_model(randomize=True)
    idx = torch.randint(0, VOCAB, (2, 16))
    targets = idx.clone()
    targets[:, 8:] = -1  # e.g. SFT: don't learn to predict the user's words
    per_token = model(idx, targets=idx, loss_reduction="none").view(2, 16)
    assert torch.allclose(model(idx, targets=targets), per_token[:, :8].mean(), atol=1e-6)


def test_causality():
    """Changing token 10 must not change any prediction before position 10."""
    model = tiny_model(randomize=True)
    a = torch.randint(0, VOCAB, (1, 20))
    b = a.clone()
    b[0, 10] = (b[0, 10] + 1) % VOCAB
    la, lb = model(a), model(b)
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-5)
    assert not torch.allclose(la[:, 10:], lb[:, 10:], atol=1e-5)


def test_sliding_window():
    """With window 3, position i only sees positions i-3 .. i."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 12, 2, 8) for _ in range(3))
    k2, v2 = k.clone(), v.clone()
    k2[:, 2] += 1.0
    v2[:, 2] += 1.0  # disturb position 2
    y1, y2 = attend(q, k, v, window=3), attend(q, k2, v2, window=3)
    changed = [not torch.allclose(y1[:, i], y2[:, i], atol=1e-6) for i in range(12)]
    assert changed == [i in (2, 3, 4, 5) for i in range(12)]


@pytest.mark.parametrize("chunks", [[16], [5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [5, 3, 1, 4, 3]])
def test_kv_cache_matches_full_forward(chunks):
    """Generating token by token with the cache must give exactly the logits of one full pass.

    Covers the rotary offset, cached attention with sliding windows, and smear across calls.
    """
    model = tiny_model(randomize=True)
    idx = torch.randint(0, VOCAB, (2, sum(chunks)))
    full = model(idx)
    cache = KVCache(model.config, batch_size=2, max_len=32, device="cpu", dtype=torch.float32)
    pieces, start = [], 0
    for n in chunks:
        pieces.append(model(idx[:, start : start + n], kv_cache=cache))
        start += n
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-4)


def test_meta_device_init():
    """The big-model path: declare on meta, allocate, then initialize."""
    with torch.device("meta"):
        model = GPT(tiny_config())
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, VOCAB, (2, 32))
    loss = model(idx, targets=idx)
    assert torch.isfinite(loss) and abs(loss.item() - math.log(VOCAB)) < 0.02


def test_can_memorize_a_batch():
    """The classic sanity check: if a model can't overfit one batch, something is broken."""
    model = tiny_model().train()
    idx = torch.randint(0, VOCAB, (4, 33))
    x, y = idx[:, :-1], idx[:, 1:]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(150):
        loss = model(x, targets=y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"could not memorize: loss {loss.item():.3f}"
