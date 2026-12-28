"""Engine tests on CPU: the calculator's safety, cached decoding vs a naive loop, sampling, tool injection."""

import pytest
import torch
import torch.nn as nn

from ashlm.engine import Engine, calculator
from ashlm.model import GPT, ModelConfig
from ashlm.tokenizer import Tokenizer
from tests.test_tokenizer import CORPUS, VOCAB

# ----- calculator -----


@pytest.mark.parametrize("expr, want", [
    ("6*7", "42"), ("48/2", "24"), ("2+3*4", "14"), ("(2+3)*4", "20"), ("-5+2", "-3"), ("+-3", "-3"),
    ("7//2", "3"), ("7%3", "1"), ("2**10", "1024"), ("1/3", "0.3333333333"), ("0.1+0.2", "0.3"),
    ("2.5*2", "5"), ("10/4", "2.5"), ("2**-1", "0.5"), (" 3 + 4 ", "7"),
    ("'strawberry'.count('r')", "3"), ('"banana".count("an")', "2"),
])
def test_calculator_computes(expr, want):
    assert calculator(expr) == want


@pytest.mark.parametrize("expr", [
    "x + 1", "__import__('os')", "open('f')", "'abc'.upper()", "'abc'.count(x)", "abc.count('a')",
    "'abc'.count('a', 1)", "(1).bit_length()", "[1, 2]", "(1, 2)", "lambda: 1", "[i for i in range(3)]",
    "True + 1", "1 < 2", "9**9**9", "10**200", "2**101", "1/0", "1//0", "1%0", "(-8)**0.5", "1e308*10",
    "", "1 +", "print(1)", "'a' * 3",
])
def test_calculator_refuses(expr):
    assert calculator(expr) is None


# ----- engine with a tiny real model -----


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.train(iter(CORPUS), VOCAB)


@pytest.fixture(scope="module")
def model(tok) -> GPT:
    torch.manual_seed(0)
    config = ModelConfig(n_layer=2, n_embd=64, n_head=2, n_kv_head=2, vocab_size=tok.vocab_size,
                         sequence_len=128, short_window=8)  # a short window, so the cached path uses it
    with torch.device("meta"):
        m = GPT(config)
    m.to_empty(device="cpu")
    m.init_weights()
    with torch.no_grad():  # init zeroes the output projections; randomize so every path matters
        for p in m.parameters():
            p.normal_(std=0.1)
    return m


def naive_greedy(model, ids, n):
    """Recompute the whole sequence every step, no cache: slow but obviously right."""
    ids = list(ids)
    for _ in range(n):
        with torch.no_grad():
            ids.append(int(model(torch.tensor([ids]))[0, -1].argmax()))
    return ids[-n:]


def test_greedy_matches_naive_loop(model, tok):
    prompt = tok.encode("The cat sat on the", bos=True)
    model.train()  # the engine must switch to eval for generation and restore the mode after
    completions, masks = Engine(model, tok).generate_batch(prompt, max_tokens=20, temperature=0)
    assert model.training
    model.eval()
    want = naive_greedy(model, prompt, 20)
    stop = next((i for i, t in enumerate(want) if t in (tok.bos_id, tok.special_id("<|assistant_end|>"))), None)
    assert completions[0] == (want if stop is None else want[: stop + 1])
    assert masks[0] == [0] * len(completions[0])


def test_multi_sample_greedy_rows_are_identical(model, tok):
    """Checks the cache copy: every row must continue exactly like a single-sample run."""
    prompt = tok.encode("Natalia sold clips", bos=True)
    engine = Engine(model, tok)
    single, _ = engine.generate_batch(prompt, max_tokens=20, temperature=0)
    rows, _ = engine.generate_batch(prompt, num_samples=4, max_tokens=20, temperature=0)
    assert rows == single * 4


def test_seed_makes_sampling_reproducible(model, tok):
    prompt = tok.encode("def add(a, b):", bos=True)
    engine = Engine(model, tok)
    run = lambda seed, **kw: engine.generate_batch(prompt, num_samples=4, max_tokens=16, temperature=1.0, seed=seed, **kw)[0]
    a, b, c = run(1), run(1), run(2)
    assert a == b and a != c
    assert len({tuple(r) for r in a}) > 1  # rows sample independently
    assert run(1, top_k=5) == run(1, top_k=5)
    for row in a + c:
        assert len(row) <= 16 and all(0 <= t < tok.vocab_size for t in row)


def test_complete_returns_one_text_per_sample(model, tok):
    texts = Engine(model, tok).complete([{"role": "user", "content": "hi"}], num_samples=3, max_tokens=8, seed=0)
    assert len(texts) == 3 and all(isinstance(t, str) for t in texts)


# ----- tool injection with a scripted model -----


class ScriptedModel(nn.Module):
    """Pretends to be a GPT that always predicts `script[i]` for completion position i.

    It reads the position from the KV cache (and advances it, like the real model), so the script is
    indexed by absolute position: where the engine injects tokens, the script's entries are ignored.
    """

    def __init__(self, script, prompt_len, vocab_size):
        super().__init__()
        self.config = ModelConfig(n_layer=1, n_embd=8, n_head=1, n_kv_head=1, vocab_size=vocab_size)
        self.dummy = nn.Parameter(torch.zeros(1))  # so the engine can find the device
        self.script, self.prompt_len, self.vocab_size = script, prompt_len, vocab_size

    def forward(self, idx, kv_cache):
        B, T = idx.shape
        i = kv_cache.pos + T - self.prompt_len  # completion index being predicted
        kv_cache.advance(T)
        logits = torch.zeros(B, T, self.vocab_size + 64)  # wider than the tokenizer, like a padded vocab
        logits[:, :, self.vocab_size:] = 1e4  # padded ids must never be sampled
        logits[:, -1, self.script[i] if i < len(self.script) else 0] = 100.0
        return logits


def test_calculator_result_is_injected(tok):
    sid = tok.special_id
    text = lambda s: tok.encode(s)
    injected = [sid("<|output_start|>"), *text("42"), sid("<|output_end|>")]
    expected = [*text("The cat"), sid("<|python_start|>"), *text("6*7"), sid("<|python_end|>"), *injected,
                *text(" sat"), sid("<|assistant_end|>")]
    # The model "wants" token 7 where the output goes: proves those tokens are forced, not sampled.
    script = [7 if i in range(expected.index(injected[0]), expected.index(injected[-1]) + 1) else t
              for i, t in enumerate(expected)] + [5] * 10
    prompt = tok.encode("hi", bos=True)
    engine = Engine(ScriptedModel(script, len(prompt), tok.vocab_size), tok)
    rows, masks = engine.generate_batch(prompt, num_samples=2, max_tokens=50, temperature=1.0, seed=0)
    start = expected.index(injected[0])
    want_mask = [0] * start + [1] * len(injected) + [0] * (len(expected) - start - len(injected))
    assert rows == [expected, expected]  # stopped at <|assistant_end|>, sampling resumed after the output
    assert masks == [want_mask, want_mask]

    steps = list(engine.generate(prompt, num_samples=1, max_tokens=50, temperature=0))
    assert len(steps) == len(expected)  # generate stops once every row has ended


def test_invalid_tool_call_injects_nothing(tok):
    sid = tok.special_id
    expected = [sid("<|python_start|>"), *tok.encode("6*x"), sid("<|python_end|>"), *tok.encode(" ok"),
                sid("<|assistant_end|>")]
    prompt = tok.encode("hi", bos=True)
    rows, masks = Engine(ScriptedModel(expected, len(prompt), tok.vocab_size), tok).generate_batch(
        prompt, max_tokens=50, temperature=0)
    assert rows == [expected] and masks == [[0] * len(expected)]
