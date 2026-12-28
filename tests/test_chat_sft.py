"""Chat rendering and the SFT loader, on a tiny tokenizer and made-up conversations (offline, CPU).

Every conversation has a unique id in its user message, so a batch can be taken apart again:
split rows at BOS and check that every conversation appears whole, exactly once, never cut.
"""

import random

import pytest
import torch

from ashlm.chat import render, render_prompt
from ashlm.sft_data import SFTLoader
from ashlm.tokenizer import Tokenizer

WORDS = "the cat dog sat on a mat log ran fast slow red blue big small and then it was".split()


@pytest.fixture(scope="module")
def tok():
    rng = random.Random(0)
    text = [" ".join(rng.choice(WORDS) for _ in range(50)) + " 0123456789 ?" for _ in range(200)]
    return Tokenizer.train(iter(text), vocab_size=320)


class FakeTask:
    def __init__(self, n: int, seed: int = 0):
        rng = random.Random(seed)
        self.rows = []
        for i in range(n):
            reply = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 40)))
            self.rows.append({"messages": [{"role": "user", "content": f"q{i} ?"},
                                           {"role": "assistant", "content": reply}]})

    def __len__(self):
        return len(self.rows)

    def get(self, i):
        return self.rows[i]


def test_render_masks_only_assistant(tok):
    msgs = [{"role": "user", "content": "the cat"}, {"role": "assistant", "content": "a dog"}]
    ids, mask = render(tok, msgs)
    assert ids[0] == tok.bos_id and mask[0] == 0
    start = ids.index(tok.special_id("<|assistant_start|>"))
    assert sum(mask[:start + 1]) == 0  # nothing up to and including <|assistant_start|> is graded
    assert all(mask[start + 1:])  # the reply and <|assistant_end|> are
    assert ids[-1] == tok.special_id("<|assistant_end|>")


def test_render_tool_output_not_graded(tok):
    msgs = [{"role": "user", "content": "1 ?"}, {"role": "assistant", "content": [
        {"type": "python", "text": "6*7"}, {"type": "python_output", "text": "42"}, {"type": "text", "text": "ok"}]}]
    ids, mask = render(tok, msgs)
    out_start, out_end = ids.index(tok.special_id("<|output_start|>")), ids.index(tok.special_id("<|output_end|>"))
    assert sum(mask[out_start:out_end + 1]) == 0
    assert mask[ids.index(tok.special_id("<|python_end|>"))] == 1


def test_system_message_merged(tok):
    ids, _ = render(tok, [{"role": "system", "content": "be red"}, {"role": "user", "content": "the cat"}])
    assert tok.decode(ids) == "<|bos|><|user_start|>be red\n\nthe cat<|user_end|>"


def test_render_prompt_drops_answer(tok):
    msgs = [{"role": "user", "content": "q ?"}, {"role": "assistant", "content": "the cat"}]
    assert tok.decode(render_prompt(tok, msgs)).endswith("<|user_end|><|assistant_start|>")


def split_rows(tok, inputs, targets):
    """Rows -> list of (conversation token lists) using BOS; also returns graded-target counts."""
    pieces = []
    for row_in, row_t in zip(inputs.tolist(), targets.tolist()):
        full = row_in + [row_t[-1] if row_t[-1] >= 0 else tok.bos_id]
        current = None
        for t in full:
            if t == tok.bos_id:
                current = [t]
                pieces.append(current)
            else:
                current.append(t)
    return pieces


@pytest.mark.parametrize("world_size", [1, 2])
def test_loader_one_epoch_every_conversation_whole_once(tok, world_size):
    task, T = FakeTask(60), 64
    expected = {tuple(render(tok, task.get(i)["messages"])[0]) for i in range(len(task))}
    seen = []
    for rank in range(world_size):
        loader = SFTLoader(tok, task, batch_size=3, seq_len=T, rank=rank, world_size=world_size, buffer_size=8)
        while not loader.exhausted:
            x, y = next(loader)
            assert x.shape == y.shape == (3, T)
            for piece in split_rows(tok, x, y):
                # padding is a run of BOS tokens, i.e. one-token pieces; real conversations are longer
                if len(piece) > 1:
                    seen.append(tuple(piece))
        assert loader.progress == 1.0
    assert sorted(seen) == sorted(expected)  # all of them, whole, each exactly once


def test_loader_targets_masked(tok):
    task = FakeTask(20)
    x, y = next(SFTLoader(tok, task, batch_size=2, seq_len=64, buffer_size=4))
    graded = y[y >= 0]
    assert len(graded) > 0
    user_start = tok.special_id("<|user_start|>")
    assert not (y == user_start).any()  # user turns are never targets
    assert not (y == tok.bos_id).any()  # nor padding / BOS
    # every graded target equals the next input token (it's a shift by one)
    assert torch.equal(y[:, :-1][y[:, :-1] >= 0], x[:, 1:][y[:, :-1] >= 0])


def test_loader_loops_for_validation(tok):
    loader = SFTLoader(tok, FakeTask(5), batch_size=2, seq_len=64, buffer_size=2, loop=True)
    for _ in range(10):
        next(loader)
    assert not loader.exhausted
