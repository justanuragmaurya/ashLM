"""RL step pieces on a tiny model (offline, CPU): masking, advantages, and that the update moves
probability toward rewarded answers and away from unrewarded ones."""

import random

import pytest
import torch

from ashlm.model import GPT, ModelConfig
from ashlm.rl import Rollout, policy_gradient_loss, training_batch
from ashlm.tokenizer import Tokenizer

WORDS = "the cat dog sat on a mat log ran fast slow red blue big small and then it was".split()


@pytest.fixture(scope="module")
def tok():
    rng = random.Random(0)
    return Tokenizer.train(iter(" ".join(rng.choice(WORDS) for _ in range(50)) for _ in range(200)), vocab_size=320)


def tiny_model(vocab: int) -> GPT:
    torch.manual_seed(0)
    cfg = ModelConfig(n_layer=2, n_embd=64, n_head=2, n_kv_head=2, vocab_size=vocab, sequence_len=64)
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device="cpu")
    model.init_weights()
    return model


def test_advantages_are_reward_minus_mean():
    r = Rollout([1], [[2]] * 4, [[0]] * 4, [""] * 4, [1.0, 0.0, 0.0, 1.0])
    assert r.advantages == [0.5, -0.5, -0.5, 0.5]
    assert Rollout([1], [[2]] * 2, [[0]] * 2, ["", ""], [1.0, 1.0]).advantages == [0.0, 0.0]  # nothing to learn


def test_training_batch_grades_only_sampled_tokens(tok):
    prompt = [tok.bos_id, 5, 6, 7]
    completions = [[10, 11, 12, 13], [20, 21]]
    forced = [[0, 1, 1, 0], [0, 0]]  # tokens 11, 12 were injected by the calculator
    r = Rollout(prompt, completions, forced, ["", ""], [1.0, 0.0])
    inputs, targets, adv = training_batch(r, pad_id=tok.bos_id, device="cpu")
    assert inputs.shape == targets.shape == (2, len(prompt) + 4 - 1)
    # row 0: targets are the shifted sequence; prompt positions and injected tokens are -1
    assert targets[0].tolist() == [-1, -1, -1, 10, -1, -1, 13]
    # row 1: shorter answer, so its tail is padding, also -1
    assert targets[1].tolist() == [-1, -1, -1, 20, 21, -1, -1]
    assert adv.tolist() == [0.5, -0.5]


def test_update_moves_probability_toward_reward(tok):
    model = tiny_model(tok.vocab_size)
    prompt = [tok.bos_id] + tok.encode("the cat")
    good, bad = tok.encode(" sat on a mat"), tok.encode(" ran fast slow")
    r = Rollout(prompt, [good, bad], [[0] * len(good), [0] * len(bad)], ["", ""], [1.0, 0.0])

    def logp(completion):
        ids = torch.tensor([prompt + completion])
        with torch.no_grad():
            nll = model(ids[:, :-1], targets=ids[:, 1:], loss_reduction="none").view(-1)
        return -nll[len(prompt) - 1:].sum().item()

    before = logp(good), logp(bad)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(5):
        inputs, targets, adv = training_batch(r, tok.bos_id, "cpu")
        loss = policy_gradient_loss(model, inputs, targets, adv, normalizer=int((targets >= 0).sum()))
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = logp(good), logp(bad)
    assert after[0] > before[0]  # the rewarded answer became more likely
    assert after[1] < before[1]  # the unrewarded one less likely


def test_zero_advantage_gives_zero_gradient(tok):
    model = tiny_model(tok.vocab_size)
    r = Rollout([tok.bos_id, 5], [[6, 7], [8]], [[0, 0], [0]], ["", ""], [1.0, 1.0])
    inputs, targets, adv = training_batch(r, tok.bos_id, "cpu")
    policy_gradient_loss(model, inputs, targets, adv, normalizer=3).backward()
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in model.parameters())
