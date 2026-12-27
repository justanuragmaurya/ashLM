"""Checkpoint tests: completeness marker, pruning, AdamW de-duplication across ranks, model reload."""

import os

import torch

from ashlm import checkpoint
from ashlm.model import GPT, ModelConfig


def tiny():
    torch.manual_seed(0)
    model = GPT(ModelConfig(n_layer=2, n_embd=32, n_head=2, n_kv_head=2, vocab_size=100, sequence_len=16,
                            short_window=4))
    model.init_weights()
    # Two groups labelled like our real optimizer's: "adamw" state is replicated, "muon" state is per-rank.
    params = list(model.parameters())
    opt = torch.optim.AdamW([{"params": params[:3], "kind": "adamw"}, {"params": params[3:], "kind": "muon"}])
    idx = torch.randint(0, 100, (2, 16))
    model(idx, targets=idx).backward()
    opt.step()
    return model, opt


def save_both_ranks(d, step, model, opt, keep=1):
    """Simulate a 2-GPU save without real processes: rank 1 first, then rank 0 writes the marker."""
    checkpoint.save(d, step, model, opt, meta={"note": "test"}, rank=1, keep=keep)
    checkpoint.save(d, step, model, opt, meta={"note": "test"}, rank=0, keep=keep)


def test_rank1_file_omits_replicated_state_and_load_restores_it(tmp_path):
    d = str(tmp_path)
    model, opt = tiny()
    save_both_ranks(d, 5, model, opt)
    rank1_raw = torch.load(os.path.join(d, "optim_000005_rank1.pt"), weights_only=True)
    assert set(rank1_raw["state"]) == set(range(3, len(list(model.parameters()))))  # only "muon" params
    restored = checkpoint.load_optimizer_state(d, 5, rank=1, device="cpu")
    full = opt.state_dict()
    assert set(restored["state"]) == set(full["state"])
    for i, s in full["state"].items():
        for k, v in s.items():
            assert torch.equal(torch.as_tensor(restored["state"][i][k]), torch.as_tensor(v))


def test_meta_marks_completion_and_prune_keeps_newest(tmp_path):
    d = str(tmp_path)
    model, opt = tiny()
    save_both_ranks(d, 5, model, opt)
    torch.save({}, os.path.join(d, "model_000020.pt"))  # a crashed save: files but no meta
    assert checkpoint.latest_step(d) == 5
    save_both_ranks(d, 10, model, opt, keep=1)
    assert checkpoint.complete_steps(d) == [10]
    assert not any("_000005" in name for name in os.listdir(d))  # old checkpoint fully removed
    assert checkpoint.load_meta(d, 10)["step"] == 10


def test_load_model_reproduces_outputs(tmp_path):
    d = str(tmp_path)
    model, opt = tiny()
    save_both_ranks(d, 3, model, opt)
    meta_config = {k: getattr(model.config, k) for k in model.config.__dataclass_fields__}
    checkpoint.save(d, 3, model, opt, meta={"model_config": meta_config}, rank=0)
    loaded, meta = checkpoint.load_model(d)
    idx = torch.randint(0, 100, (1, 16))
    assert torch.equal(loaded.eval()(idx), model.eval()(idx))
