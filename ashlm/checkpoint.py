"""Saving and resuming training.

A checkpoint at step S, in <checkpoint_dir>/:
    model_S.pt           weights (written by rank 0)
    optim_S_rank{r}.pt   optimizer state, one file per GPU (each GPU owns part of the Muon state)
    meta_S.json          step, config, data positions, loop state. Written LAST, after all GPUs
                         finished their files, so "meta exists" means "checkpoint is complete".

Every file is written under a temporary name and renamed when done, so a crash or preemption in
the middle of saving can never leave a half-written file that looks valid.

Size optimization: AdamW state is identical on every GPU (each GPU runs the full AdamW update), so
only rank 0 saves it; other ranks save just their own Muon shard. For d26 that is ~3.7 GB written
once instead of 8 times.
"""

import glob
import json
import os
import re

import torch

from ashlm.distributed import barrier
from ashlm.model import GPT, ModelConfig


def _atomic_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _paths(checkpoint_dir: str, step: int, rank: int = 0) -> tuple[str, str, str]:
    return (os.path.join(checkpoint_dir, f"model_{step:06d}.pt"),
            os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank}.pt"),
            os.path.join(checkpoint_dir, f"meta_{step:06d}.json"))


def _replicated_param_ids(optim_state: dict) -> set[int]:
    """Indices (in the optimizer's state_dict numbering) of params whose state is the same on all ranks."""
    return {i for g in optim_state["param_groups"] if g.get("kind") == "adamw" for i in g["params"]}


def save(checkpoint_dir: str, step: int, model: torch.nn.Module, optimizer, meta: dict, rank: int,
         keep: int = 1) -> None:
    """Called on EVERY rank. `model` must be the uncompiled model (clean parameter names).

    optimizer=None saves only the model: for stages nobody will resume (SFT, RL), that halves the size.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    model_path, optim_path, meta_path = _paths(checkpoint_dir, step, rank)

    if optimizer is not None:
        optim_state = optimizer.state_dict()
        if rank != 0:  # drop the replicated AdamW state: rank 0 has an identical copy
            replicated = _replicated_param_ids(optim_state)
            optim_state = {**optim_state, "state": {i: s for i, s in optim_state["state"].items() if i not in replicated}}
        _atomic_save(optim_state, optim_path)
    if rank == 0:
        _atomic_save(model.state_dict(), model_path)

    barrier()  # every rank's files are on disk ...
    if rank == 0:  # ... so now the commit marker can be written
        tmp = meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({**meta, "step": step}, f, indent=2)
        os.replace(tmp, meta_path)
        _prune(checkpoint_dir, keep)
    barrier()


def _prune(checkpoint_dir: str, keep: int) -> None:
    """Delete all but the newest `keep` complete checkpoints (a d26 checkpoint is ~9 GB)."""
    for step in sorted(complete_steps(checkpoint_dir))[:-keep]:
        for path in glob.glob(os.path.join(checkpoint_dir, f"*_{step:06d}*")):
            os.remove(path)


def complete_steps(checkpoint_dir: str) -> list[int]:
    if not os.path.isdir(checkpoint_dir):
        return []
    return sorted(int(m.group(1)) for name in os.listdir(checkpoint_dir)
                  if (m := re.fullmatch(r"meta_(\d+)\.json", name)))


def latest_step(checkpoint_dir: str) -> int | None:
    steps = complete_steps(checkpoint_dir)
    return steps[-1] if steps else None


def load_meta(checkpoint_dir: str, step: int) -> dict:
    with open(_paths(checkpoint_dir, step)[2]) as f:
        return json.load(f)


def load_model_state(checkpoint_dir: str, step: int, device) -> dict:
    return torch.load(_paths(checkpoint_dir, step)[0], map_location=device, weights_only=True)


def load_optimizer_state(checkpoint_dir: str, step: int, rank: int, device) -> dict:
    """This rank's optimizer state, with the replicated AdamW part filled in from rank 0's file."""
    own = torch.load(_paths(checkpoint_dir, step, rank)[1], map_location=device, weights_only=True)
    if rank != 0:
        main = torch.load(_paths(checkpoint_dir, step, 0)[1], map_location=device, weights_only=True)
        replicated = _replicated_param_ids(main)
        own["state"].update({i: s for i, s in main["state"].items() if i in replicated})
    return own


def load_model(checkpoint_dir: str, step: int | None = None, device="cpu") -> tuple[GPT, dict]:
    """Rebuild a trained model for evaluation or the next stage (SFT, RL). Returns (model, meta)."""
    step = latest_step(checkpoint_dir) if step is None else step
    assert step is not None, f"no complete checkpoint in {checkpoint_dir}"
    meta = load_meta(checkpoint_dir, step)
    return build_model(meta["model_config"], load_model_state(checkpoint_dir, step, device), device), meta


def build_model(model_config: dict, state_dict: dict, device="cpu") -> GPT:
    """A GPT of the given shape holding the given weights."""
    with torch.device("meta"):
        model = GPT(ModelConfig(**model_config))
    model.to_empty(device=device)
    model.init_weights()  # sets up the rotary tables and dtypes; weights are overwritten next
    # copy (not assign): each tensor is converted to the dtype this machine uses (bf16 GPU -> fp32 CPU)
    model.load_state_dict(state_dict, strict=True)
    return model
