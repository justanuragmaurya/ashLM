"""Small helpers shared by every stage."""

import os

import torch

# The dtype activations and matmuls run in. bf16 on NVIDIA GPUs: half the memory and ~2x the speed of
# fp32, with fp32's range (unlike fp16, it never needs loss scaling). fp32 everywhere else, so CPU
# tests are exact. Weights of matrices stay fp32 either way (see model.Linear).
COMPUTE_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32


def get_base_dir() -> str:
    """Folder for everything big: data shards, tokenizer, checkpoints.

    Set ASHLM_BASE_DIR to choose it (a Modal Volume in the cloud, a local disk elsewhere).
    Code never hard-codes a machine-specific path; it always asks this function.
    """
    base = os.environ.get("ASHLM_BASE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "ashlm")
    os.makedirs(base, exist_ok=True)
    return base


def is_main_process() -> bool:
    """True on the one process that should print and save. torchrun sets RANK for each GPU process."""
    return int(os.environ.get("RANK", 0)) == 0


_print0_file = None  # if set, print0 also appends every line here


def mirror_print0_to(path: str | None) -> None:
    """Also write everything print0 prints into a file (None stops). Used for each run's train.log."""
    global _print0_file
    if _print0_file is not None:
        _print0_file.close()
    _print0_file = open(path, "a", buffering=1) if path else None


def print0(*args, **kwargs) -> None:
    """print(), but only from the main process, so 8 GPUs don't print every line 8 times."""
    if is_main_process():
        kwargs.setdefault("flush", True)
        print(*args, **kwargs)
        if _print0_file is not None:
            print(*args, **{**kwargs, "file": _print0_file})
