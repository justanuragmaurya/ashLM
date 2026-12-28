"""Publishing ashLM on the Hugging Face Hub, and loading it back.

A released model is a folder (or a Hub repo) with three files:
    model.safetensors   the weights. Unlike a .pt pickle, loading safetensors can never run code.
    config.json         the model's shape plus where it came from (stage, step, source)
    tokenizer.tiktoken  the vocabulary as plain text (see Tokenizer.save_tiktoken)

The architecture is ashLM's own, so loading needs this repository's code, not `transformers`:
    from ashlm import hub
    model, tokenizer, config = hub.load("justanurag/ashLM")
"""

import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

from ashlm import checkpoint
from ashlm.tokenizer import SPECIAL_TOKENS, SPLIT_PATTERN, Tokenizer

CODE_URL = "https://github.com/justanuragmaurya/ashLM"
FILES = ["model.safetensors", "config.json", "tokenizer.tiktoken"]


def export(checkpoint_dir: str, tokenizer_dir: str, out_dir: str, step: int | None = None,
           card: str | None = None) -> str:
    """Write a training checkpoint as a release folder. Weights keep their exact dtypes."""
    step = checkpoint.latest_step(checkpoint_dir) if step is None else step
    assert step is not None, f"no complete checkpoint in {checkpoint_dir}"
    meta = checkpoint.load_meta(checkpoint_dir, step)
    state = checkpoint.load_model_state(checkpoint_dir, step, "cpu")
    os.makedirs(out_dir, exist_ok=True)

    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(out_dir, "model.safetensors"),
              metadata={"format": "pt"})
    config = {
        "model_type": "ashlm",
        "code": CODE_URL,
        "model_config": meta["model_config"],
        "stage": meta.get("stage"),
        "step": step,
        "source": meta.get("source"),
        "special_tokens": SPECIAL_TOKENS,
        "split_pattern": SPLIT_PATTERN,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    Tokenizer.load(tokenizer_dir).save_tiktoken(out_dir)
    if card:
        shutil.copyfile(card, os.path.join(out_dir, "README.md"))
    return out_dir


def load(name_or_dir: str, device="cpu", revision: str | None = None) -> tuple:
    """(model, tokenizer, config) from a release folder or a Hub repo id like "justanurag/ashLM"."""
    path = name_or_dir
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download  # only needed when downloading
        path = snapshot_download(repo_id=name_or_dir, revision=revision, allow_patterns=FILES)
    with open(os.path.join(path, "config.json")) as f:
        config = json.load(f)
    assert config.get("model_type") == "ashlm", f"{name_or_dir} is not an ashLM release"
    assert config["split_pattern"] == SPLIT_PATTERN and config["special_tokens"] == SPECIAL_TOKENS, \
        "this release was made with a different tokenizer setup than this code"
    state = load_file(os.path.join(path, "model.safetensors"), device=str(torch.device(device)))
    model = checkpoint.build_model(config["model_config"], state, device)
    return model, Tokenizer.load(path), config
