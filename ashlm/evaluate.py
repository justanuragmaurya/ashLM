"""Measuring a model during pretraining: validation bits per byte, and quick greedy samples."""

import math

import torch
import torch.distributed as dist

from ashlm.model import GPT, KVCache


@torch.no_grad()
def bits_per_byte(model, batches, steps: int, token_bytes: torch.Tensor) -> float:
    """Average cost, in bits, of predicting each byte of held-out text.

    Plain loss is "nats per token", which depends on the tokenizer: bigger tokens mean fewer, harder
    predictions. Dividing the total loss by the number of *bytes* those tokens stand for gives a
    number comparable across tokenizers and models. Special tokens (0 bytes) and ignored targets
    (-1) are left out. Summed over all GPUs, so every rank returns the same value.
    """
    device = token_bytes.device
    total_nats = torch.zeros((), dtype=torch.float64, device=device)
    total_bytes = torch.zeros((), dtype=torch.int64, device=device)
    for _ in range(steps):
        x, y = next(batches)[:2]
        losses = model(x, targets=y, loss_reduction="none").view(-1)  # nats, one per target token
        y = y.reshape(-1)
        nbytes = torch.where(y >= 0, token_bytes[y.clamp(min=0)], 0)
        total_nats += (losses * (nbytes > 0)).sum(dtype=torch.float64)
        total_bytes += nbytes.sum()
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(total_nats)
        dist.all_reduce(total_bytes)
    return total_nats.item() / (math.log(2) * max(total_bytes.item(), 1))


@torch.no_grad()
def greedy_complete(model: GPT, tokenizer, prompt: str, max_tokens: int = 24) -> str:
    """Continue `prompt` with the single most likely token at each step (a quick sanity look)."""
    was_training = model.training
    model.eval()
    device = model.wte.weight.device
    ids = tokenizer.encode(prompt, bos=True)
    cache = KVCache(model.config, batch_size=1, max_len=len(ids) + max_tokens, device=device)
    logits = model(torch.tensor([ids], device=device), kv_cache=cache)
    out = []
    for _ in range(max_tokens):
        next_id = int(logits[0, -1].argmax())
        if next_id == tokenizer.bos_id:  # the model thinks a new document starts: stop
            break
        out.append(next_id)
        logits = model(torch.tensor([[next_id]], device=device), kv_cache=cache)
    model.train(was_training)
    return prompt + tokenizer.decode(out)
