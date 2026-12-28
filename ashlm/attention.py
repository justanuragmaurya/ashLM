"""Causal attention with optional sliding window, on two interchangeable backends.

- FlashAttention-3 (FA3) on H100s: a fused kernel that never materializes the T x T score matrix and
  skips the masked-out blocks of a sliding window entirely, so short-window layers are much cheaper.
- PyTorch SDPA everywhere else (your Mac, CPU tests): same math, slower for sliding windows because
  it needs an explicit mask.

Both take tensors shaped (batch, time, heads, head_dim). A window is the number of *previous* tokens
a position may attend to; -1 means no limit (full causal attention).
"""

import os

import torch
import torch.nn.functional as F


def _load_fa3():
    """Fetch prebuilt FA3 kernels from the Hugging Face kernel hub. Only on Hopper GPUs (H100)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return None
    try:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel

        # Pin the kernel's major API version (the repo's "v1" branch): newer `kernels` releases
        # require it, and it keeps a future breaking FA3 release from silently changing our math.
        return get_kernel("kernels-community/flash-attn3", version=1).flash_attn_interface
    except Exception as e:  # a missing kernel must not crash CPU tests; training checks BACKEND
        print(f"[attention] FlashAttention-3 unavailable ({e}); using PyTorch SDPA")
        return None


_fa3 = _load_fa3()
BACKEND = "fa3" if _fa3 is not None else "sdpa"


def _mask(t_q: int, t_k: int, window: int, device) -> torch.Tensor:
    """Boolean (t_q, t_k) mask: True where query i may look at key j.

    Queries are the last t_q of t_k positions (they differ when a KV cache holds earlier tokens).
    Rule: j <= i (no peeking at the future) and i - j <= window (not too far back).
    """
    i = torch.arange(t_k - t_q, t_k, device=device).unsqueeze(1)
    j = torch.arange(t_k, device=device).unsqueeze(0)
    allowed = j <= i
    if window >= 0:
        allowed &= (i - j) <= window
    return allowed


def _sdpa(q, k, v, window: int):
    """SDPA on (B, T, H, D) tensors; queries are the last positions of the keys."""
    t_q, t_k = q.size(1), k.size(1)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # SDPA wants (B, H, T, D)
    gqa = q.size(1) != k.size(1)
    if t_q == t_k and (window < 0 or window >= t_k):
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)  # fastest path
    else:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=_mask(t_q, t_k, window, q.device), enable_gqa=gqa)
    return y.transpose(1, 2)


def attend(q, k, v, window: int):
    """Training / full-sequence attention."""
    if _fa3 is not None:
        return _fa3.flash_attn_func(q, k, v, causal=True, window_size=(window, 0))
    return _sdpa(q, k, v, window)


def attend_with_cache(q, k, v, k_cache, v_cache, pos: int, cache_seqlens, window: int):
    """Generation: write the new k, v into the cache at `pos`, then attend over everything so far.

    k_cache, v_cache: (B, max_len, H_kv, D), filled up to `pos`. All rows share the same position
    (we always generate a batch of samples for the same prompt).
    """
    if _fa3 is not None:
        return _fa3.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens, causal=True, window_size=(window, 0)
        )
    t_new = q.size(1)
    k_cache[:, pos : pos + t_new] = k
    v_cache[:, pos : pos + t_new] = v
    return _sdpa(q, k_cache[:, : pos + t_new], v_cache[:, : pos + t_new], window)
