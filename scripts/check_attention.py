"""Check FlashAttention-3 against a reference on one GPU, before paying for eight.

    python -m scripts.check_attention

A wrong sliding-window convention would not crash: it would quietly train a worse model. So for
d26's real shapes we compare, for every attention mode the model uses (full causal, 512-token
window, and the KV-cache path used for generation and RL), three things:

    reference = SDPA in float32 (slow, as exact as we can get)
    fa3       = FlashAttention-3 in bf16 (what training uses)
    sdpa_bf16 = SDPA in bf16 (the honest yardstick: what rounding to bf16 alone costs)

FA3 passes if its error vs the reference is about the same size as bf16 SDPA's. Gradients
(backward pass) are checked the same way, since training depends on them too. Exits 1 on failure.
"""

import sys
import time

import torch

from ashlm import attention
from ashlm.attention import BACKEND, _sdpa

B, T, H, D = 2, 2048, 13, 128  # d26: 13 heads of 128, sequence 2048
SHORT_WINDOW = 512


def error(a, b) -> float:
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


def check(name: str, fa3_err: float, bf16_err: float) -> bool:
    ok = fa3_err <= max(3 * bf16_err, 1e-2)
    print(f"  {name:<34} fa3 {fa3_err:.2e}   sdpa-bf16 {bf16_err:.2e}   {'ok' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    print(f"device {torch.cuda.get_device_name()} | torch {torch.__version__} | backend {BACKEND}")
    if BACKEND != "fa3":
        sys.exit("FAIL: FlashAttention-3 did not load")
    fa3 = attention._fa3
    torch.manual_seed(0)
    all_ok = True

    for window in (-1, SHORT_WINDOW):
        print(f"window {window}:")
        q, k, v = (torch.randn(B, T, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
        grad_out = torch.randn(B, T, H, D, device="cuda", dtype=torch.bfloat16)

        def run(fn, dtype):
            qq, kk, vv = (t.detach().to(dtype).requires_grad_(True) for t in (q, k, v))
            out = fn(qq, kk, vv)
            out.backward(grad_out.to(dtype))
            return out, qq.grad, kk.grad, vv.grad

        ref = run(lambda a, b, c: _sdpa(a, b, c, window), torch.float32)
        got = run(lambda a, b, c: fa3.flash_attn_func(a, b, c, causal=True, window_size=(window, 0)), torch.bfloat16)
        yard = run(lambda a, b, c: _sdpa(a, b, c, window), torch.bfloat16)
        for label, r, g, y in zip(("output", "grad q", "grad k", "grad v"), ref, got, yard):
            all_ok &= check(label, error(g, r), error(y, r))

        # Generation path: a 1000-token prompt in the cache, then 7 new tokens at once.
        # Must equal the last 7 rows of attention over the full 1007 tokens.
        prompt, new = 1000, 7
        qs, ks, vs = (t.detach()[:, : prompt + new] for t in (q, k, v))
        full = _sdpa(qs.float(), ks.float(), vs.float(), window)[:, prompt:]
        k_cache = torch.zeros(B, T, H, D, device="cuda", dtype=torch.bfloat16)
        v_cache = torch.zeros_like(k_cache)
        k_cache[:, :prompt], v_cache[:, :prompt] = ks[:, :prompt], vs[:, :prompt]
        seqlens = torch.full((B,), prompt, dtype=torch.int32, device="cuda")
        cached = fa3.flash_attn_with_kvcache(qs[:, prompt:], k_cache, v_cache, k=ks[:, prompt:], v=vs[:, prompt:],
                                             cache_seqlens=seqlens, causal=True, window_size=(window, 0))
        yard_cached = _sdpa(qs[:, prompt:], ks, vs, window)
        all_ok &= check("kv-cache output", error(cached, full), error(yard_cached, full))
        all_ok &= check("kv-cache wrote new keys", error(k_cache[:, :prompt + new], ks), 0.0)

    # Speed, for the record: the reason FA3 is worth this trouble.
    q, k, v = (torch.randn(B * 8, T, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    for label, fn in (("fa3 window 512", lambda: fa3.flash_attn_func(q, k, v, causal=True, window_size=(SHORT_WINDOW, 0))),
                      ("sdpa window 512", lambda: _sdpa(q, k, v, SHORT_WINDOW)),
                      ("fa3 full", lambda: fa3.flash_attn_func(q, k, v, causal=True, window_size=(-1, 0))),
                      ("sdpa full", lambda: _sdpa(q, k, v, -1))):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        print(f"  {label:<18} {(time.time() - t0) / 20 * 1000:.2f} ms")

    print("PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
