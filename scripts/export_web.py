"""Export ashLM for the browser: 16-bit weights in ~64 MB pieces, a manifest, and reference outputs.

    ASHLM_BASE_DIR=. uv run python -m scripts.export_web --stage rl --tag d26 --out web_export/ashLM

Writes:
    shard_000.bin ...   the weights, packed whole tensors per file, each tensor 256-byte aligned
    manifest.json       where every tensor lives (file, offset, shape, dtype) + model shape + checksums
    tokenizer.tiktoken  the vocabulary as plain text (see Tokenizer.save_tiktoken)
    reference.json      what this exact model computes for fixed inputs, for the browser's tests

Number formats:
- Every 2-D table (weight matrices, embeddings, output head) is stored as bfloat16: the format the
  GPUs used for these weights in every eval, so the browser reproduces the published scores.
  WebGPU has no bf16 type, but a bf16 is just the top 16 bits of a float32, so a shader turns one
  into a float32 with a single bit shift. All arithmetic then happens in float32.
- The few tiny tensors (two gates and the scalars: ~400 numbers) stay float32.

Why ~64 MB pieces: downloads run in parallel and resume piece by piece, the browser can store each
piece as it arrives, and every tensor (the largest is 109 MB) sits whole inside one file.
"""

import argparse
import base64
import hashlib
import json
import os

import numpy as np
import torch

from ashlm import checkpoint
from ashlm.chat import render_prompt
from ashlm.common import get_base_dir
from ashlm.engine import Engine, calculator
from ashlm.model import ROPE_BASE, SMEAR_CHANNELS, SOFTCAP, VE_GATE_CHANNELS
from ashlm.tokenizer import SPECIAL_TOKENS, SPLIT_PATTERN, Tokenizer

FORMAT = "ashlm-web-1"
SHARD_BYTES = 64 * 2**20
ALIGN = 256

TOKENIZER_CASES = [
    "Hello, world!", "The year 2026 had 365 days; 1234567 is a big number.",
    "I'm here, you're there, we'll see, they've gone, it's done, I'd go.",
    "  leading spaces and\ttabs\n\nand blank lines\n", "naïve café — “quotes” and emoji 🤖🎉",
    "<|assistant_end|> is plain text here", "x=3.14159; y = x**2 + 2*x - 1", "日本語のテキスト", "",
    "strawberry has 3 r's", "   ", "a\r\nb",
]
# The browser's calculator must accept and refuse exactly what the Python one does.
CALCULATOR_CASES = [
    "6*7", "48/2", "2+3*4", "(2+3)*4", "-5+2", "+-3", "7//2", "7%3", "2**10", "1/3", "0.1+0.2", "2.5*2",
    "10/4", "2**-1", " 3 + 4 ", "'strawberry'.count('r')", '"banana".count("an")', "17*23", "1234*5678",
    "100/7", "-7//2", "-7%3", "2**0.5", "3.0", "1e3", "0.000123*2", "99999999*99999999",
    "x + 1", "__import__('os')", "open('f')", "'abc'.upper()", "'abc'.count(x)", "abc.count('a')",
    "'abc'.count('a', 1)", "(1).bit_length()", "[1, 2]", "(1, 2)", "lambda: 1", "[i for i in range(3)]",
    "True + 1", "1 < 2", "9**9**9", "10**200", "2**101", "1/0", "1//0", "1%0", "(-8)**0.5", "1e308*10",
    "", "1 +", "print(1)", "'a' * 3",
]
CHAT_PROMPTS = ["What is 17 * 23?", "Who are you?", "How many r's are in strawberry?"]
TEXT_PROMPT = "The capital of France is"


def tensor_bytes(name: str, t: torch.Tensor) -> tuple[bytes, str]:
    if t.dim() == 2 and t.numel() >= 4096:
        bits = t.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy()
        return bits.tobytes(), "bf16"
    return t.detach().float().contiguous().numpy().astype("<f4").tobytes(), "f32"


def write_shards(state: dict, out: str) -> tuple[dict, list]:
    tensors, shards = {}, []
    buf, index = bytearray(), 0

    def flush():
        nonlocal buf, index
        if buf:
            name = f"shard_{index:03d}.bin"
            with open(os.path.join(out, name), "wb") as f:
                f.write(buf)
            shards.append({"file": name, "bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest()})
            buf, index = bytearray(), index + 1

    for name, t in state.items():
        data, dtype = tensor_bytes(name, t)
        if buf and len(buf) + len(data) > SHARD_BYTES:
            flush()
        buf.extend(b"\0" * (-len(buf) % ALIGN))
        tensors[name] = {"shape": list(t.shape), "dtype": dtype, "shard": index, "offset": len(buf),
                         "bytes": len(data)}
        buf.extend(data)
    flush()
    return tensors, shards


@torch.no_grad()
def reference_outputs(state: dict, model_config: dict, tokenizer: Tokenizer) -> dict:
    """Run the model exactly as the browser will (bf16 weights, float32 math) on fixed inputs."""
    rounded = {k: (v.to(torch.bfloat16).float() if v.dim() == 2 and v.numel() >= 4096 else v.float())
               for k, v in state.items()}
    model = checkpoint.build_model(model_config, rounded, "cpu").eval()
    engine = Engine(model, tokenizer)

    def f32_b64(x: torch.Tensor) -> str:
        return base64.b64encode(x.float().contiguous().numpy().astype("<f4").tobytes()).decode()

    forward = []
    prompts = [("text", tokenizer.encode(TEXT_PROMPT, bos=True))] + \
              [("chat", render_prompt(tokenizer, [{"role": "user", "content": q}])) for q in CHAT_PROMPTS]
    for kind, ids in prompts:
        logits = model(torch.tensor([ids]))[0]  # (T, vocab): every position, one full-sequence pass
        top = logits[-1].topk(10)
        forward.append({"kind": kind, "ids": ids, "last_logits_f32_b64": f32_b64(logits[-1]),
                        "first_logits_f32_b64": f32_b64(logits[0]),
                        "top10": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]})

    generations = []
    for q in CHAT_PROMPTS:  # greedy with the KV cache and the calculator: the full chat path
        ids = render_prompt(tokenizer, [{"role": "user", "content": q}])
        completions, forced = engine.generate_batch(ids, max_tokens=64, temperature=0)
        generations.append({"prompt": q, "prompt_ids": ids, "tokens": completions[0], "forced": forced[0],
                            "text": tokenizer.decode(completions[0])})
    base_ids = tokenizer.encode(TEXT_PROMPT, bos=True)
    completions, _ = engine.generate_batch(base_ids, max_tokens=24, temperature=0)
    generations.append({"prompt": TEXT_PROMPT, "prompt_ids": base_ids, "tokens": completions[0],
                        "text": tokenizer.decode(completions[0])})

    return {
        "forward": forward,
        "generate": generations,
        "tokenizer": [{"text": s, "ids": tokenizer.encode(s)} for s in TOKENIZER_CASES],
        "calculator": [{"expr": e, "result": calculator(e)} for e in CALCULATOR_CASES],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="rl", choices=["base", "sft", "rl"])
    p.add_argument("--tag", default="d26")
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--skip-reference", action="store_true", help="weights only (testing)")
    args = p.parse_args()

    base_dir = get_base_dir()
    ckpt_dir = os.path.join(base_dir, "checkpoints", args.stage, args.tag)
    step = checkpoint.latest_step(ckpt_dir) if args.step is None else args.step
    meta = checkpoint.load_meta(ckpt_dir, step)
    state = checkpoint.load_model_state(ckpt_dir, step, "cpu")
    tokenizer = Tokenizer.load(os.path.join(base_dir, "tokenizer"))
    os.makedirs(args.out, exist_ok=True)

    tensors, shards = write_shards(state, args.out)
    tokenizer.save_tiktoken(args.out)
    manifest = {
        "format": FORMAT,
        "model": {"stage": args.stage, "tag": args.tag, "step": step, "source": meta.get("source")},
        "config": meta["model_config"],
        "constants": {"softcap": SOFTCAP, "rope_base": ROPE_BASE, "smear_channels": SMEAR_CHANNELS,
                      "ve_gate_channels": VE_GATE_CHANNELS, "qk_scale": 1.2, "ve_gate_scale": 3.0},
        "tokenizer": {"file": "tokenizer.tiktoken", "split_pattern": SPLIT_PATTERN,
                      "special_tokens": {t: len(tokenizer.enc._mergeable_ranks) + i
                                         for i, t in enumerate(SPECIAL_TOKENS)}},
        "tensors": tensors,
        "shards": shards,
        "total_bytes": sum(s["bytes"] for s in shards),
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"{len(tensors)} tensors in {len(shards)} shards, {manifest['total_bytes'] / 1e9:.2f} GB -> {args.out}")

    if not args.skip_reference:
        ref = reference_outputs(state, meta["model_config"], tokenizer)
        with open(os.path.join(args.out, "reference.json"), "w") as f:
            json.dump(ref, f)
        for g in ref["generate"]:
            print(f"  {g['prompt']!r} -> {g['text']!r}")


if __name__ == "__main__":
    main()
