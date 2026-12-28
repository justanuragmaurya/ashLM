"""Evaluate a chat model (after SFT or RL) on our benchmarks.

    torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval --stage sft --tag d26
    python -m scripts.chat_eval --stage sft --tag d26 --tasks arc_easy --limit 50   # quick look on a Mac

    arc_easy, arc_challenge, mmlu   multiple choice, scored from one forward pass (chance = 25%)
    gsm8k                           grade-school math word problems, generated with the calculator
    spelling_bee                    "how many r's in strawberry", generated
    arithmetic                      "what is 17 * 23", generated with the calculator

Results are printed and saved to runs/<stage>/<tag>/eval.json (and appended to its metrics.jsonl).
"""

import argparse
import json
import os
import time

import torch

from ashlm import checkpoint, distributed
from ashlm.chat_eval import categorical_accuracy, generative_accuracy
from ashlm.common import get_base_dir, print0
from ashlm.engine import Engine
from ashlm.runlog import RunLog
from ashlm.tasks import ARC, GSM8K, MMLU, Arithmetic, SpellingBee
from ashlm.tokenizer import Tokenizer

TASKS = {
    "arc_easy": lambda: ARC("ARC-Easy", "test"),
    "arc_challenge": lambda: ARC("ARC-Challenge", "test"),
    "mmlu": lambda: MMLU("all", "test"),
    "gsm8k": lambda: GSM8K("main", "test"),
    "spelling_bee": lambda: SpellingBee(n=1000, split="test", seed=1),
    "arithmetic": lambda: Arithmetic(n=1000, split="test", seed=1),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="sft", choices=["base", "sft", "rl"])
    p.add_argument("--tag", default="d26")
    p.add_argument("--step", type=int, default=-1)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--limit", type=int, default=-1, help="at most N examples per task")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--num-samples", type=int, default=1, help="> 1 reports pass@k with temperature sampling")
    p.add_argument("--temperature", type=float, default=0.0)
    args = p.parse_args()

    d = distributed.setup()
    base_dir = get_base_dir()
    ckpt_dir = os.path.join(base_dir, "checkpoints", args.stage, args.tag)
    step = checkpoint.latest_step(ckpt_dir) if args.step < 0 else args.step
    model, _ = checkpoint.load_model(ckpt_dir, step, device=d.device)
    tokenizer = Tokenizer.load(os.path.join(base_dir, "tokenizer"))
    engine = Engine(model, tokenizer)
    print0(f"evaluating {args.stage}/{args.tag} step {step} on {d.world_size} x {d.device}")

    names = args.tasks.split(",")
    if not d.is_main:  # rank 0 downloads the datasets first (see scripts/sft.py)
        distributed.barrier()
    tasks = {name: TASKS[name]() for name in names}
    if d.is_main:
        distributed.barrier()

    results = {}
    for name, task in tasks.items():
        t0 = time.time()
        if task.kind == "categorical":
            acc = categorical_accuracy(model, tokenizer, task, args.limit, rank=d.rank, world_size=d.world_size)
        else:
            acc = generative_accuracy(engine, task, args.limit, num_samples=args.num_samples,
                                      max_tokens=args.max_tokens, temperature=args.temperature,
                                      rank=d.rank, world_size=d.world_size, device=d.device)
        results[name] = acc
        print0(f"{name:<14} {100 * acc:5.1f}%   ({time.time() - t0:.0f}s)")

    if d.is_main:
        run_dir = os.path.join(base_dir, "runs", args.stage, args.tag)
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "eval.json"), "w") as f:
            json.dump({"step": step, "args": vars(args), "results": results}, f, indent=2)
    runlog = RunLog(os.path.join(base_dir, "runs", args.stage, args.tag))
    runlog.log("eval", step, **results, limit=args.limit, num_samples=args.num_samples)
    runlog.close()
    distributed.cleanup()


if __name__ == "__main__":
    main()
