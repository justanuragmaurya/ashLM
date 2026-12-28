"""Reinforcement learning on GSM8K: ashLM practises math word problems and learns from what worked.

    # the real run: 8 GPUs, from the identity-touched-up SFT model
    torchrun --standalone --nproc_per_node=8 -m scripts.rl --num-problems 3520 --run rl

    # tiny local check on a laptop CPU
    python -m scripts.rl --source-tag sft-test --num-steps 2 --examples-per-step 2 --num-samples 4 \
        --max-tokens 32 --eval-every -1

Each step: every GPU takes examples_per_step / world_size problems, samples num_samples answers to
each, scores them, and takes one policy-gradient step (see ashlm/rl.py). The learning rate starts at
5% of the base rate and falls linearly to 0, so the model is nudged, not rebuilt. Writes
checkpoints/rl/<model-tag> and runs/rl/<model-tag>.
"""

import argparse
import gc
import math
import os
import time

import torch

from ashlm import checkpoint, distributed
from ashlm.attention import BACKEND
from ashlm.chat_eval import generative_accuracy
from ashlm.common import COMPUTE_DTYPE, get_base_dir, print0
from ashlm.engine import Engine
from ashlm.optim import build_optimizer
from ashlm.rl import policy_gradient_loss, rollout, training_batch
from ashlm.runlog import RunLog
from ashlm.tasks import GSM8K
from ashlm.tokenizer import Tokenizer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-stage", default="sft", choices=["sft", "rl"])
    p.add_argument("--source-tag", default="d26-id")
    p.add_argument("--model-tag", default="d26")
    # how much practice
    p.add_argument("--num-problems", type=int, default=-1, help="problems to train on (-1 = all 7,473 once)")
    p.add_argument("--num-steps", type=int, default=-1, help="overrides --num-problems")
    p.add_argument("--examples-per-step", type=int, default=16, help="problems per optimizer step, all GPUs")
    p.add_argument("--num-samples", type=int, default=16, help="answers sampled per problem")
    p.add_argument("--max-tokens", type=int, default=256, help="longest answer")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=50)
    # optimizer: nanochat's RL values
    p.add_argument("--embedding-lr", type=float, default=0.2)
    p.add_argument("--unembedding-lr", type=float, default=0.004)
    p.add_argument("--matrix-lr", type=float, default=0.02)
    p.add_argument("--scalar-lr", type=float, default=0.5)
    p.add_argument("--init-lr-frac", type=float, default=0.05)
    # evaluation and bookkeeping
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-examples", type=int, default=400, help="GSM8K test problems per eval (greedy)")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--no-save", action="store_true", help="save nothing (speed probes)")
    p.add_argument("--time-limit-minutes", type=float, default=-1, help="save and stop after this much time")
    p.add_argument("--run", default="", help="W&B run name ('' = no W&B)")
    p.add_argument("--allow-sdpa", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    d = distributed.setup()
    is_cuda = d.device.type == "cuda"
    base_dir = get_base_dir()
    runlog = RunLog(os.path.join(base_dir, "runs", "rl", args.model_tag))
    gpu_name = torch.cuda.get_device_name(d.device) if is_cuda else "cpu"
    print0(f"world size {d.world_size} | device {gpu_name} | dtype {COMPUTE_DTYPE} | attention {BACKEND}")
    if is_cuda and BACKEND != "fa3" and not args.allow_sdpa:
        raise SystemExit("FlashAttention-3 did not load: generation would be far slower. Fix it or pass --allow-sdpa.")
    assert args.examples_per_step % d.world_size == 0, "examples per step must split evenly over GPUs"
    per_rank = args.examples_per_step // d.world_size

    tokenizer = Tokenizer.load(os.path.join(base_dir, "tokenizer"))
    source_dir = os.path.join(base_dir, "checkpoints", args.source_stage, args.source_tag)
    source_step = checkpoint.latest_step(source_dir)
    model, source_meta = checkpoint.load_model(source_dir, source_step, device=d.device)
    print0(f"loaded {args.source_stage} model {args.source_tag} step {source_step}")
    engine = Engine(model, tokenizer)

    if not d.is_main:  # rank 0 loads (or downloads) the dataset first
        distributed.barrier()
    train_task, test_task = GSM8K("main", "train"), GSM8K("main", "test")
    if d.is_main:
        distributed.barrier()

    num_problems = len(train_task) if args.num_problems < 0 else args.num_problems
    num_steps = args.num_steps if args.num_steps > 0 else max(1, num_problems // args.examples_per_step)
    print0(f"{num_steps} steps x {args.examples_per_step} problems x {args.num_samples} samples "
           f"= {num_steps * args.examples_per_step:,} problems ({per_rank} per GPU per step)")

    optimizer = build_optimizer(model, embedding_lr=args.embedding_lr, unembedding_lr=args.unembedding_lr,
                                matrix_lr=args.matrix_lr, scalar_lr=args.scalar_lr, weight_decay=0.0)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"] = group["lr"] * args.init_lr_frac
    distributed.broadcast_parameters(model)

    if d.is_main and args.run:
        import wandb

        runlog.wandb = wandb.init(project="ashlm", name=args.run, config={**vars(args), "num_steps": num_steps})
    runlog.write_config({"args": vars(args), "stage": "rl", "num_steps": num_steps,
                         "source": {"stage": args.source_stage, "tag": args.source_tag, "step": source_step},
                         "model_config": source_meta["model_config"],
                         "hardware": {"world_size": d.world_size, "device": gpu_name, "attention": BACKEND}})
    runlog.log("start", 0, world_size=d.world_size, device=gpu_name, num_steps=num_steps)

    def evaluate(step: int):
        t0 = time.time()
        acc = generative_accuracy(engine, test_task, args.eval_examples, max_tokens=args.max_tokens,
                                  temperature=0.0, rank=d.rank, world_size=d.world_size, device=d.device)
        print0(f"step {step:05d} | gsm8k test pass@1 (greedy, {args.eval_examples}) {acc:.4f} | {time.time() - t0:.0f}s")
        runlog.log("val", step, gsm8k=acc, examples=args.eval_examples)

    def save(step: int):
        checkpoint.save(os.path.join(base_dir, "checkpoints", "rl", args.model_tag), step, model, None,
                        rank=d.rank, meta={"model_config": source_meta["model_config"], "stage": "rl",
                                           "args": vars(args), "world_size": d.world_size,
                                           "source": {"stage": args.source_stage, "tag": args.source_tag,
                                                      "step": source_step}, "loop": {"best_val_bpb": None}})
        print0(f"saved RL model at step {step}")

    if args.eval_every > 0:
        evaluate(0)
    run_start = time.time()
    python_start = tokenizer.special_id("<|python_start|>")
    step = 0
    while step < num_steps:
        # ----- 1-3: rollouts, rewards, advantages (model in eval mode inside the engine) -----
        t0 = time.time()
        rollouts = []
        for j in range(per_rank):
            i = (step * args.examples_per_step + d.rank * per_rank + j) % len(train_task)
            rollouts.append(rollout(engine, train_task, train_task.get(i), args.num_samples, args.max_tokens,
                                    args.temperature, args.top_k, seed=hash((step, d.rank, j)) % 2**31))
        t_gen = time.time() - t0

        # ----- 4: one policy-gradient step -----
        t1 = time.time()
        model.train()
        batches = [training_batch(r, tokenizer.bos_id, d.device) for r in rollouts]
        normalizer = max(sum(int((tg >= 0).sum()) for _, tg, _ in batches), 1)
        for inputs, targets, advantages in batches:
            policy_gradient_loss(model, inputs, targets, advantages, normalizer).backward()
        lrm = 1.0 - step / num_steps  # linear decay to 0
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        optimizer.step()
        model.zero_grad(set_to_none=True)
        t_train = time.time() - t1
        step += 1

        # ----- bookkeeping: averaged over all GPUs -----
        rewards = [x for r in rollouts for x in r.rewards]
        stats = torch.tensor([
            sum(rewards) / len(rewards),  # mean reward = how often a sampled answer is right
            sum(max(r.rewards) for r in rollouts) / len(rollouts),  # pass@num_samples
            sum(min(r.rewards) for r in rollouts) / len(rollouts),  # all samples right
            sum(len(c) for r in rollouts for c in r.completions) / len(rewards),  # answer length
            sum(python_start in c for r in rollouts for c in r.completions) / len(rewards),  # used calculator
        ], device=d.device)
        reward, pass_k, all_right, length, tool = distributed.mean_across_ranks(stats).tolist()
        print0(f"step {step:04d}/{num_steps} | reward {reward:.3f} | pass@{args.num_samples} {pass_k:.3f} | "
               f"len {length:.0f} | calc {tool:.2f} | lr x{lrm:.2f} | gen {t_gen:.1f}s train {t_train:.1f}s")
        runlog.log("train", step, reward=reward, pass_k=pass_k, all_right=all_right, length=length,
                   calculator=tool, lr_mult=lrm, gen_seconds=round(t_gen, 2), train_seconds=round(t_train, 2),
                   minutes=round((time.time() - run_start) / 60, 3))
        if not math.isfinite(reward):
            raise SystemExit("non-finite statistics: stopping")
        if step == 1:
            gc.collect()
            gc.freeze()
            gc.disable()

        out_of_time = args.time_limit_minutes > 0 and distributed.agree(
            time.time() - run_start > 60 * args.time_limit_minutes, d.device)
        last = step == num_steps or out_of_time
        if d.is_main and (last or (args.eval_every > 0 and step % args.eval_every == 0)):
            best = max(rollouts[0].rewards)
            sample = next(t for t, x in zip(rollouts[0].texts, rollouts[0].rewards) if x == best)
            problem = train_task.get((step - 1) * args.examples_per_step % len(train_task))  # rank 0's first problem
            runlog.log("sample", step, prompt=problem["messages"][0]["content"],
                       completion=sample, reward=best)
        if args.eval_every > 0 and (last or step % args.eval_every == 0):
            evaluate(step)
        if not args.no_save and (last or (args.save_every > 0 and step % args.save_every == 0)):
            save(step)
        if out_of_time:
            print0(f"time limit reached after step {step}: saved, stopping")
            break

    runlog.log("end", step, minutes=(time.time() - run_start) / 60,
               peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30 if is_cuda else None)
    runlog.close()
    if runlog.wandb is not None:
        runlog.wandb.finish()
    distributed.cleanup()


if __name__ == "__main__":
    main()
