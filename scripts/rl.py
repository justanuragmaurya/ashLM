"""Reinforcement learning on GSM8K: ashLM practises math word problems and learns from what worked.

    # the real run: 8 GPUs, from the identity-touched-up SFT model
    torchrun --standalone --nproc_per_node=8 -m scripts.rl --run rl

    # tiny local check on a laptop CPU
    python -m scripts.rl --source-tag sft-test --num-steps 2 --examples-per-step 2 --num-samples 4 \
        --max-tokens 32 --eval-every -1

Each step: every GPU takes examples_per_step / world_size problems, samples num_samples answers to
each, scores them, and takes one policy-gradient step (see ashlm/rl.py). The learning rate starts at
2% of the base rate and falls linearly to 0, so the model is nudged, not rebuilt.

Lessons from the first d26 run, which rose then collapsed (reward 0.8 -> 0.05 by step ~75):
  - Only the transformer's matrices learn (Muon). Embeddings, lm_head and the global scalar dials
    (x0/resid lambdas, smear, backout) are frozen: Adam moves every parameter by ~its full learning
    rate each step even when the gradient is pure noise, and RL gradients are noisy, so those dials
    could random-walk away from where pretraining put them (x0_lambdas: +-0.025 per step on values
    of 0.05-0.2). --train-all restores the old behaviour.
  - A checkpoint is written only when the GSM8K test score beats the best so far, so a late collapse
    can never overwrite a good model; and the run stops by itself if the reward collapses.
Writes checkpoints/rl/<model-tag> and runs/rl/<model-tag>.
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
    p.add_argument("--init-lr-frac", type=float, default=0.02)
    p.add_argument("--train-all", action="store_true", help="also train embeddings, lm_head and scalars (Adam)")
    # evaluation and bookkeeping
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-examples", type=int, default=200, help="GSM8K test problems per eval (greedy)")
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
        if group["kind"] == "adamw" and not args.train_all:
            group["initial_lr"] = group["lr"] = 0.0  # frozen: lr 0 means no update and no weight decay
    trainable = sum(p.numel() for g in optimizer.param_groups if g["lr"] > 0 for p in g["params"])
    print0(f"training {trainable / 1e6:.1f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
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
        return acc

    def save(step: int):
        checkpoint.save(os.path.join(base_dir, "checkpoints", "rl", args.model_tag), step, model, None,
                        rank=d.rank, meta={"model_config": source_meta["model_config"], "stage": "rl",
                                           "args": vars(args), "world_size": d.world_size,
                                           "source": {"stage": args.source_stage, "tag": args.source_tag,
                                                      "step": source_step}, "loop": {"best_val_bpb": None}})
        print0(f"saved RL model at step {step}")

    best = evaluate(0) if args.eval_every > 0 else None  # the score to beat: the SFT model's
    best_step, reward_history, collapsed = 0, [], False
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
        # Collapse guard: reward is already averaged over GPUs, so every rank decides the same way.
        reward_history.append(reward)
        if len(reward_history) >= 40:
            first, recent = reward_history[:20], reward_history[-20:]
            collapsed = distributed.agree(sum(recent) < 0.5 * sum(first), d.device)
        if step == 1:
            gc.collect()
            gc.freeze()
            gc.disable()

        out_of_time = args.time_limit_minutes > 0 and distributed.agree(
            time.time() - run_start > 60 * args.time_limit_minutes, d.device)
        last = step == num_steps or out_of_time or collapsed
        if d.is_main and (last or (args.eval_every > 0 and step % args.eval_every == 0)):
            top = max(rollouts[0].rewards)  # (not `best`: that name holds the GSM8K score, on every rank)
            sample = next(t for t, x in zip(rollouts[0].texts, rollouts[0].rewards) if x == top)
            problem = train_task.get((step - 1) * args.examples_per_step % len(train_task))  # rank 0's first problem
            runlog.log("sample", step, prompt=problem["messages"][0]["content"],
                       completion=sample, reward=top)
        if args.eval_every > 0 and (last or step % args.eval_every == 0):
            acc = evaluate(step)
            if acc > best:  # keep only improvements: the checkpoint on disk is always the best so far
                best, best_step = acc, step
                if not args.no_save:
                    save(step)
        elif last and args.eval_every <= 0 and not args.no_save:
            save(step)  # no evals to choose by (tiny local runs): keep the final model
        if collapsed:
            print0(f"reward collapsed (last 20 steps < half of the first 20): stopping after step {step}")
            break
        if out_of_time:
            print0(f"time limit reached after step {step}: stopping")
            break

    if best is not None:
        print0(f"best GSM8K {best:.4f} at step {best_step}" + ("" if best_step else " (no improvement over SFT: nothing saved)"))
    runlog.log("end", step, best_gsm8k=best, best_step=best_step, collapsed=collapsed,
               minutes=(time.time() - run_start) / 60,
               peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30 if is_cuda else None)
    runlog.close()
    if runlog.wandb is not None:
        runlog.wandb.finish()
    distributed.cleanup()


if __name__ == "__main__":
    main()
