"""Pretrain ashLM on ClimbMix.

    # the real run: 8 GPUs, d26, 8 tokens per parameter
    torchrun --standalone --nproc_per_node=8 -m scripts.pretrain --depth 26 --run d26

    # tiny local run on a laptop CPU
    python -m scripts.pretrain --depth 2 --seq-len 128 --device-batch-size 2 --total-batch-size 512 \
        --num-steps 20 --eval-every 10 --eval-tokens 2048 --save-every 10 --sample-every -1

Automatically resumes from the newest complete checkpoint in the run's folder (--resume auto), so
re-running the same command after a crash or preemption simply continues.
"""

import argparse
import gc
import math
import os
import time
from dataclasses import asdict

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # less memory fragmentation

import torch
import torch._dynamo

from ashlm import checkpoint, distributed
from ashlm.attention import BACKEND
from ashlm.common import COMPUTE_DTYPE, get_base_dir, print0
from ashlm.dataloader import PretrainLoader
from ashlm.evaluate import bits_per_byte, greedy_complete
from ashlm.model import GPT, ModelConfig
from ashlm.optim import build_optimizer
from ashlm.runlog import RunLog
from ashlm.tokenizer import Tokenizer

H100_BF16_PEAK_FLOPS = 989e12  # dense bf16 matmul throughput of one H100 SXM, for MFU

# nanochat tuned its hyperparameters on a d12 model with a 2^19-token batch; bigger models scale from there.
REFERENCE_DEPTH = 12
REFERENCE_BATCH = 2**19

SAMPLE_PROMPTS = ["The capital of France is", "The chemical symbol of gold is", "If 5*x + 3 = 13, then x is",
                  "The opposite of hot is", "The planets of the solar system are:"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # model
    p.add_argument("--depth", type=int, default=26)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--window-pattern", default="SSSL")
    # how long to train (first one set wins)
    p.add_argument("--num-steps", type=int, default=-1, help="exact number of optimizer steps")
    p.add_argument("--tokens-per-param", type=float, default=8.0, help="training tokens per compute parameter")
    # batch
    p.add_argument("--device-batch-size", type=int, default=16, help="sequences per GPU per forward pass")
    p.add_argument("--total-batch-size", type=int, default=-1, help="tokens per optimizer step (-1 = auto)")
    # optimizer (nanochat's tuned values at the d12 reference; scaled below for batch size)
    p.add_argument("--embedding-lr", type=float, default=0.3)
    p.add_argument("--unembedding-lr", type=float, default=0.008)
    p.add_argument("--matrix-lr", type=float, default=0.02)
    p.add_argument("--scalar-lr", type=float, default=0.5)
    p.add_argument("--weight-decay", type=float, default=0.28)
    p.add_argument("--warmup-steps", type=int, default=40)
    p.add_argument("--warmdown-ratio", type=float, default=0.65, help="fraction of steps spent decaying the LR")
    p.add_argument("--final-lr-frac", type=float, default=0.05)
    # evaluation, sampling, saving
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-tokens", type=int, default=20 * 2**20)
    p.add_argument("--sample-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--keep-checkpoints", type=int, default=1)
    p.add_argument("--resume", default="auto", help="'auto' (newest checkpoint if any), 'none', or a step number")
    p.add_argument("--time-limit-minutes", type=float, default=-1,
                   help="save and stop cleanly after this much training time (protects the budget)")
    # bookkeeping
    p.add_argument("--run", default="", help="W&B run name ('' = no W&B)")
    p.add_argument("--model-tag", default="", help="checkpoint folder name (default d<depth>)")
    p.add_argument("--allow-sdpa", action="store_true", help="allow training on CUDA without FlashAttention-3")
    p.add_argument("--no-compile", action="store_true")
    return p.parse_args()


def scaling_params(model: GPT) -> int:
    """The parameters that cost compute (matrices + output head): what 'tokens per param' counts."""
    n = model.param_counts()
    return n["blocks"] + n["lm_head"]


def build_meta_model(depth: int, args, vocab_size: int) -> GPT:
    config = ModelConfig.from_depth(depth, vocab_size=vocab_size, sequence_len=args.seq_len,
                                    window_pattern=args.window_pattern)
    with torch.device("meta"):
        return GPT(config)


def main():
    args = parse_args()
    # torch.compile builds one specialized graph per tensor shape. The optimizer sees ~10 shapes
    # (AdamW: embeddings, head, scalars; Muon: 4 matrix shapes x owned-chunk sizes). Past the default
    # limit of 8 it would silently fall back to slow uncompiled code, so raise the limit.
    torch._dynamo.config.recompile_limit = 64
    d = distributed.setup()
    is_cuda = d.device.type == "cuda"
    base_dir = get_base_dir()
    tag = args.model_tag or f"d{args.depth}"
    # Our own record of the run (config.json, metrics.jsonl, train.log), started first so the log
    # captures everything below. W&B, if enabled, is attached later as a live mirror.
    runlog = RunLog(os.path.join(base_dir, "runs", "base", tag))
    gpu_name = torch.cuda.get_device_name(d.device) if is_cuda else "cpu"
    print0(f"world size {d.world_size} | device {gpu_name} | dtype {COMPUTE_DTYPE} | attention {BACKEND}")
    if is_cuda and BACKEND != "fa3" and not args.allow_sdpa:
        raise SystemExit("FlashAttention-3 did not load: training would be far slower. Fix it or pass --allow-sdpa.")

    tokenizer = Tokenizer.load(os.path.join(base_dir, "tokenizer"))
    token_bytes = torch.tensor(tokenizer.token_byte_lengths(), dtype=torch.int64, device=d.device)

    # ----- model: declare on meta, allocate on the GPU, initialize, then make all GPUs identical -----
    torch.manual_seed(1337)
    model = build_meta_model(args.depth, args, tokenizer.vocab_size)
    model.to_empty(device=d.device)
    model.init_weights()

    # ----- plan the run -----
    n_params = scaling_params(model)
    target_tokens = args.tokens_per_param * n_params
    ref_tokens = args.tokens_per_param * scaling_params(build_meta_model(REFERENCE_DEPTH, args, tokenizer.vocab_size))
    total_batch = args.total_batch_size
    if total_batch < 0:
        # Optimal batch grows with training length roughly as D^0.383 ("Power Lines", arXiv 2505.13738).
        total_batch = 2 ** round(math.log2(REFERENCE_BATCH * (target_tokens / ref_tokens) ** 0.383))
    batch_ratio = total_batch / REFERENCE_BATCH
    lr_scale = batch_ratio**0.5  # bigger batch = less noisy gradient = can take bigger steps
    # Keep weight decay's effective timescale constant across batch size and run length (arXiv 2405.13698).
    weight_decay = args.weight_decay * batch_ratio**0.5 * (ref_tokens / target_tokens)
    num_steps = args.num_steps if args.num_steps > 0 else int(target_tokens // total_batch)

    tokens_per_pass = args.device_batch_size * args.seq_len * d.world_size
    assert total_batch % tokens_per_pass == 0, f"total batch {total_batch} must be a multiple of {tokens_per_pass}"
    grad_accum = total_batch // tokens_per_pass
    flops_per_token = model.flops_per_token()

    print0(f"model d{args.depth}: {n_params / 1e6:.1f}M compute params, {model.param_counts()['total'] / 1e6:.1f}M total")
    print0(f"batch {total_batch:,} tokens = {args.device_batch_size} seqs x {args.seq_len} x {d.world_size} GPUs "
           f"x {grad_accum} accumulation steps")
    print0(f"{num_steps:,} steps -> {num_steps * total_batch / 1e9:.2f}B tokens "
           f"({num_steps * total_batch / n_params:.1f} per param), {flops_per_token * num_steps * total_batch:.2e} FLOPs")
    print0(f"LR scale {lr_scale:.3f}, weight decay {weight_decay:.4f}")

    optimizer = build_optimizer(model, embedding_lr=args.embedding_lr * lr_scale,
                                unembedding_lr=args.unembedding_lr * lr_scale, matrix_lr=args.matrix_lr * lr_scale,
                                scalar_lr=args.scalar_lr * lr_scale, weight_decay=weight_decay)

    # ----- resume? -----
    checkpoint_dir = os.path.join(base_dir, "checkpoints", "base", tag)
    resume_step = None
    if args.resume == "auto":
        resume_step = checkpoint.latest_step(checkpoint_dir)
    elif args.resume != "none":
        resume_step = int(args.resume)
    step, loop, loader_state, wandb_id = 0, {"smooth_loss": 0.0, "train_seconds": 0.0, "best_val_bpb": None}, None, None
    if resume_step is not None:
        meta = checkpoint.load_meta(checkpoint_dir, resume_step)
        assert meta["world_size"] == d.world_size, "resume with the same number of GPUs"
        model.load_state_dict(checkpoint.load_model_state(checkpoint_dir, resume_step, d.device))
        optimizer.load_state_dict(checkpoint.load_optimizer_state(checkpoint_dir, resume_step, d.rank, d.device))
        step, loop, wandb_id = resume_step, meta["loop"], meta.get("wandb_id")
        loader_state = meta["loader_states"][d.rank]
        print0(f"resumed from step {step} in {checkpoint_dir}")
    distributed.broadcast_parameters(model)

    compiled = model if (args.no_compile or not is_cuda) else torch.compile(model, dynamic=False)

    # ----- logging -----
    wandb_run = None
    if d.is_main and args.run:
        import wandb

        wandb_run = wandb.init(project="ashlm", name=args.run, id=wandb_id, resume="allow",
                               config={**vars(args), "total_batch": total_batch, "num_steps": num_steps,
                                       "weight_decay_scaled": weight_decay, "lr_scale": lr_scale})
        wandb_id = wandb_run.id
        runlog.wandb = wandb_run

    counts = model.param_counts()
    runlog.write_config({
        "args": vars(args), "model_config": asdict(model.config), "param_counts": counts,
        "compute_params": n_params, "flops_per_token": flops_per_token,
        "plan": {"total_batch": total_batch, "num_steps": num_steps, "grad_accum": grad_accum,
                 "tokens": num_steps * total_batch, "lr_scale": lr_scale, "weight_decay": weight_decay},
        "hardware": {"world_size": d.world_size, "device": gpu_name, "dtype": str(COMPUTE_DTYPE),
                     "attention": BACKEND, "torch": torch.__version__},
        "resumed_from_step": resume_step, "checkpoint_dir": checkpoint_dir, "wandb_id": wandb_id,
    })
    runlog.log("start", step, resumed=resume_step is not None, world_size=d.world_size, device=gpu_name)

    # ----- schedules: all are functions of the step, so resuming reproduces them exactly -----
    warmdown_steps = round(args.warmdown_ratio * num_steps)
    warmdown_start = num_steps - warmdown_steps

    def lr_multiplier(it):  # short linear warmup, long flat middle, linear decay to 5%
        if it < args.warmup_steps:
            return (it + 1) / args.warmup_steps
        if it <= warmdown_start:
            return 1.0
        progress = (num_steps - it) / warmdown_steps
        return progress + (1 - progress) * args.final_lr_frac

    def muon_momentum(it):  # 0.85 -> 0.97 over 400 steps; 0.97 -> 0.90 during warmdown
        if it < 400:
            return 0.85 + (0.97 - 0.85) * it / 400
        if it >= warmdown_start:
            return 0.97 + (0.90 - 0.97) * (it - warmdown_start) / max(warmdown_steps, 1)
        return 0.97

    def muon_weight_decay(it):  # cosine from full strength to zero
        return weight_decay * 0.5 * (1 + math.cos(math.pi * it / num_steps))

    # ----- data -----
    train_loader = iter(PretrainLoader(tokenizer, args.device_batch_size, args.seq_len, "train", d.rank,
                                       d.world_size, d.device, resume_state=loader_state))
    x, y, loader_state = next(train_loader)
    eval_steps = max(1, args.eval_tokens // tokens_per_pass)

    def evaluate():
        compiled.eval()
        val = iter(PretrainLoader(tokenizer, args.device_batch_size, args.seq_len, "val", d.rank, d.world_size, d.device))
        bpb = bits_per_byte(compiled, val, eval_steps, token_bytes)
        compiled.train()
        return bpb

    def save():
        t_save = time.time()
        loader_states = distributed.gather_objects(loader_state)
        checkpoint.save(checkpoint_dir, step, model, optimizer, rank=d.rank, keep=args.keep_checkpoints, meta={
            "model_config": asdict(model.config), "args": vars(args), "world_size": d.world_size,
            "total_batch": total_batch, "num_steps": num_steps, "loader_states": loader_states,
            "loop": loop, "wandb_id": wandb_id})
        seconds = time.time() - t_save
        print0(f"saved checkpoint at step {step} in {seconds:.1f}s")
        runlog.log("checkpoint", step, seconds=round(seconds, 2), path=checkpoint_dir)

    # ----- the loop -----
    sync = torch.cuda.synchronize if is_cuda else (lambda: None)
    peak = H100_BF16_PEAK_FLOPS * d.world_size if is_cuda else float("inf")
    session_start_seconds = loop["train_seconds"]
    first_step = step
    while True:
        last = step == num_steps
        if args.eval_every > 0 and (last or step % args.eval_every == 0):
            bpb = evaluate()
            loop["best_val_bpb"] = bpb if loop["best_val_bpb"] is None else min(loop["best_val_bpb"], bpb)
            print0(f"step {step:05d} | val bpb {bpb:.4f}")
            runlog.log("val", step, bpb=bpb, tokens=step * total_batch, minutes=loop["train_seconds"] / 60)
        if d.is_main and args.sample_every > 0 and (last or (step > 0 and step % args.sample_every == 0)):
            for prompt in SAMPLE_PROMPTS:
                text = greedy_complete(model, tokenizer, prompt, max_tokens=16)
                print0("   " + text.replace("\n", " "))
                runlog.log("sample", step, prompt=prompt, completion=text[len(prompt):])
        out_of_time = args.time_limit_minutes > 0 and distributed.agree(
            loop["train_seconds"] - session_start_seconds > 60 * args.time_limit_minutes, d.device)
        if last or out_of_time or (step > first_step and args.save_every > 0 and step % args.save_every == 0):
            save()
        if last or out_of_time:
            if out_of_time:
                print0(f"time limit reached at step {step}; re-run the same command to continue")
            break

        # --- one optimizer step: forward/backward on grad_accum micro-batches, then update ---
        sync()
        t0 = time.time()
        for _ in range(grad_accum):
            loss = compiled(x, targets=y)
            train_loss = loss.detach()
            (loss / grad_accum).backward()  # gradients add up over micro-batches; divide to average
            x, y, loader_state = next(train_loader)  # fetch the next batch while the GPU is still busy
        lrm, momentum, wd = lr_multiplier(step), muon_momentum(step), muon_weight_decay(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"], group["weight_decay"] = momentum, wd
        optimizer.step()
        model.zero_grad(set_to_none=True)
        # average over GPUs: a better number to log, and every rank sees the same value for the NaN check
        loss_value = distributed.mean_across_ranks(train_loss).item()  # .item() waits for the GPU
        sync()
        dt = time.time() - t0

        if not math.isfinite(loss_value):  # don't keep paying for a diverged run
            raise SystemExit(f"loss is {loss_value} at step {step}: stopping (last good checkpoint is kept)")

        # --- bookkeeping ---
        beta = 0.9
        loop["smooth_loss"] = beta * loop["smooth_loss"] + (1 - beta) * loss_value
        smooth = loop["smooth_loss"] / (1 - beta ** (step + 1))
        if step - first_step > 10:  # the first steps include compilation; don't count them
            loop["train_seconds"] += dt
        tok_per_sec = total_batch / dt
        mfu = 100 * flops_per_token * tok_per_sec / peak
        timed_steps = step - first_step - 10
        eta = (num_steps - step) * (loop["train_seconds"] - session_start_seconds) / timed_steps / 60 if timed_steps > 0 else float("nan")
        print0(f"step {step:05d}/{num_steps} | loss {smooth:.4f} | lr x{lrm:.2f} | {dt * 1000:.0f} ms | "
               f"{tok_per_sec / 1e6:.2f}M tok/s | MFU {mfu:.1f}% | eta {eta:.1f} min")
        # Every step goes to metrics.jsonl (~7,000 lines for d26, under 2 MB): raw and smoothed loss,
        # schedules, speed. "tokens" counts tokens trained on after this step, for loss-vs-data plots.
        runlog.log("train", step, loss=loss_value, loss_smooth=smooth, lr_mult=lrm, muon_momentum=momentum,
                   muon_wd=wd, step_ms=round(dt * 1000, 1), tok_per_sec=round(tok_per_sec), mfu=round(mfu, 2),
                   tokens=(step + 1) * total_batch, minutes=round(loop["train_seconds"] / 60, 3))

        step += 1
        if step == first_step + 1:
            # Python's garbage collector periodically scans every object; with millions of them that
            # costs hundreds of ms per scan. Freeze what exists after setup and stop automatic scans.
            gc.collect()
            gc.freeze()
            gc.disable()
        elif step % 5000 == 0:
            gc.collect()

    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if is_cuda else None
    if peak_gib is not None:
        print0(f"peak memory {peak_gib:.1f} GiB")
    print0(f"training time {loop['train_seconds'] / 60:.1f} min | best val bpb {loop['best_val_bpb']}")
    runlog.log("end", step, finished=step == num_steps, train_minutes=loop["train_seconds"] / 60,
               best_val_bpb=loop["best_val_bpb"], peak_memory_gib=peak_gib)
    runlog.close()
    if wandb_run is not None:
        wandb_run.finish()
    distributed.cleanup()


if __name__ == "__main__":
    main()
