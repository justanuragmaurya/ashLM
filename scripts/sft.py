"""Supervised fine-tuning: teach the pretrained ashLM to chat, answer, use the calculator and stop.

    # the real run: 8 GPUs, one pass over the mixture (~10 minutes for d26)
    torchrun --standalone --nproc_per_node=8 -m scripts.sft --run sft

    # tiny local check on a laptop CPU
    python -m scripts.sft --source-tag d2 --device-batch-size 2 --total-batch-size 4096 --seq-len 256 \
        --num-steps 10 --smoltalk-limit 200 --eval-every 5 --eval-tokens 4096 --eval-examples 16

Starts from the newest checkpoint in checkpoints/<source-stage>/<source-tag> (normally the base
model; --source-stage sft continues from an SFT model, e.g. for a short touch-up), and writes the
result to checkpoints/sft/<model-tag>. The pretraining optimizer state (momentum) is loaded too when the GPU
count matches: the model continues its learning trajectory instead of restarting it.
"""

import argparse
import gc
import math
import os
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import torch._dynamo
import torch.distributed as dist

from ashlm import checkpoint, distributed
from ashlm.attention import BACKEND
from ashlm.chat_eval import categorical_accuracy, generative_accuracy, identity_rate
from ashlm.common import COMPUTE_DTYPE, get_base_dir, print0
from ashlm.engine import Engine
from ashlm.evaluate import bits_per_byte
from ashlm.optim import build_optimizer
from ashlm.runlog import RunLog
from ashlm.sft_data import SFTLoader
from ashlm.tasks import ARC, GSM8K, MMLU, Arithmetic, Identity, Mixture, SimpleSpelling, SmolTalk, SpellingBee
from ashlm.tokenizer import Tokenizer

H100_BF16_PEAK_FLOPS = 989e12
REFERENCE_BATCH = 2**19  # learning rates below are tuned for this batch size (as in pretraining)

SAMPLE_CHATS = ["Who are you?", "What is 17 * 23?", "How many r's are in the word strawberry?",
                "Write a two-line poem about the sea.", "What is the capital of Japan?"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-stage", default="base", choices=["base", "sft"], help="continue from which stage")
    p.add_argument("--source-tag", default="d26", help="checkpoints/<source-stage>/<tag>")
    p.add_argument("--source-step", type=int, default=-1, help="-1 = newest")
    p.add_argument("--model-tag", default="", help="output folder name (default = source tag)")
    p.add_argument("--load-optimizer", type=int, default=1, help="warm-start from the pretraining optimizer state")
    # data mixture (repeats = epochs of that dataset within the single pass)
    p.add_argument("--smoltalk-limit", type=int, default=-1, help="use only the first N SmolTalk rows (testing)")
    p.add_argument("--mmlu-epochs", type=int, default=3)
    p.add_argument("--mmlu-limit", type=int, default=-1, help="use only the first N MMLU aux rows")
    p.add_argument("--gsm8k-epochs", type=int, default=4)
    p.add_argument("--arc-epochs", type=int, default=1)
    p.add_argument("--identity-size", type=int, default=2000)
    p.add_argument("--identity-epochs", type=int, default=1)
    p.add_argument("--arithmetic-size", type=int, default=20_000, help="'what is 17 * 23' with the calculator")
    p.add_argument("--spelling-size", type=int, default=50_000, help="'spell the word' conversations")
    p.add_argument("--spelling-bee-size", type=int, default=80_000, help="'how many r's' conversations")
    # batch and schedule
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--device-batch-size", type=int, default=16)
    p.add_argument("--total-batch-size", type=int, default=-1, help="-1 = same as pretraining")
    p.add_argument("--num-steps", type=int, default=-1, help="-1 = one pass over the mixture")
    p.add_argument("--embedding-lr", type=float, default=0.3)
    p.add_argument("--unembedding-lr", type=float, default=0.008)
    p.add_argument("--matrix-lr", type=float, default=0.02)
    p.add_argument("--scalar-lr", type=float, default=0.5)
    p.add_argument("--init-lr-frac", type=float, default=0.8, help="start at this fraction of pretraining's peak LR")
    p.add_argument("--warmdown-ratio", type=float, default=0.5, help="decay the LR to 0 over the last half")
    # evaluation and bookkeeping
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-tokens", type=int, default=10 * 2**20)
    p.add_argument("--eval-examples", type=int, default=1000, help="MMLU/ARC questions per eval during training")
    p.add_argument("--final-generative-examples", type=int, default=128, help="GSM8K/spelling problems at the end")
    p.add_argument("--time-limit-minutes", type=float, default=-1)
    p.add_argument("--run", default="", help="W&B run name ('' = no W&B)")
    p.add_argument("--allow-sdpa", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--prepare-only", action="store_true",
                   help="download and cache every dataset, then exit (run on a cheap CPU machine first)")
    return p.parse_args()


def build_mixture(args, split: str):
    """The training mix (split='train') or its held-out counterpart for validation loss."""
    if split == "train":
        smol = SmolTalk("train", stop=None if args.smoltalk_limit < 0 else args.smoltalk_limit)
        tasks = [smol]
        tasks += [MMLU("all", "auxiliary_train", stop=None if args.mmlu_limit < 0 else args.mmlu_limit)] * args.mmlu_epochs
        tasks += [GSM8K("main", "train")] * args.gsm8k_epochs
        tasks += [ARC("ARC-Easy", "train"), ARC("ARC-Challenge", "train")] * args.arc_epochs
        tasks += [Identity(n=args.identity_size, seed=0)] * args.identity_epochs
        tasks += [Arithmetic(n=args.arithmetic_size, split="train", seed=0)]
        tasks += [SimpleSpelling(n=args.spelling_size, split="train", seed=0),
                  SpellingBee(n=args.spelling_bee_size, split="train", seed=0)]
        return Mixture(tasks, seed=42)
    # validation: same kinds of data, never trained on
    return Mixture([SmolTalk("test", stop=5000), MMLU("all", "test", stop=1000), GSM8K("main", "test", stop=200),
                    SpellingBee(n=500, split="test", seed=1)], seed=43)


def any_rank(flag: bool, device) -> bool:
    """True if ANY rank says so (e.g. one GPU ran out of conversations first): everyone stops together."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return flag
    t = torch.tensor([int(flag)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def prepare(args) -> None:
    """Build every dataset once so it's cached on disk; the GPU job then loads it in seconds."""
    for split in ("train", "val"):
        print0(f"{split} mixture: {len(build_mixture(args, split)):,} conversations")
    for task in (MMLU("all", "test"), ARC("ARC-Easy", "test"), ARC("ARC-Challenge", "test"), GSM8K("main", "test"),
                 SpellingBee(n=1000, split="test", seed=1), Arithmetic(n=1000, split="test", seed=1)):
        print0(f"eval {task.name}: {len(task):,}")


def main():
    args = parse_args()
    if args.prepare_only:
        prepare(args)
        return
    torch._dynamo.config.recompile_limit = 64
    d = distributed.setup()
    is_cuda = d.device.type == "cuda"
    base_dir = get_base_dir()
    tag = args.model_tag or args.source_tag
    runlog = RunLog(os.path.join(base_dir, "runs", "sft", tag))
    gpu_name = torch.cuda.get_device_name(d.device) if is_cuda else "cpu"
    print0(f"world size {d.world_size} | device {gpu_name} | dtype {COMPUTE_DTYPE} | attention {BACKEND}")
    if is_cuda and BACKEND != "fa3" and not args.allow_sdpa:
        raise SystemExit("FlashAttention-3 did not load: training would be far slower. Fix it or pass --allow-sdpa.")

    tokenizer = Tokenizer.load(os.path.join(base_dir, "tokenizer"))
    token_bytes = torch.tensor(tokenizer.token_byte_lengths(), dtype=torch.int64, device=d.device)

    # ----- the pretrained model -----
    source_dir = os.path.join(base_dir, "checkpoints", args.source_stage, args.source_tag)
    source_step = checkpoint.latest_step(source_dir) if args.source_step < 0 else args.source_step
    model, base_meta = checkpoint.load_model(source_dir, source_step, device=d.device)
    assert args.seq_len <= model.config.sequence_len
    print0(f"loaded {args.source_stage} model {args.source_tag} step {source_step}")

    # ----- batch and learning rates -----
    total_batch = args.total_batch_size if args.total_batch_size > 0 else base_meta.get("total_batch", REFERENCE_BATCH)
    tokens_per_pass = args.device_batch_size * args.seq_len * d.world_size
    assert total_batch % tokens_per_pass == 0, f"total batch {total_batch} must be a multiple of {tokens_per_pass}"
    grad_accum = total_batch // tokens_per_pass
    lr_scale = (total_batch / REFERENCE_BATCH) ** 0.5  # same batch-size rule as pretraining
    optimizer = build_optimizer(model, embedding_lr=args.embedding_lr * lr_scale,
                                unembedding_lr=args.unembedding_lr * lr_scale, matrix_lr=args.matrix_lr * lr_scale,
                                scalar_lr=args.scalar_lr * lr_scale, weight_decay=0.0)
    peak_lrs = [g["initial_lr"] for g in optimizer.param_groups]
    if args.load_optimizer and args.source_stage != "base":
        print0("not loading optimizer state: only pretraining checkpoints keep it")
    elif args.load_optimizer and base_meta["world_size"] == d.world_size:
        # Momentum buffers and Adam statistics carry on from pretraining. load_state_dict also restores
        # pretraining's final LRs (near zero after its decay), so our own values are set again below.
        optimizer.load_state_dict(checkpoint.load_optimizer_state(source_dir, source_step, d.rank, d.device))
        print0("warm-started the optimizer from pretraining")
    elif args.load_optimizer:
        print0(f"not loading optimizer state: it was saved by {base_meta['world_size']} GPUs, we have {d.world_size}")
    for group, peak in zip(optimizer.param_groups, peak_lrs):
        group["initial_lr"] = group["lr"] = peak * args.init_lr_frac
        if group["kind"] == "muon":
            group["weight_decay"] = 0.0  # pretraining already decayed it to zero; SFT keeps it off
    distributed.broadcast_parameters(model)
    compiled = model if (args.no_compile or not is_cuda) else torch.compile(model, dynamic=False)

    # ----- data -----
    # Rank 0 downloads the datasets first; the others wait, then read them from the shared cache
    # (eight processes downloading the same files at once would race on the cache).
    if not d.is_main:
        distributed.barrier()
    train_set, val_set = build_mixture(args, "train"), build_mixture(args, "val")
    mmlu_eval, arc_eval = MMLU("all", "test"), ARC("ARC-Easy", "test")
    gsm8k_eval, bee_eval = GSM8K("main", "test"), SpellingBee(n=1000, split="test", seed=1)
    arith_eval = Arithmetic(n=1000, split="test", seed=1)
    if d.is_main:
        distributed.barrier()
    print0(f"training mixture: {len(train_set):,} conversations | validation: {len(val_set):,}")
    train_loader = SFTLoader(tokenizer, train_set, args.device_batch_size, args.seq_len, d.rank, d.world_size, d.device)
    eval_steps = max(1, args.eval_tokens // tokens_per_pass)

    if d.is_main and args.run:
        import wandb

        runlog.wandb = wandb.init(project="ashlm", name=args.run, config={**vars(args), "total_batch": total_batch})
    runlog.write_config({"args": vars(args), "stage": "sft", "source": {"stage": args.source_stage, "tag": args.source_tag, "step": source_step},
                         "model_config": base_meta["model_config"], "total_batch": total_batch,
                         "grad_accum": grad_accum, "lr_scale": lr_scale, "train_conversations": len(train_set),
                         "hardware": {"world_size": d.world_size, "device": gpu_name, "attention": BACKEND}})
    runlog.log("start", 0, world_size=d.world_size, device=gpu_name)

    def lr_multiplier(progress: float) -> float:  # flat, then linear decay to 0 over the last half
        if progress < 1 - args.warmdown_ratio:
            return 1.0
        return max(0.0, (1 - progress) / args.warmdown_ratio)

    def muon_momentum(it: int) -> float:
        return 0.85 + (0.95 - 0.85) * min(it / 300, 1)

    def evaluate(step: int, final: bool = False):
        compiled.eval()
        val = SFTLoader(tokenizer, val_set, args.device_batch_size, args.seq_len, d.rank, d.world_size, d.device,
                        loop=True)
        bpb = bits_per_byte(compiled, val, eval_steps, token_bytes)
        compiled.train()
        limit = -1 if final else args.eval_examples  # the uncompiled model: prompt lengths vary
        mmlu = categorical_accuracy(model, tokenizer, mmlu_eval, limit, rank=d.rank, world_size=d.world_size)
        arc = categorical_accuracy(model, tokenizer, arc_eval, limit, rank=d.rank, world_size=d.world_size)
        results = {"bpb": bpb, "mmlu": mmlu, "arc_easy": arc}
        if final:  # generation is slow: only at the end, on a sample of problems
            engine = Engine(model, tokenizer)
            for name, task in [("gsm8k", gsm8k_eval), ("spelling_bee", bee_eval), ("arithmetic", arith_eval)]:
                results[name] = generative_accuracy(engine, task, args.final_generative_examples, max_tokens=384,
                                                    rank=d.rank, world_size=d.world_size, device=d.device)
            # Does it know who it is? Sampled answers to identity questions. Only the main GPU prints and
            # logs results, so only it needs to compute this.
            results["identity"] = identity_rate(engine) if d.is_main else 0.0
        print0(f"step {step:05d} | " + " | ".join(f"{k} {v:.4f}" for k, v in results.items()))
        runlog.log("val", step, **results)
        if d.is_main:
            engine = Engine(model, tokenizer)
            for question in SAMPLE_CHATS:
                reply = engine.complete([{"role": "user", "content": question}], max_tokens=96, temperature=0)[0]
                print0(f"   Q: {question}\n   A: {reply.strip()}")
                runlog.log("sample", step, prompt=question, completion=reply)

    # ----- the loop -----
    sync = torch.cuda.synchronize if is_cuda else (lambda: None)
    peak_flops = H100_BF16_PEAK_FLOPS * d.world_size if is_cuda else float("inf")
    flops_per_token = model.flops_per_token()
    x, y = next(train_loader)
    step, smooth, train_seconds = 0, 0.0, 0.0
    evaluate(0)
    while True:
        # --- one optimizer step over grad_accum micro-batches ---
        sync()
        t0 = time.time()
        progress = train_loader.progress
        lrm, momentum = lr_multiplier(progress), muon_momentum(step)
        for _ in range(grad_accum):
            # Mean over this micro-batch's graded tokens. Summing and dividing ourselves (instead of
            # the default mean) keeps a batch that is all padding from producing 0/0 = NaN.
            loss_sum = compiled(x, targets=y, loss_reduction="sum")
            loss = loss_sum / (y >= 0).sum().clamp(min=1)
            train_loss = loss.detach()
            (loss / grad_accum).backward()
            x, y = next(train_loader)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"] = momentum
        optimizer.step()
        model.zero_grad(set_to_none=True)
        loss_value = distributed.mean_across_ranks(train_loss).item()
        sync()
        dt = time.time() - t0
        if not math.isfinite(loss_value):
            raise SystemExit(f"loss is {loss_value} at step {step}: stopping")
        step += 1
        if step > 10:
            train_seconds += dt
        smooth = 0.9 * smooth + 0.1 * loss_value
        smooth_debiased = smooth / (1 - 0.9**step)
        mfu = 100 * flops_per_token * total_batch / dt / peak_flops
        print0(f"step {step:05d} ({100 * progress:.1f}%) | loss {smooth_debiased:.4f} | lr x{lrm:.2f} | "
               f"{dt * 1000:.0f} ms | MFU {mfu:.1f}%")
        runlog.log("train", step, loss=loss_value, loss_smooth=smooth_debiased, lr_mult=lrm, progress=progress,
                   step_ms=round(dt * 1000, 1), mfu=round(mfu, 2), tokens=step * total_batch,
                   minutes=round(train_seconds / 60, 3))
        if step == 1:
            gc.collect()
            gc.freeze()
            gc.disable()

        # --- stop? (decided identically on every rank) ---
        done = any_rank(train_loader.exhausted, d.device) or (args.num_steps > 0 and step >= args.num_steps)
        out_of_time = args.time_limit_minutes > 0 and distributed.agree(
            train_seconds > 60 * args.time_limit_minutes, d.device)
        if done or out_of_time:
            break
        if args.eval_every > 0 and step % args.eval_every == 0:
            evaluate(step)

    evaluate(step, final=True)
    t_save = time.time()
    checkpoint.save(os.path.join(base_dir, "checkpoints", "sft", tag), step, model, None, rank=d.rank, meta={
        "model_config": base_meta["model_config"], "stage": "sft", "args": vars(args), "world_size": d.world_size,
        "source": {"stage": args.source_stage, "tag": args.source_tag, "step": source_step},
        "total_batch": total_batch, "loop": {"best_val_bpb": None}})
    print0(f"saved SFT model at step {step} in {time.time() - t_save:.1f}s | training time {train_seconds / 60:.1f} min")
    runlog.log("end", step, train_minutes=train_seconds / 60,
               peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30 if is_cuda else None)
    runlog.close()
    if runlog.wandb is not None:
        runlog.wandb.finish()
    distributed.cleanup()


if __name__ == "__main__":
    main()
