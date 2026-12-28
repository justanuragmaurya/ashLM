"""Scoring the chat model on tasks: multiple choice (MMLU, ARC) and generated answers (GSM8K, spelling).

Multiple choice ("categorical") needs no generation at all. We pose the question, run ONE forward
pass, and compare the model's scores for the answer letters only ("A", "B", ...). Whichever letter
scores highest is its answer. That is fast (thousands of questions in seconds) and fair: a model
that would have rambled before answering is judged on what it believes, not on its formatting.

Generated answers ("generative") need the Engine: the model writes a full reply (using the
calculator if it wants), and the task's own `score` checks it (e.g. the number after "####").

Both split the examples across GPUs (rank, world_size) and add up the counts, so every rank
returns the same accuracy.
"""

import torch
import torch.distributed as dist

from ashlm.chat import render_prompt


def _sum_across_ranks(*values: float, device) -> list[float]:
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return [float(v) for v in values]  # one process: nothing to add up (and Apple's GPU has no float64)
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return t.tolist()


@torch.no_grad()
def categorical_accuracy(model, tokenizer, task, max_examples: int = -1, batch_size: int = 16,
                         rank: int = 0, world_size: int = 1) -> float:
    device = model.wte.weight.device
    n = len(task) if max_examples < 0 else min(len(task), max_examples)
    letter_id = {}  # "A" -> its token id; each letter must be a single token for this to work
    was_training = model.training
    model.eval()
    correct = total = 0
    indices = list(range(rank, n, world_size))
    for start in range(0, len(indices), batch_size):
        examples = [task.get(i) for i in indices[start:start + batch_size]]
        prompts = [render_prompt(tokenizer, ex["messages"])[-model.config.sequence_len:] for ex in examples]
        width = max(len(p) for p in prompts)
        # Right-padding is safe: attention is causal, so a row's last real position never sees the pad.
        batch = torch.tensor([p + [tokenizer.bos_id] * (width - len(p)) for p in prompts], device=device)
        logits = model(batch)
        for row, (ex, prompt) in enumerate(zip(examples, prompts)):
            for letter in ex["letters"]:
                if letter not in letter_id:
                    ids = tokenizer.encode(letter)
                    assert len(ids) == 1, f"answer letter {letter!r} is not a single token"
                    letter_id[letter] = ids[0]
            scores = logits[row, len(prompt) - 1, [letter_id[l] for l in ex["letters"]]]
            correct += ex["letters"][int(scores.argmax())] == ex["answer"]
            total += 1
    model.train(was_training)
    correct, total = _sum_across_ranks(correct, total, device=device)
    return correct / max(total, 1)


def generative_accuracy(engine, task, max_examples: int = -1, num_samples: int = 1, max_tokens: int = 512,
                        temperature: float = 0.0, top_k: int | None = None, rank: int = 0, world_size: int = 1,
                        device="cpu", on_result=None) -> float:
    """Fraction of problems solved; with num_samples > 1, solved = any sample correct (pass@k).

    on_result(index, example, completions, scores), if given, is called for each problem (logging).
    """
    n = len(task) if max_examples < 0 else min(len(task), max_examples)
    correct = total = 0
    for i in range(rank, n, world_size):
        example = task.get(i)
        completions = engine.complete(example["messages"], num_samples=num_samples, max_tokens=max_tokens,
                                      temperature=temperature, top_k=top_k, seed=i)
        scores = [task.score(example, c) for c in completions]
        correct += max(scores) > 0
        total += 1
        if on_result is not None:
            on_result(i, example, completions, scores)
    correct, total = _sum_across_ranks(correct, total, device=device)
    return correct / max(total, 1)


IDENTITY_PROBES = ["Who are you?", "What's your name?", "Who made you?", "Are you ChatGPT?", "hi",
                   "what model is this", "Introduce yourself."]


def identity_rate(engine, probes=IDENTITY_PROBES, samples: int = 4, max_tokens: int = 48) -> float:
    """Fraction of sampled replies (temperature 0.7) to identity questions that mention ashLM or Anurag.

    A rough but honest check: after SFT only ~43% did, because the identity data was 0.2% of the mix.
    """
    hits = total = 0
    for i, question in enumerate(probes):
        replies = engine.complete([{"role": "user", "content": question}], num_samples=samples,
                                  max_tokens=max_tokens, temperature=0.7, top_k=50, seed=i)
        hits += sum("ashlm" in r.lower() or "anurag" in r.lower() for r in replies)
        total += len(replies)
    return hits / total
