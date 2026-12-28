"""Reinforcement learning from verifiable rewards: the pieces of one RL step (a simplified GRPO).

For one GSM8K problem:
  1. rollout: ashLM writes num_samples different answers (temperature 1, calculator on).
  2. reward:  each answer gets 1.0 if its final "#### N" is right, else 0.0 (the task's `score`).
  3. advantage = reward - mean reward of the group. Right answers to a problem the model usually
     misses get a big push (+0.9); a right answer everyone gets gets almost none; wrong answers to a
     problem others solved are pushed down. A group that is all right or all wrong teaches nothing.
  4. loss = -sum(advantage * log p(token)) over the tokens the model CHOSE, i.e. raise the
     probability of everything in better-than-average answers, lower it in worse ones.

What's left out vs. full GRPO/PPO, on purpose (as in nanochat): no reference-model KL penalty and no
ratio clipping (we take exactly one gradient step per batch of fresh samples, so the samples always
come from the current model), and no division by the reward standard deviation.

Never graded: the prompt (the model didn't write it) and calculator outputs that our code injected
(forced=1): rewarding the model for "choosing" text it didn't choose would be noise.
"""

from dataclasses import dataclass

import torch

from ashlm.chat import render_prompt


@dataclass
class Rollout:
    prompt: list[int]
    completions: list[list[int]]  # sampled tokens per answer (ending with <|assistant_end|> if it finished)
    forced: list[list[int]]  # 1 where the token was injected by the calculator
    texts: list[str]
    rewards: list[float]

    @property
    def advantages(self) -> list[float]:
        mean = sum(self.rewards) / len(self.rewards)
        return [r - mean for r in self.rewards]


def rollout(engine, task, example: dict, num_samples: int, max_tokens: int, temperature: float = 1.0,
            top_k: int | None = 50, seed: int | None = None) -> Rollout:
    prompt = render_prompt(engine.tokenizer, example["messages"])
    completions, forced = engine.generate_batch(prompt, num_samples=num_samples, max_tokens=max_tokens,
                                                temperature=temperature, top_k=top_k, seed=seed)
    stop = engine.stop_tokens
    texts = [engine.tokenizer.decode(c[:-1] if c and c[-1] in stop else c) for c in completions]
    rewards = [task.score(example, t) for t in texts]
    return Rollout(prompt, completions, forced, texts, rewards)


def training_batch(r: Rollout, pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(inputs, targets, advantages): one row per answer, prompt + answer, right-padded.

    targets are -1 (ignored) on the prompt, on injected calculator tokens and on padding, so the loss
    only covers tokens the model sampled itself.
    """
    rows = [r.prompt + c for c in r.completions]
    graded = [[0] * len(r.prompt) + [1 - f for f in fz] for fz in r.forced]
    width = max(len(row) for row in rows)
    ids = torch.tensor([row + [pad_id] * (width - len(row)) for row in rows], dtype=torch.long)
    mask = torch.tensor([g + [0] * (width - len(g)) for g in graded], dtype=torch.bool)
    inputs, targets = ids[:, :-1], ids[:, 1:].clone()
    targets[~mask[:, 1:]] = -1
    advantages = torch.tensor(r.advantages, dtype=torch.float32)
    return inputs.to(device), targets.to(device), advantages.to(device)


def policy_gradient_loss(model, inputs, targets, advantages, normalizer: float) -> torch.Tensor:
    """-(sum of advantage * log p over graded tokens) / normalizer.

    The model's loss with reduction="none" is -log p per target (0 where target is -1). Dividing by
    the total number of graded tokens in the whole step keeps the step size independent of how long
    the answers were and how many problems each GPU handled.
    """
    nll = model(inputs, targets=targets, loss_reduction="none").view_as(inputs).float()
    return (nll * advantages.unsqueeze(1)).sum() / normalizer
