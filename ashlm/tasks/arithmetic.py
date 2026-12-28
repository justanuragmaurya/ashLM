"""Arithmetic: bare calculations ("What is 17 * 23?") answered with the calculator.

After SFT, ashLM used the calculator on GSM8K-style word problems but did long multiplication "by
hand" (and got it wrong) when simply asked "What is 17 * 23?". The only tool-use examples it saw were
word problems. These synthetic conversations show the same habit on plain questions:

    user:      What is 17 * 23?
    assistant: <|python_start|>17*23<|python_end|><|output_start|>391<|output_end|>17 * 23 = 391.

The expression goes to the calculator written compactly (17*23) and the answer is restated in words,
so the final number is in the model's own text (where `score`, and RL, can read it).
"""

import random
import re

from ashlm.engine import calculator
from ashlm.tasks.base import Task

OPS = [("+", "plus"), ("-", "minus"), ("*", "times"), ("/", "divided by")]
PROMPTS = ["What is {e}?", "what's {e}", "Calculate {e}.", "Compute {e}", "{e} = ?", "What does {e} equal?",
           "Can you work out {w}?", "What is {w}?", "how much is {w}", "Quick question: {e}?"]


def _operand(rng: random.Random) -> int:
    digits = rng.choice([1, 2, 2, 3, 3, 4])
    return rng.randint(10 ** (digits - 1) if digits > 1 else 0, 10**digits - 1)


class Arithmetic(Task):
    """n generated problems: 2-3 integers with + - * /, asked in varied ways, solved by the calculator."""

    kind = "generative"

    def __init__(self, n: int = 10_000, split: str = "train", seed: int = 0, start: int = 0, stop: int | None = None):
        super().__init__(start, stop)
        assert split in ("train", "test")
        self.n, self.split, self.seed = n, split, seed
        self.name = f"arithmetic-{split}"

    def _size(self) -> int:
        return self.n

    def _example(self, i: int) -> dict:
        rng = random.Random(f"arithmetic-{self.seed}-{self.split}-{i}")
        while True:
            numbers = [_operand(rng) for _ in range(rng.choice([2, 2, 2, 3]))]
            ops = [rng.choice(OPS) for _ in range(len(numbers) - 1)]
            if any(sym == "/" and n == 0 for (sym, _), n in zip(ops, numbers[1:])):
                continue  # no division by zero
            compact = str(numbers[0]) + "".join(sym + str(n) for (sym, _), n in zip(ops, numbers[1:]))
            result = calculator(compact)
            # Keep answers a person would write: no 3.8e-05, at most 4 decimals (so most divisions are exact).
            if result is not None and "e" not in result and len(result.partition(".")[2]) <= 4:
                break
        spaced = str(numbers[0]) + "".join(f" {sym} {n}" for (sym, _), n in zip(ops, numbers[1:]))
        worded = str(numbers[0]) + "".join(f" {word} {n}" for (_, word), n in zip(ops, numbers[1:]))
        question = rng.choice(PROMPTS).format(e=spaced, w=worded)
        reply = [{"type": "python", "text": compact}, {"type": "python_output", "text": result},
                 {"type": "text", "text": f"{spaced} = {result}."}]
        return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": reply}],
                "answer": result}

    def score(self, example: dict, completion: str) -> float:
        """1.0 if the last number in the reply equals the answer."""
        numbers = re.findall(r"-?\d+(?:\.\d+)?", completion.replace(",", ""))
        return float(bool(numbers) and float(numbers[-1]) == float(example["answer"]))
