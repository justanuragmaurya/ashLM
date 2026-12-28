"""What every task shares: the Task interface, the Mixture of tasks, and Hugging Face loading.

A task is a list of conversations (see ashlm/chat.py for the format). Three kinds:
  - "chat":        only for training (SmolTalk, Identity, SimpleSpelling).
  - "categorical": multiple choice; the reply is one letter, so evals can compare the model's
                   probabilities for "A", "B", ... instead of sampling text (MMLU, ARC).
  - "generative":  the model writes a free answer that `score` checks (GSM8K, SpellingBee).
"""

import os

import numpy as np

from ashlm.common import get_base_dir


class Task:
    """A sliceable list of conversations. Subclasses implement `_size` and `_example`.

    `start`/`stop` pick a window of rows (e.g. the first 500 test questions for a quick eval).
    Hugging Face tasks shuffle their rows once with a fixed seed, so a window is a fair sample
    rather than, say, the first few MMLU subjects in alphabetical order.
    """

    name: str = "task"
    kind: str = "chat"

    def __init__(self, start: int = 0, stop: int | None = None):
        assert start >= 0 and (stop is None or stop >= start), f"bad slice [{start}:{stop}]"
        self.start, self.stop = start, stop

    def _size(self) -> int:
        raise NotImplementedError

    def _example(self, i: int) -> dict:
        raise NotImplementedError

    def __len__(self) -> int:
        size = self._size()
        stop = size if self.stop is None else min(self.stop, size)
        return max(0, stop - self.start)

    def get(self, i: int) -> dict:
        """Example i of this slice: {"messages": [...], **extra fields}."""
        if not 0 <= i < len(self):
            raise IndexError(f"{self.name}: index {i} out of range for {len(self)} examples")
        return self._example(self.start + i)

    __getitem__ = get

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, kind={self.kind!r}, len={len(self)})"


class Mixture(Task):
    """Several tasks shuffled into one stream, so every SFT batch sees a bit of everything.

    Training on tasks one after another would make the model forget the early ones; shuffling
    them together avoids that. Listing a task twice trains on it twice (two epochs): each copy
    gets its own, independently shuffled positions.
    """

    kind = "chat"

    def __init__(self, tasks: list[Task], seed: int = 42, start: int = 0, stop: int | None = None):
        super().__init__(start, stop)
        self.tasks = tasks
        self.name = "mixture(" + ",".join(t.name for t in tasks) + ")"
        lengths = [len(t) for t in tasks]
        # One (task, row) pair per example, built once. Two int arrays rather than a list of tuples:
        # a 500K-row mixture then costs ~8 MB instead of ~80 MB of Python objects.
        which = np.repeat(np.arange(len(tasks)), lengths)
        row = np.concatenate([np.arange(n) for n in lengths]) if tasks else np.zeros(0, dtype=np.int64)
        order = np.random.default_rng(seed).permutation(len(which))
        self._which, self._row = which[order], row[order]

    def _size(self) -> int:
        return len(self._which)

    def _example(self, i: int) -> dict:
        return self.tasks[int(self._which[i])].get(int(self._row[i]))


def load_hf(path: str, config: str | None, split: str):
    """Load a Hugging Face dataset, cached under our base dir (so on Modal it lives on the Volume)."""
    import datasets  # imported here so that tests and tasks that never touch the Hub don't pay for it

    return datasets.load_dataset(path, config, split=split, cache_dir=os.path.join(get_base_dir(), "hf_datasets"))


def shuffled_order(indices, seed: int = 42) -> np.ndarray:
    """A fixed random order of the given row indices (see Task's note on why we shuffle)."""
    return np.random.default_rng(seed).permutation(np.asarray(indices, dtype=np.int64))


def render_choices(question: str, letters: list[str], choices: list[str]) -> str:
    """The user message for a multiple-choice question, shared by MMLU and ARC.

    Each letter starts its own line ("\nA. ..."), so in the prompt it is the same token "A" that
    the assistant answers with (a token " A" with a leading space would be a different id, and
    small models notice the mismatch).
    """
    lines = [question.strip(), ""] + [f"{letter}. {choice}" for letter, choice in zip(letters, choices)]
    return "\n".join(lines) + "\n\nAnswer with the letter of the correct choice."


def choice_conversation(question: str, letters: list[str], choices: list[str], answer: str, **extra) -> dict:
    """A categorical example: the question with its choices, answered by exactly one letter."""
    assert answer in letters, f"answer {answer!r} is not one of {letters}"
    return {
        "messages": [
            {"role": "user", "content": render_choices(question, letters, choices)},
            {"role": "assistant", "content": answer},
        ],
        "letters": list(letters),
        "answer": answer,
        **extra,
    }
