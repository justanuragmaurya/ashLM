"""MMLU: 4-way multiple choice over 57 school and professional subjects (cais/mmlu).

"test" (14K) is the standard benchmark. "auxiliary_train" (~100K questions borrowed from other
multiple-choice datasets) is what we train on, so the model learns the *format* (read the choices,
reply with one letter) without ever seeing the test questions.
"""

from ashlm.tasks.base import Task, choice_conversation, load_hf, shuffled_order

LETTERS = ["A", "B", "C", "D"]


def mmlu_conversation(row: dict) -> dict:
    """One Hugging Face MMLU row -> a categorical example."""
    # In some versions of the dataset, auxiliary_train rows are wrapped as {"train": {...the row...}}.
    if "question" not in row and isinstance(row.get("train"), dict):
        row = row["train"]
    choices = row["choices"]
    letters = LETTERS[:len(choices)]
    return choice_conversation(row["question"], letters, choices, letters[row["answer"]],
                               subject=row.get("subject") or "")


class MMLU(Task):
    """MMLU questions, shuffled once with a fixed seed."""

    kind = "categorical"

    def __init__(self, subset: str = "all", split: str = "test", start: int = 0, stop: int | None = None):
        super().__init__(start, stop)
        assert split in ("auxiliary_train", "test", "validation", "dev"), f"bad MMLU split {split}"
        self.name = f"mmlu-{split}"
        self.ds = load_hf("cais/mmlu", subset, split)
        self._order = shuffled_order(range(len(self.ds)))

    def _size(self) -> int:
        return len(self._order)

    def _example(self, i: int) -> dict:
        return mmlu_conversation(self.ds[int(self._order[i])])
