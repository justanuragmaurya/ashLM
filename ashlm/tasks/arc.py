"""ARC: grade-school science multiple choice (allenai/ai2_arc), in Easy and Challenge sets."""

from ashlm.tasks.base import Task, choice_conversation, load_hf, shuffled_order


def normalize_label(label: str) -> str:
    """A few ARC questions label choices "1".."4" instead of "A".."D"; map them to letters."""
    return "ABCDE"[int(label) - 1] if label.isdigit() else label


def arc_conversation(row: dict) -> dict:
    """One Hugging Face ARC row -> a categorical example (3 to 5 choices, so letters vary)."""
    letters = [normalize_label(label) for label in row["choices"]["label"]]
    return choice_conversation(row["question"], letters, row["choices"]["text"], normalize_label(row["answerKey"]))


class ARC(Task):
    """ARC-Easy or ARC-Challenge questions, shuffled once with a fixed seed."""

    kind = "categorical"

    def __init__(self, subset: str = "ARC-Easy", split: str = "test", start: int = 0, stop: int | None = None):
        super().__init__(start, stop)
        assert subset in ("ARC-Easy", "ARC-Challenge"), f"bad ARC subset {subset}"
        assert split in ("train", "validation", "test"), f"bad ARC split {split}"
        self.name = f"{subset.lower()}-{split}"
        self.ds = load_hf("allenai/ai2_arc", subset, split)
        self._order = shuffled_order(range(len(self.ds)))

    def _size(self) -> int:
        return len(self._order)

    def _example(self, i: int) -> dict:
        return arc_conversation(self.ds[int(self._order[i])])
