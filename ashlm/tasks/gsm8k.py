"""GSM8K: grade-school math word problems with worked solutions (openai/gsm8k).

The reference solutions mark each arithmetic step as a calculator call, e.g.
    "She earned 12/60 = $<<12/60=0.2>>0.2 per minute.\n...\n#### 10"
We turn each <<expr=result>> into a python part (the model writes it) followed by a python_output part
(our calculator writes it at run time), so ashLM learns to hand arithmetic to the calculator instead of
guessing digits. The "#### 10" line stays: it is how answers are read back out (here and in RL).
"""

import re

from ashlm.tasks.base import Task, load_hf, shuffled_order

_CALL = re.compile(r"<<([^<>]*)>>")


def parse_solution(answer: str) -> list[dict]:
    """GSM8K solution text -> assistant parts (text / python / python_output)."""
    parts = []
    pos = 0
    for call in _CALL.finditer(answer):
        if call.start() > pos:
            parts.append({"type": "text", "text": answer[pos:call.start()]})
        expr, sep, result = call.group(1).rpartition("=")  # split on the LAST "=" (the result never has one)
        if not sep:  # no "=" at all (rare): a call with no recorded output
            expr, result = result, ""
        parts.append({"type": "python", "text": expr})
        parts.append({"type": "python_output", "text": result})
        pos = call.end()
    if pos < len(answer):
        parts.append({"type": "text", "text": answer[pos:]})
    return parts


def gsm8k_conversation(row: dict) -> dict:
    """One Hugging Face GSM8K row -> a generative example (`answer` is the reference number)."""
    return {
        "messages": [
            {"role": "user", "content": row["question"]},
            {"role": "assistant", "content": parse_solution(row["answer"])},
        ],
        "answer": extract_answer(row["answer"]),
    }


def extract_answer(text: str) -> str | None:
    """The number after the last "####" in `text`, cleaned of commas, $ and spaces; None if absent."""
    if "####" not in text:
        return None
    tail = text.rsplit("####", 1)[1].replace(",", "").replace("$", "").strip()
    match = re.match(r"-?\d+(\.\d+)?", tail)
    return match.group(0) if match else None


def same_number(a: str | None, b: str | None) -> bool:
    """Numeric equality, so "18", "18.0" and "18.00" all count as the same answer."""
    try:
        return a is not None and b is not None and float(a) == float(b)
    except ValueError:
        return False


class GSM8K(Task):
    """GSM8K problems, shuffled once with a fixed seed. Scored by the final "#### N" answer."""

    kind = "generative"

    def __init__(self, subset: str = "main", split: str = "test", start: int = 0, stop: int | None = None):
        super().__init__(start, stop)
        assert subset in ("main", "socratic") and split in ("train", "test"), f"bad GSM8K {subset}/{split}"
        self.name = f"gsm8k-{split}"
        self.ds = load_hf("openai/gsm8k", subset, split)
        self._order = shuffled_order(range(len(self.ds)))

    def _size(self) -> int:
        return len(self._order)

    def _example(self, i: int) -> dict:
        return gsm8k_conversation(self.ds[int(self._order[i])])

    def score(self, example: dict, completion: str) -> float:
        """1.0 if the completion's final "#### N" equals the reference number, else 0.0."""
        return float(same_number(extract_answer(completion), example["answer"]))
