"""Spelling tasks: teach ashLM what letters are inside its tokens.

A language model never sees letters: "strawberry" reaches it as tokens like "st|raw|berry". So it can't
"look" at a word to count r's. These synthetic tasks teach it to first write the word out one letter
per token, and then work on the letters, which is something it *can* do:

  SimpleSpelling: "Spell the word: apple"            -> "a,p,p,l,e"
  SpellingBee:    "How many r's are in strawberry?"  -> spell it with a running count, double-check
                                                         with the calculator, "The answer is 3."

Why "a,p,p,l,e" with commas: with our tokenizer every letter then becomes its own bare token ("a" "," "p"),
while dashes merge into tokens like "-p" and spaces into " p": a different token than the letter alone.

Words come from the dwyl English word list. About 10% of words (chosen by a hash of the word, so the
choice never changes) are reserved for split="test", so test words never appear in training.
"""

import os
import random
import re
import urllib.request
import zlib

from ashlm.common import get_base_dir
from ashlm.tasks.base import Task

WORDS_URL = "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt"


def filter_words(words) -> list[str]:
    """Plain lowercase a-z words of 3 to 12 letters, deduplicated and sorted (so order is stable)."""
    return sorted({w for w in words if w.isascii() and w.isalpha() and w.islower() and 3 <= len(w) <= 12})


def load_words() -> list[str]:
    """The word list, downloaded once into the base dir (written to a temp file, then renamed, so that
    several processes downloading at once never leave a half-written file behind)."""
    path = os.path.join(get_base_dir(), "words_alpha.txt")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        urllib.request.urlretrieve(WORDS_URL, tmp)
        os.replace(tmp, path)
    with open(path) as f:
        return filter_words(f.read().split())


def is_test_word(word: str) -> bool:
    """A stable ~10% of words belong to the test split (crc32 is the same on every machine and run)."""
    return zlib.crc32(word.encode()) % 10 == 0


def spell(word: str) -> str:
    return ",".join(word)


class _WordTask(Task):
    """Shared plumbing: pick this split's words and build example i from its own seeded RNG.

    Examples are generated on demand rather than stored, so n can be large for free. Each one gets
    a fresh RNG seeded by (seed, split, i): the same index always gives the same conversation.
    """

    def __init__(self, n: int, split: str, seed: int, words: list[str] | None, start: int, stop: int | None):
        super().__init__(start, stop)
        assert split in ("train", "test"), f"split must be train|test, got {split}"
        words = filter_words(words) if words is not None else load_words()
        self.words = [w for w in words if is_test_word(w) == (split == "test")]
        assert self.words, f"no words left for split {split}"
        self.n, self.split, self.seed = n, split, seed

    def _size(self) -> int:
        return self.n

    def _rng(self, i: int) -> random.Random:
        return random.Random(f"{type(self).__name__}-{self.seed}-{self.split}-{i}")  # str seeds are stable


class SimpleSpelling(_WordTask):
    """'Spell the word: apple' -> 'a,p,p,l,e'."""

    kind = "chat"
    PROMPTS = ["Spell the word: {w}", "How do you spell {w}?", "Spell {w}", "Can you spell \"{w}\" for me?",
               "spell {w} letter by letter", "What are the letters in {w}?", "Spell out the word '{w}'.",
               "how is {w} spelled"]

    def __init__(self, n: int = 10_000, split: str = "train", seed: int = 0, words: list[str] | None = None,
                 start: int = 0, stop: int | None = None):
        super().__init__(n, split, seed, words, start, stop)
        self.name = f"simple-spelling-{split}"

    def _example(self, i: int) -> dict:
        rng = self._rng(i)
        word = rng.choice(self.words)
        return {"messages": [{"role": "user", "content": rng.choice(self.PROMPTS).format(w=word)},
                             {"role": "assistant", "content": spell(word)}]}


def count_letter_parts(word: str, letter: str) -> list[dict]:
    """The worked answer to "how many <letter> in <word>": manual count, calculator check, final line."""
    lines, count = [], 0
    for ch in word:
        if ch == letter:
            count += 1
            lines.append(f"{ch} ({count})")  # running count only on matches, so it's easy to follow
        else:
            lines.append(ch)
    manual = (f"Let me spell \"{word}\" one letter per line and count each {letter}:\n" + "\n".join(lines)
              + f"\nCounting by hand I get {count}. Let me double-check with the calculator: ")
    return [
        {"type": "text", "text": manual},
        {"type": "python", "text": f'"{word}".count("{letter}")'},
        {"type": "python_output", "text": str(count)},
        {"type": "text", "text": f"\nThe answer is {count}."},
    ]


class SpellingBee(_WordTask):
    """'How many r's are in strawberry?' -> spell with a running count, check with the calculator."""

    kind = "generative"
    PROMPTS = ["How many {l}'s are in {w}?", "How many times does the letter {l} appear in {w}?",
               "Count the number of {l} in {w}.", "How many {l} are there in the word {w}?",
               "how many {l}s in {w}", "In the word {w}, how many times does {l} occur?",
               "What is the count of the letter {l} in {w}?", "{w}: how many {l}?"]

    def __init__(self, n: int = 10_000, split: str = "train", seed: int = 0, words: list[str] | None = None,
                 start: int = 0, stop: int | None = None):
        super().__init__(n, split, seed, words, start, stop)
        self.name = f"spelling-bee-{split}"

    def _example(self, i: int) -> dict:
        rng = self._rng(i)
        word = rng.choice(self.words)
        # Mostly ask about a letter that is in the word; sometimes any letter, so "0" is a possible answer.
        letter = rng.choice(word) if rng.random() < 0.75 else rng.choice("abcdefghijklmnopqrstuvwxyz")
        # Vary how the question is written: quoted or not, uppercase letter or word sometimes.
        template = rng.choice(self.PROMPTS)
        plural = "{l}s" in template or "{l}'s" in template  # "r's" reads fine, "'r''s" does not: no quotes there
        shown_letter = rng.choice([letter, letter, letter.upper()] + ([] if plural else [f"'{letter}'", f'"{letter}"']))
        shown_word = rng.choice([word, word, word, f'"{word}"', word.upper(), word.capitalize()])
        question = template.format(l=shown_letter, w=shown_word)
        question = question[0].upper() + question[1:] if rng.random() < 0.5 else question
        return {
            "messages": [{"role": "user", "content": question},
                         {"role": "assistant", "content": count_letter_parts(word, letter)}],
            "answer": word.count(letter),
        }

    def score(self, example: dict, completion: str) -> float:
        """1.0 if the last whole number in the completion is the right count."""
        numbers = re.findall(r"\d+", completion)
        return float(bool(numbers) and int(numbers[-1]) == example["answer"])
