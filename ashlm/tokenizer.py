"""ashLM's tokenizer: byte-level BPE with a 32,768-token vocabulary.

Two libraries, two jobs:
- rustbpe *learns* the vocabulary (which byte pairs to merge) from our training text. Run once.
- tiktoken *applies* the learned vocabulary to text, fast, every time we need tokens.
"""

import base64
import os
import pickle

import rustbpe
import tiktoken

# Tokens with a fixed meaning, never produced by ordinary text. They get the last IDs in the vocab.
SPECIAL_TOKENS = [
    "<|bos|>",  # beginning of sequence: starts every document in pretraining
    "<|user_start|>",  # chat format: what the user said ...
    "<|user_end|>",
    "<|assistant_start|>",  # ... and what ashLM answers
    "<|assistant_end|>",  # ashLM emits this when it is done talking
    "<|python_start|>",  # ashLM calls the calculator: <|python_start|>12*7<|python_end|>
    "<|python_end|>",
    "<|output_start|>",  # the calculator's result is inserted here: <|output_start|>84<|output_end|>
    "<|output_end|>",
    "<|image_start|>",  # reserved for possible image input later; unused for now
    "<|image_end|>",
]

# Before BPE runs, text is cut into chunks with this regex, and merges never cross chunk borders.
# It is GPT-4's pattern with one change: numbers are cut into chunks of at most 2 digits (\p{N}{1,2}
# instead of {1,3}), so "1234567" always becomes "12" "34" "56" "7", never an arbitrary mix.
# Pieces, in order: English contractions ('s 't 'll ...) | words with an optional leading symbol |
# 1-2 digit numbers | punctuation runs | newlines | other whitespace.
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


class Tokenizer:
    def __init__(self, encoding: tiktoken.Encoding):
        self.enc = encoding
        self.bos_id = self.special_id("<|bos|>")

    # ----- creating -----

    @classmethod
    def train(cls, text_iterator, vocab_size: int) -> "Tokenizer":
        """Learn a vocabulary of exactly `vocab_size` tokens: 256 bytes + merges + special tokens."""
        bpe = rustbpe.Tokenizer()
        bpe.train_from_iterator(text_iterator, vocab_size - len(SPECIAL_TOKENS), pattern=SPLIT_PATTERN)
        ranks = dict(bpe.get_mergeable_ranks())  # {token bytes: token id}, ids 0..vocab-12
        return cls._build(ranks)

    @classmethod
    def _build(cls, mergeable_ranks: dict[bytes, int]) -> "Tokenizer":
        first_special = len(mergeable_ranks)
        special = {token: first_special + i for i, token in enumerate(SPECIAL_TOKENS)}
        enc = tiktoken.Encoding(
            name="ashlm", pat_str=SPLIT_PATTERN, mergeable_ranks=mergeable_ranks, special_tokens=special
        )
        return cls(enc)

    def save(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "tokenizer.pkl")
        with open(path, "wb") as f:
            # Only plain data (pattern + merges), so the file stays readable even if this class changes.
            pickle.dump({"pattern": SPLIT_PATTERN, "mergeable_ranks": self.enc._mergeable_ranks}, f)
        return path

    def save_tiktoken(self, directory: str) -> str:
        """The same vocabulary as plain text, one "base64(token bytes) id" line per token.

        This is tiktoken's own file format. Unlike a pickle, loading it can never run code, which is
        why the Hugging Face release uses it. The split pattern and special tokens live in the code.
        """
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "tokenizer.tiktoken")
        ranks = sorted(self.enc._mergeable_ranks.items(), key=lambda kv: kv[1])
        with open(path, "w") as f:
            for token, rank in ranks:
                f.write(f"{base64.b64encode(token).decode()} {rank}\n")
        return path

    @classmethod
    def load(cls, directory: str) -> "Tokenizer":
        """Loads tokenizer.pkl (written by training) or tokenizer.tiktoken (the public release)."""
        text_path = os.path.join(directory, "tokenizer.tiktoken")
        if not os.path.exists(os.path.join(directory, "tokenizer.pkl")) and os.path.exists(text_path):
            ranks = {}
            with open(text_path) as f:
                for line in f:
                    if line.strip():
                        token, rank = line.split()
                        ranks[base64.b64decode(token)] = int(rank)
            return cls._build(ranks)
        with open(os.path.join(directory, "tokenizer.pkl"), "rb") as f:
            data = pickle.load(f)
        assert data["pattern"] == SPLIT_PATTERN, "tokenizer was trained with a different split pattern"
        return cls._build(data["mergeable_ranks"])

    # ----- using -----

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    def special_id(self, token: str) -> int:
        return self.enc.encode_single_token(token)

    def encode(self, text: str, bos: bool = False) -> list[int]:
        """Text -> token IDs. Special-token strings inside `text` are treated as plain text.

        That matters: a web page containing the characters "<|assistant_end|>" must not be able to
        inject a real control token. Special tokens only ever enter through our own code.
        """
        ids = self.enc.encode_ordinary(text)
        return [self.bos_id] + ids if bos else ids

    def encode_batch(self, texts: list[str], bos: bool = False, num_threads: int = 8) -> list[list[int]]:
        """Many texts at once, spread over CPU threads (tiktoken's Rust core releases the GIL)."""
        batch = self.enc.encode_ordinary_batch(texts, num_threads=num_threads)
        return [[self.bos_id] + ids for ids in batch] if bos else batch

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)

    def token_byte_lengths(self) -> list[int]:
        """How many bytes of text each token ID stands for (0 for special tokens).

        Used to measure loss in bits per *byte* rather than per token, which makes losses comparable
        across tokenizers: a tokenizer with bigger tokens has a higher per-token loss but not per byte.
        """
        special = set(self.enc._special_tokens.values())
        return [0 if i in special else len(self.enc.decode_single_token_bytes(i)) for i in range(self.vocab_size)]
