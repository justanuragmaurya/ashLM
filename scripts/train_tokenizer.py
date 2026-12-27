"""Train ashLM's tokenizer on ClimbMix and report how well it compresses held-out text.

    python -m scripts.train_tokenizer                     # the real one: 2B characters, 32,768 tokens
    python -m scripts.train_tokenizer --max-chars 2e8     # quicker, for local tests

Writes $ASHLM_BASE_DIR/tokenizer/tokenizer.pkl.
"""

import argparse
import os
import time

from ashlm.common import get_base_dir
from ashlm.dataset import iter_text_batches
from ashlm.tokenizer import SPECIAL_TOKENS, Tokenizer


def training_text(max_chars: int, doc_cap: int):
    """Yield training documents until max_chars characters have been produced.

    Each document is cut to doc_cap characters, so a few huge, repetitive pages (long lists, logs,
    tables) can't dominate the pair counts and fill the vocabulary with their quirks.
    """
    total = 0
    for texts, _ in iter_text_batches("train"):
        for text in texts:
            text = text[:doc_cap]
            yield text
            total += len(text)
            if total >= max_chars:
                return


def report(tok: Tokenizer, num_docs: int = 2000) -> None:
    """Measure compression on validation text the tokenizer never saw during training."""
    docs = []
    for texts, _ in iter_text_batches("val"):
        docs.extend(texts)
        if len(docs) >= num_docs:
            break
    docs = docs[:num_docs]
    n_chars = sum(len(d) for d in docs)
    n_bytes = sum(len(d.encode("utf-8")) for d in docs)
    n_tokens = sum(len(ids) for ids in tok.encode_batch(docs))
    print(f"\nvalidation sample: {num_docs} docs, {n_chars:,} chars, {n_tokens:,} tokens")
    print(f"  {n_chars / n_tokens:.2f} characters per token, {n_bytes / n_tokens:.2f} bytes per token")

    for sample in ["The quick brown fox jumps over the lazy dog.", "Natalia sold 48 clips in April, 1234567 total."]:
        pieces = [tok.decode([i]) for i in tok.encode(sample)]
        print(f"  {sample!r}\n    -> {len(pieces)} tokens: {pieces}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocab-size", type=int, default=32768, help="total tokens, special tokens included")
    parser.add_argument("--max-chars", type=float, default=2e9, help="characters of training text to read")
    parser.add_argument("--doc-cap", type=int, default=10_000, help="max characters taken from one document")
    args = parser.parse_args()

    print(f"training a {args.vocab_size:,}-token tokenizer ({len(SPECIAL_TOKENS)} special) "
          f"on {args.max_chars:,.0f} characters")
    t0 = time.time()
    tok = Tokenizer.train(training_text(int(args.max_chars), args.doc_cap), args.vocab_size)
    print(f"trained in {time.time() - t0:.0f}s; vocab size {tok.vocab_size:,}")
    assert tok.vocab_size == args.vocab_size

    path = tok.save(os.path.join(get_base_dir(), "tokenizer"))
    print(f"saved to {path}")
    report(tok)


if __name__ == "__main__":
    main()
