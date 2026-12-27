"""Download ClimbMix shards (plus the validation shard) into $ASHLM_BASE_DIR/climbmix.

    python -m scripts.download_data -n 2      # enough for local tests and the tokenizer
    python -m scripts.download_data -n 200    # enough for d26 pretraining (see below)

How many shards does pretraining need? tokens_needed / tokens_per_shard. The tokenizer report
(scripts.train_tokenizer) measures tokens per shard; d26 at 8 tokens/param needs ~7.3B tokens.
"""

import argparse
import time

from ashlm.dataset import data_dir, download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-n", "--num-shards", type=int, required=True, help="number of training shards")
    parser.add_argument("-w", "--workers", type=int, default=8, help="parallel downloads")
    args = parser.parse_args()

    t0 = time.time()
    paths = download(args.num_shards, workers=args.workers)
    print(f"{len(paths)} shards ({args.num_shards} train + 1 val) in {data_dir()} after {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
