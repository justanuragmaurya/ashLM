"""ClimbMix pretraining data: download shards and stream documents from them.

Source: karpathy/climbmix-400b-shuffle on Hugging Face, a plain-text, pre-shuffled repackaging of
NVIDIA's ClimbMix (license CC-BY-NC-4.0, so non-commercial use only). Each shard is a ~90MB Parquet
file with one `text` column, one web document per row. Shards 0..6541 are training data; the last
shard, 6542, is never trained on and serves as the validation set.
"""

import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import pyarrow.parquet as pq

from ashlm.common import get_base_dir

BASE_URL = "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main"
VAL_SHARD = 6542  # the last shard in the dataset


def shard_name(index: int) -> str:
    return f"shard_{index:05d}.parquet"


def data_dir() -> str:
    path = os.path.join(get_base_dir(), "climbmix")
    os.makedirs(path, exist_ok=True)
    return path


def download_shard(index: int, attempts: int = 5) -> str:
    """Download one shard. Safe to call again: finished shards are skipped.

    The file is written under a temporary name and only renamed once it is complete and readable,
    so an interrupted download can never be mistaken for a good shard.
    """
    path = os.path.join(data_dir(), shard_name(index))
    if os.path.exists(path):
        return path
    url = f"{BASE_URL}/{shard_name(index)}"
    partial = path + ".partial"
    for attempt in range(1, attempts + 1):
        try:
            urllib.request.urlretrieve(url, partial)
            pq.ParquetFile(partial)  # reads the footer; raises if the file is truncated or corrupt
            os.replace(partial, path)  # atomic: the shard appears all at once or not at all
            return path
        except Exception as e:
            if os.path.exists(partial):
                os.remove(partial)
            if attempt == attempts:
                raise RuntimeError(f"giving up on {url} after {attempts} attempts: {e}") from e
            wait = 2**attempt + random.random()  # exponential backoff: 2s, 4s, 8s, ...
            print(f"{shard_name(index)}: attempt {attempt} failed ({e}); retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def download(num_train_shards: int, workers: int = 8) -> list[str]:
    """Download the first `num_train_shards` training shards plus the validation shard, in parallel.

    Threads (not processes) are enough: downloading waits on the network, not the CPU.
    """
    indices = list(range(num_train_shards)) + [VAL_SHARD]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(download_shard, indices))


def list_shards(split: str) -> list[str]:
    """Paths of the downloaded shards for 'train' or 'val', in order."""
    assert split in ("train", "val"), split
    names = sorted(n for n in os.listdir(data_dir()) if n.startswith("shard_") and n.endswith(".parquet"))
    val_name = shard_name(VAL_SHARD)
    names = [n for n in names if n != val_name] if split == "train" else [n for n in names if n == val_name]
    return [os.path.join(data_dir(), n) for n in names]


def iter_text_batches(
    split: str,
    rank: int = 0,
    world_size: int = 1,
    start: tuple[int, int] = (0, 0),
    after: tuple[int, int] | None = None,
) -> Iterator[tuple[list[str], tuple[int, int]]]:
    """Stream documents one Parquet row group (a block of ~1000 rows) at a time.

    Yields (documents, position), where position = (shard number in the list, row group in the shard).

    - Multi-GPU: with world_size processes, process `rank` takes every world_size-th row group, so no
      two GPUs ever train on the same document.
    - Resuming: pass a saved position as `start` to skip everything before it, or as `after` to also
      skip that position itself. A data loader saves the last row group it *read*, so it resumes with
      `after`: that row group was already used, and reading it again would repeat its documents.
    """
    paths = list_shards(split)
    assert paths, f"no {split} shards in {data_dir()}; run `python -m scripts.download_data` first"
    counter = 0  # global row-group counter, identical on every rank, used to deal row groups out
    for shard_i, path in enumerate(paths):
        parquet = pq.ParquetFile(path)
        for group_i in range(parquet.num_row_groups):
            mine = counter % world_size == rank
            counter += 1
            if not mine or (shard_i, group_i) < start or (after is not None and (shard_i, group_i) <= after):
                continue
            texts = parquet.read_row_group(group_i, columns=["text"]).column("text").to_pylist()
            yield texts, (shard_i, group_i)
