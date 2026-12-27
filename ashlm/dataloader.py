"""Pretraining batches: turn a stream of documents into (inputs, targets) token tensors.

The model trains on rows of exactly T tokens, but web documents come in every length. This module
packs documents into rows, and it does so with three goals:

1. No padding. Every position in every row is a real token, so no compute is wasted.
2. Every row starts at a document's beginning (its BOS token). A token can then always see the start
   of its own document instead of the tail end of some unrelated one, which is the context the model
   will have at inference time.
3. As little cropping as possible. Goals 1 and 2 together force cropping: when the last document in a
   row doesn't fit, its end is cut off and thrown away. We choose which document goes where so that
   this happens rarely ("best-fit" packing, below).

Best-fit packing, per row: keep a buffer of ~1000 tokenized documents. While the row has room, put in
the LARGEST buffered document that fits entirely. When nothing fits, take the SHORTEST buffered
document and crop it to fill the row exactly. Big documents go in first, and small ones then fill the
gaps, the same way you would pack a car boot.
"""

import bisect
from collections import deque
from typing import Iterator

import torch

from ashlm.dataset import iter_text_batches


class _DocBuffer:
    """Tokenized documents waiting to be packed, grouped by length.

    Best-fit asks two questions over and over: "what is the longest document of at most n tokens?"
    and "what is the shortest document?". Scanning a plain list answers them in O(buffer size) per
    question, and popping from the middle of a list costs O(buffer size) again. Instead we keep:

    - by_length: {length: queue of documents with exactly that length}
    - lengths: the distinct lengths present, kept sorted

    Then both questions are a binary search (bisect) over `lengths`. Within one length the oldest
    document goes first (a queue), so no document waits in the buffer forever.
    """

    def __init__(self):
        self.by_length: dict[int, deque[list[int]]] = {}
        self.lengths: list[int] = []
        self.count = 0  # documents in the buffer, over all lengths

    def add(self, doc: list[int]) -> None:
        n = len(doc)
        queue = self.by_length.get(n)
        if queue is None:
            queue = self.by_length[n] = deque()
            bisect.insort(self.lengths, n)
        queue.append(doc)
        self.count += 1

    def pop_largest_that_fits(self, space: int) -> list[int] | None:
        """The longest document with at most `space` tokens, or None if even the shortest is longer."""
        i = bisect.bisect_right(self.lengths, space) - 1  # index of the last length <= space
        return self._pop(i) if i >= 0 else None

    def pop_shortest(self) -> list[int]:
        return self._pop(0)

    def _pop(self, i: int) -> list[int]:
        n = self.lengths[i]
        queue = self.by_length[n]
        doc = queue.popleft()
        if not queue:  # last document of this length: forget the length too
            del self.by_length[n]
            del self.lengths[i]
        self.count -= 1
        return doc


class PretrainLoader:
    """Endless stream of (inputs, targets, state) batches for pretraining. Use as an iterator.

        loader = PretrainLoader(tok, batch_size=32, seq_len=2048, split="train", device="cuda")
        for inputs, targets, state in loader:
            loss = model(inputs, targets)  # inputs/targets: (B, T) int64 on `device`
            ...

    - targets[b, t] is the token that follows inputs[b, t]: both are slices of one row of T+1 tokens,
      inputs = row[:-1] and targets = row[1:].
    - Multi-GPU: each rank reads only its own row groups (see dataset.iter_text_batches), so no two
      ranks ever train on the same document.
    - Resuming: `state` is a small JSON-friendly dict. Save it with each checkpoint (one per rank),
      and pass it back as `resume_state` to continue after the last row group this rank had read.
      Documents that were still waiting in the buffer at save time are skipped, not repeated: resume
      is approximate, but never shows the model the same document twice.
    - Epochs: when the shards run out, reading starts over from the first one and state["epoch"]
      goes up by one (with a loud warning for the train split: repeating data should be a choice).

    IMPORTANT, buffer reuse: to avoid allocating new tensors every step, every batch is written into
    the SAME memory. The tensors you get are overwritten by the next call to next(). Finish using a
    batch (or .clone() it) before asking for the next one. A normal training loop does this naturally:
    the forward/backward kernels that read the batch are queued on the GPU before the next batch's
    copy, and the GPU runs them in queue order.
    """

    def __init__(
        self,
        tokenizer,
        batch_size: int,
        seq_len: int,
        split: str = "train",
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
        resume_state: dict | None = None,
        buffer_docs: int = 1000,
        tokenizer_threads: int = 4,
    ):
        assert split in ("train", "val"), split
        assert 0 <= rank < world_size, (rank, world_size)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.split = split
        self.rank = rank
        self.world_size = world_size
        self.buffer_docs = buffer_docs
        self.tokenizer_threads = tokenizer_threads
        self.device = torch.device(device)

        # Where we are in the data: the last row group pulled into the buffer, and which pass over the
        # data this is (epoch 1 = first time through). Starts at the resume point, if any.
        if resume_state is None:
            self.last_read: tuple[int, int] | None = None
            self.epoch = 1
        else:
            self.last_read = (resume_state["shard"], resume_state["row_group"])
            self.epoch = resume_state["epoch"]
        self.row_groups = self._row_groups()
        self.buffer = _DocBuffer()

        # ----- memory, allocated once -----
        B, T = batch_size, seq_len
        # Rows are built here, T+1 tokens each. We write through a numpy view of the same memory
        # because assigning a Python list into a numpy slice is much faster than torch.tensor(list).
        self.rows = torch.empty((B, T + 1), dtype=torch.long)
        self.rows_np = self.rows.numpy()
        # Staging area laid out as [inputs | targets], so one copy moves both to the device.
        # On CUDA it lives in pinned (page-locked) memory: the GPU can only copy asynchronously
        # (non_blocking=True, overlapping the copy with compute) from memory the OS can't swap out.
        self.use_cuda = self.device.type == "cuda"
        self.staging = torch.empty(2 * B * T, dtype=torch.long, pin_memory=self.use_cuda)
        # The device buffer the model reads from. On CPU there is nothing to copy to: reuse staging.
        on_cpu = self.device.type == "cpu"
        self.on_device = self.staging if on_cpu else torch.empty(2 * B * T, dtype=torch.long, device=self.device)
        self.inputs = self.on_device[: B * T].view(B, T)
        self.targets = self.on_device[B * T :].view(B, T)
        # An async copy reads the staging memory some time *after* we ask for it. This event marks
        # when the last copy actually finished, so we never overwrite staging while it is being read.
        self.copy_done = torch.cuda.Event() if self.use_cuda else None

    # ----- reading documents -----

    def _row_groups(self) -> Iterator[tuple[list[str], tuple[int, int]]]:
        """This rank's row groups (list of texts, position), forever: one pass per epoch."""
        after = self.last_read  # resume strictly after the last row group we read before
        while True:
            found_any = False
            for texts, position in iter_text_batches(self.split, self.rank, self.world_size, after=after):
                found_any = True
                yield texts, position
            if not found_any and after is None:
                # A full pass from the beginning gave this rank nothing: looping again would spin forever.
                raise RuntimeError(f"rank {self.rank} has no {self.split} row groups (world_size={self.world_size})")
            # Out of data: start over from the first shard.
            after = None
            self.epoch += 1
            if self.rank == 0 and self.split == "train":
                print(
                    f"WARNING: ran out of {self.split} data, starting epoch {self.epoch}: the model now sees "
                    "the same documents again. Download more shards if this was not intended.",
                    flush=True,
                )

    def _refill(self) -> None:
        """Read one more row group (~1000 documents), tokenize it, add it to the buffer."""
        texts, self.last_read = next(self.row_groups)
        # bos=True puts the BOS token first in every document; packing relies on that.
        for doc in self.tokenizer.encode_batch(texts, bos=True, num_threads=self.tokenizer_threads):
            self.buffer.add(doc)

    # ----- packing -----

    def _fill_rows(self) -> None:
        """Best-fit pack documents into self.rows (see the module docstring)."""
        capacity = self.seq_len + 1  # T+1 tokens, so inputs and targets can both be T long
        for b in range(self.batch_size):
            pos = 0
            while pos < capacity:
                # Keep the buffer full: more choice means better fits and less cropping.
                while self.buffer.count < self.buffer_docs:
                    self._refill()
                space = capacity - pos
                doc = self.buffer.pop_largest_that_fits(space)
                if doc is None:
                    # Nothing fits whole. Crop the shortest document, which wastes the fewest tokens;
                    # its cut-off end is thrown away (it would start a row without a BOS otherwise).
                    doc = self.buffer.pop_shortest()[:space]
                self.rows_np[b, pos : pos + len(doc)] = doc
                pos += len(doc)

    # ----- iterator protocol -----

    def __iter__(self) -> "PretrainLoader":
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, dict]:
        # Packing runs on the CPU, overlapping with the GPU still busy on the previous step.
        self._fill_rows()
        B, T = self.batch_size, self.seq_len
        if self.copy_done is not None:
            self.copy_done.synchronize()  # wait until the previous copy has finished reading staging
        self.staging[: B * T].view(B, T).copy_(self.rows[:, :-1])
        self.staging[B * T :].view(B, T).copy_(self.rows[:, 1:])
        if self.on_device is not self.staging:
            # One host->device copy for inputs and targets together. Queued on the same CUDA stream as
            # the training kernels, so it runs only after the previous step's kernels are done with it.
            self.on_device.copy_(self.staging, non_blocking=self.use_cuda)
            if self.copy_done is not None:
                self.copy_done.record()
        return self.inputs, self.targets, self.state()

    def state(self) -> dict:
        """Where to resume from: just after the last row group this rank has read. A fresh dict each time."""
        if self.last_read is None:  # nothing read yet: resume == start over
            return {"shard": -1, "row_group": -1, "epoch": self.epoch}
        shard, row_group = self.last_read
        return {"shard": shard, "row_group": row_group, "epoch": self.epoch}
