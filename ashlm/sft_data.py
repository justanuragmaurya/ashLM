"""Batches of whole conversations for SFT: packed best-fit, padded instead of cropped.

Pretraining packs documents and crops whatever doesn't fit: a cut web page costs nothing. In SFT
that would be harmful. A conversation cut in half teaches the model a reply with no ending (or an
ending with no question). So each row of seq_len+1 tokens is filled with the largest buffered
conversation that still fits, and when none fits, the rest of the row is padding that is never graded.

    row:  [conv 812 tok][conv 640 tok][conv 590 tok][pad pad pad ...]
    mask:  graded only on assistant tokens (see ashlm.chat), never on padding

Targets are inputs shifted by one; every target whose token isn't graded becomes -1, which the
model's loss ignores. Conversations longer than a row are truncated (rare in our data).

Each GPU reads every world_size-th conversation of an already shuffled Mixture, so ranks see
disjoint data. One pass (an epoch) by default: `exhausted` turns True on the batch that used up
this rank's last conversation, and `progress` (0 to 1) drives the learning-rate schedule.
"""

import torch

from ashlm.chat import render


class SFTLoader:
    def __init__(self, tokenizer, dataset, batch_size: int, seq_len: int, rank: int = 0, world_size: int = 1,
                 device="cpu", buffer_size: int = 100, loop: bool = False):
        self.tokenizer, self.dataset = tokenizer, dataset
        self.batch_size, self.seq_len, self.device = batch_size, seq_len, torch.device(device)
        self.indices = range(rank, len(dataset), world_size)
        self.buffer_size, self.loop = buffer_size, loop
        self.next_index = 0  # position in self.indices
        self.buffer: list[tuple[list[int], list[int]]] = []
        self.exhausted = False
        self.pad_id = tokenizer.bos_id  # any id works: padded positions are never graded

    @property
    def progress(self) -> float:
        return min(self.next_index / max(len(self.indices), 1), 1.0)

    def _refill(self) -> None:
        while len(self.buffer) < self.buffer_size:
            if self.next_index >= len(self.indices):
                if not self.loop:
                    return
                self.next_index = 0  # validation data: wrap around
            conversation = self.dataset.get(self.indices[self.next_index])
            self.next_index += 1
            self.buffer.append(render(self.tokenizer, conversation["messages"], max_tokens=self.seq_len + 1))

    def _row(self) -> tuple[list[int], list[int]]:
        capacity = self.seq_len + 1
        ids, mask = [], []
        while len(ids) < capacity:
            self._refill()
            if not self.buffer:  # out of data: the rest of this row is padding
                break
            room = capacity - len(ids)
            best = max((i for i, (c, _) in enumerate(self.buffer) if len(c) <= room),
                       key=lambda i: len(self.buffer[i][0]), default=None)
            if best is None:  # nothing fits in what's left: pad
                break
            conv_ids, conv_mask = self.buffer.pop(best)
            ids += conv_ids
            mask += conv_mask
        padding = capacity - len(ids)
        return ids + [self.pad_id] * padding, mask + [0] * padding

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self._row() for _ in range(self.batch_size)]
        if not self.loop and self.next_index >= len(self.indices) and not self.buffer:
            self.exhausted = True
        ids = torch.tensor([r[0] for r in rows], dtype=torch.long)
        mask = torch.tensor([r[1] for r in rows], dtype=torch.bool)
        inputs, targets = ids[:, :-1], ids[:, 1:].clone()
        targets[~mask[:, 1:]] = -1  # only graded tokens count toward the loss
        return inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
