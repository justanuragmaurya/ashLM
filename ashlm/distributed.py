"""Multi-GPU setup.

`torchrun --nproc_per_node=8` starts 8 copies of the training script, one per GPU, and tells each
copy who it is through environment variables (RANK, LOCAL_RANK, WORLD_SIZE). This module turns
those into a device and a communication group. Run without torchrun, it is a single process.

We don't wrap the model in DistributedDataParallel: our optimizer averages gradients across GPUs
itself (see optim.py), which lets it also split the expensive Muon math between GPUs.
"""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistInfo:
    rank: int  # 0..world_size-1, unique across all GPUs
    local_rank: int  # which GPU on this machine
    world_size: int  # how many processes in total
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup() -> DistInfo:
    torch.set_float32_matmul_precision("high")  # allow TF32 for the few fp32 matmuls
    if "RANK" not in os.environ:  # plain `python -m ...`: one process
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")  # set_device needs the index
        if device.type == "cuda":
            torch.cuda.set_device(device)
        return DistInfo(0, 0, 1, device)

    rank, local_rank, world_size = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group(backend="nccl", device_id=device)  # NCCL: GPU-to-GPU over NVLink
    else:
        device = torch.device("cpu")
        dist.init_process_group(backend="gloo")  # gloo: CPU fallback, for local multi-process tests
    return DistInfo(rank, local_rank, world_size, device)


def cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


@torch.no_grad()
def broadcast_parameters(model: torch.nn.Module) -> None:
    """Make every GPU hold exactly rank 0's weights.

    Each process builds and initializes its own copy of the model. Same seed means same weights,
    but "should be identical" isn't good enough for a 4-hour run: one broadcast at the start
    guarantees it, at the cost of a second or two.
    """
    if dist.is_initialized() and dist.get_world_size() > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)


def mean_across_ranks(t: torch.Tensor) -> torch.Tensor:
    """Average a tensor over all GPUs (every rank gets the same value back)."""
    if dist.is_initialized() and dist.get_world_size() > 1:
        t = t.clone()
        dist.all_reduce(t)
        t /= dist.get_world_size()
    return t


def agree(flag: bool, device) -> bool:
    """Rank 0's decision, on every rank. Any choice that changes control flow (stop, save) must be
    identical everywhere, or the ranks that keep going wait forever for the ones that stopped."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return flag
    t = torch.tensor([int(flag)], device=device)
    dist.broadcast(t, src=0)
    return bool(t.item())


def gather_objects(obj) -> list:
    """Collect one small Python object (e.g. a data-loader position) from every rank, on every rank."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return [obj]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out
