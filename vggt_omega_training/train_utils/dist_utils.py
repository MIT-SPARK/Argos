"""DDP helpers (simplified from VGGT): torchrun initializes NCCL; plain ``python`` runs single-process.

All helpers are safe to call without a process group.
"""

from __future__ import annotations

import logging
import os
from datetime import timedelta
from typing import Tuple

import torch
import torch.distributed as dist

# Helps with memory fragmentation in PyTorch's CUDA allocator (same as VGGT).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Enables asynchronous NCCL error handling, which can prevent silent hangs.
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")

logger = logging.getLogger(__name__)


def setup_distributed(
    backend: str = "nccl", timeout_mins: int = 30
) -> Tuple[torch.device, int, int, int]:
    """Initialize the process group under torchrun; otherwise a single-process no-op.

    Returns:
        ``(device, rank, local_rank, world_size)``; ``(cuda:0 or cpu, 0, 0, 1)`` without torchrun.
    """
    if "RANK" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return device, 0, 0, 1

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            timeout=timedelta(minutes=timeout_mins),
        )

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    logger.info(
        f"[rank {rank}] Distributed init done: local_rank={local_rank} "
        f"world_size={world_size} device={device} backend={backend}"
    )
    return device, rank, local_rank, world_size


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def get_world_size() -> int:
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def is_main_process() -> bool:
    return get_rank() == 0


def barrier() -> None:
    """No-op in single-process mode; otherwise synchronizes all ranks."""
    if is_dist_avail_and_initialized():
        dist.barrier()


def broadcast_object(obj, src: int = 0):
    """Broadcast a picklable Python object from ``src`` to all ranks.

    No-op (returns ``obj`` unchanged) in single-process mode.
    """
    if not is_dist_avail_and_initialized():
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def cleanup_distributed() -> None:
    if is_dist_avail_and_initialized():
        dist.destroy_process_group()
