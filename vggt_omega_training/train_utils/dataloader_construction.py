"""Train/val DataLoader construction for CD datasets.

Owns ``build_train_loaders`` (paired + video ``DynamicDataLoader`` wrappers
for training) and ``build_eval_loaders``/``build_eval_dataset_list``
(per-dataset, crop-free loaders for evaluation).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from torch.utils.data import DataLoader

from vggt_omega_training.data.composed_dataset import ComposedDataset
from vggt_omega_training.data.datasets import DATASET_REGISTRY
from vggt_omega_training.data.dynamic_dataloader import (
    DynamicDataLoader,
    InferenceDistributedSampler,
    cd_collate_fn,
)

logger = logging.getLogger(__name__)

# ===========================================================================
# DataLoader construction
# ===========================================================================


def build_eval_dataset_list(block: dict, default_res: int) -> list:
    """Build one dataset per ``dataset_specs`` entry, without concatenating them.

    Returns:
        ``(display_name, dataset, batch_size)`` per spec, in order. ``display_name`` is the
        spec's ``display_name`` or its ``name`` (duplicates get ``_1``, ``_2``...);
        ``batch_size`` is the spec's own value or ``None``.
    """
    cc = dict(block.get("common_config") or {})
    cc.setdefault("image_resolution", default_res)

    specs = block["dataset_specs"]
    names = [spec["name"] for spec in specs]
    seen: Dict[str, int] = {}
    result = []
    for spec, name in zip(specs, names):
        if spec.get("display_name"):
            display_name = spec["display_name"]
        else:
            count = names.count(name)
            if count > 1:
                seen[name] = seen.get(name, 0) + 1
                display_name = f"{name}_{seen[name]}"
            else:
                display_name = name
        # display_name is a loader-level key, not a ComposedDataset/dataset
        # constructor kwarg — strip it before forwarding the spec.
        ds_spec = {k: v for k, v in spec.items() if k != "display_name"}
        ds = ComposedDataset(dataset_specs=[ds_spec], common_config=cc)
        result.append((display_name, ds, spec.get("batch_size")))
    return result


def build_eval_loaders(
    cfg, block_name: str = "val_data", rank: int = 0, world_size: int = 1
) -> list:
    """Build one crop-free eval ``DataLoader`` per dataset in ``cfg.<block_name>``.

    Args:
        rank, world_size: With ``world_size > 1``, each dataset is sharded across ranks
            without padding or duplicates (``InferenceDistributedSampler``).

    Returns:
        ``(display_name, DataLoader)`` per spec; batch size is the spec's ``batch_size`` or
        ``cfg.batch_size``.
    """
    image_resolution = getattr(cfg, "image_resolution", 512)
    default_batch_size = getattr(cfg, "batch_size", 4)
    num_workers = getattr(cfg, "num_workers", 4)
    # Pinned memory adds host-memory pressure for large multi-frame batches (cfg.pin_memory).
    pin_memory = getattr(cfg, "pin_memory", True)
    # See DynamicDataLoader's docstring for why this must be dropped entirely
    # (not just set to None) when num_workers == 0.
    prefetch_factor = getattr(cfg, "prefetch_factor", 2)
    block = getattr(cfg, block_name, {}) or {}

    loaders = []
    for name, ds, spec_batch_size in build_eval_dataset_list(block, image_resolution):
        batch_size = spec_batch_size or default_batch_size
        sampler = (
            InferenceDistributedSampler(len(ds), rank, world_size)
            if world_size > 1
            else None
        )
        extra_kwargs = {}
        if num_workers > 0 and prefetch_factor is not None:
            extra_kwargs["prefetch_factor"] = prefetch_factor
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=cd_collate_fn,
            **extra_kwargs,
        )
        loaders.append((name, loader))
    return loaders


def _split_specs_by_pairing(
    dataset_specs: List[dict],
) -> Tuple[List[dict], List[dict]]:
    """Split ``dataset_specs`` into (paired_specs, video_specs) by ``DATASET_REGISTRY[name].is_paired``."""
    paired_specs: List[dict] = []
    video_specs: List[dict] = []
    for spec in dataset_specs:
        name = spec["name"]
        if name not in DATASET_REGISTRY:
            raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(DATASET_REGISTRY)}")
        cls = DATASET_REGISTRY[name]
        is_paired = getattr(cls, "is_paired", True)
        (paired_specs if is_paired else video_specs).append(spec)
    return paired_specs, video_specs


def _build_composed(block: dict, default_res: int) -> ComposedDataset:
    """Build a ComposedDataset from a config block.

    Args:
        block: ``dataset_specs`` plus optional ``common_config``, ``weights``,
            and ``inside_random``.
        default_res: ``image_resolution`` used when ``common_config`` does not set one.
    """
    cc = dict(block.get("common_config") or {})
    cc.setdefault("image_resolution", default_res)
    return ComposedDataset(
        dataset_specs=block["dataset_specs"],
        common_config=cc,
        weights=block.get("weights"),
        inside_random=bool(block.get("inside_random", False)),
    )


def build_train_loaders(
    cfg,
) -> Tuple[Optional[DynamicDataLoader], Optional[DynamicDataLoader]]:
    """Build the paired and video training ``DynamicDataLoader``s.

    Specs are split by ``is_paired``: the paired loader always uses N=2; the video loader
    draws N from ``cfg.image_nums`` (all even, required if any video dataset is present);
    ``cfg.video_inside_random`` samples the video bucket randomly with replacement.

    Returns:
        ``(paired_dl, video_dl)``; either is ``None`` if that bucket is empty. Call
        ``.get_loader(epoch)`` each epoch and combine with ``interleave_by_sample_count``.
    """
    image_resolution = getattr(cfg, "image_resolution", 512)
    num_workers = getattr(cfg, "num_workers", 4)
    # See build_eval_loaders above for why these are host-memory-pressure levers.
    pin_memory = getattr(cfg, "pin_memory", True)
    prefetch_factor = getattr(cfg, "prefetch_factor", 2)
    max_img_per_gpu = getattr(cfg, "max_img_per_gpu", None)
    if max_img_per_gpu is None:
        raise ValueError(
            "cfg.max_img_per_gpu must be set explicitly (the dynamic sampler's "
            "memory ceiling; no single frames_per_sample to back it out of)."
        )
    # Use the un-offset cfg.seed: every rank must draw the same shuffle and batch shapes,
    # or batch counts differ and DDP desyncs.
    seed = getattr(cfg, "seed", 42)

    train_block = getattr(cfg, "train_data", {}) or {}
    dataset_specs = train_block.get("dataset_specs") or []
    aspect_ratio_range = train_block.get("aspect_ratio_range") or None

    paired_specs, video_specs = _split_specs_by_pairing(dataset_specs)

    image_nums = getattr(cfg, "image_nums", None)
    if video_specs:
        if not image_nums:
            raise ValueError(
                "cfg.image_nums must be set (e.g. [8, 16, 32]) when video "
                "(non-paired) datasets are configured in train_data."
            )
        else:
            if any(n % 2 != 0 for n in image_nums):
                raise ValueError(f"All values in image_nums must be even; got {image_nums}")

    def _build_bucket_loader(
        specs: List[dict],
        bucket_image_nums: List[int],
        bucket_inside_random: bool,
    ) -> Optional[DynamicDataLoader]:
        if not specs:
            return None
        # The bucket's inside_random replaces train_data.inside_random.
        block = {**train_block, "dataset_specs": specs, "inside_random": bucket_inside_random}
        ds = _build_composed(block, image_resolution)
        dl = DynamicDataLoader(
            ds,
            aspect_ratio_range=aspect_ratio_range,
            image_nums=bucket_image_nums,
            num_workers=num_workers,
            shuffle=True,
            pin_memory=pin_memory,
            drop_last=True,
            seed=seed,
            max_img_per_gpu=max_img_per_gpu,
            collate_fn=cd_collate_fn,
            prefetch_factor=prefetch_factor,
        )
        return dl

    video_inside_random = bool(getattr(cfg, "video_inside_random", False))
    paired_dl = _build_bucket_loader(paired_specs, [2], False)
    video_dl = _build_bucket_loader(video_specs, image_nums, video_inside_random)

    if paired_dl is not None:
        logger.info(
            f"Paired train dataset: {len(paired_dl.dataset)} samples  "
            f"(~{len(paired_dl.batch_sampler)} steps/epoch)."
        )
    if video_dl is not None:
        logger.info(
            f"Video train dataset: {len(video_dl.dataset)} samples "
            f"(inside_random={video_inside_random})  image_nums={image_nums}  "
            f"(~{len(video_dl.batch_sampler)} steps/epoch)."
        )
    logger.info(
        f"max_img_per_gpu={max_img_per_gpu}  aspect_ratio_range={aspect_ratio_range}"
    )

    return paired_dl, video_dl