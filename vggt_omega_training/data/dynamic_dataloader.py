# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dynamic batching adapted from VGGT (without Hydra): each batch shares one frame count N and
aspect ratio. Also the CD collate function and a non-padding sampler for distributed eval."""

import random
from typing import Callable, Optional

import numpy as np
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler
from torch.utils.data.dataloader import default_collate


def cd_collate_fn(samples: list) -> dict:
    """Collate CD samples; all samples in a batch must share ``session_boundaries``.

    Adds batch-level ``session_boundaries`` and ``num_session_a`` (= ``session_boundaries[0]``).
    """
    boundaries = [tuple(s.pop("session_boundaries")) for s in samples]
    first = boundaries[0]
    assert all(b == first for b in boundaries), (
        "All samples in a batch must share the same session_boundaries; "
        f"got {set(boundaries)}. Mixed-session batching is not yet supported."
    )

    batch = default_collate(samples)
    batch["session_boundaries"] = list(first)
    batch["num_session_a"] = first[0]
    return batch


class DynamicDataLoader:
    """Builds the dynamic batch and distributed samplers for a dataset; ``get_loader(epoch)`` returns the DataLoader.

    Args:
        dataset: Accepts ``(idx, num_images, aspect_ratio)`` indices.
        aspect_ratio_range: ``[min, max]`` H/W shared per batch; ``None`` keeps each dataset's own.
        image_nums: Candidate frame counts per batch, e.g. ``[2]`` or ``[8, 16, 32]``.
        max_img_per_gpu: Frames per batch; batch size = floor(max_img_per_gpu / N).
        prefetch_factor: Lower it (e.g. 1) to save host RAM with large-N batches.
    """

    def __init__(
        self,
        dataset: Dataset,
        aspect_ratio_range: list,
        image_nums: list,
        num_workers: int = 4,
        shuffle: bool = True,
        pin_memory: bool = True,
        drop_last: bool = True,
        collate_fn: Optional[Callable] = None,
        persistent_workers: bool = False,
        seed: int = 42,
        max_img_per_gpu: int = 48,
        prefetch_factor: Optional[int] = 2,
    ) -> None:
        self.dataset = dataset
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.persistent_workers = persistent_workers
        self.seed = seed
        self.max_img_per_gpu = max_img_per_gpu
        self.prefetch_factor = prefetch_factor

        if aspect_ratio_range is not None and (
            len(aspect_ratio_range) != 2
            or aspect_ratio_range[0] > aspect_ratio_range[1]
        ):
            raise ValueError(
                f"aspect_ratio_range must be None or [min, max] with min <= max, "
                f"got {aspect_ratio_range}"
            )
        if len(image_nums) < 1 or any(n < 1 for n in image_nums):
            raise ValueError(
                f"image_nums must be a non-empty list of positive ints, got {image_nums}"
            )

        self.sampler = DynamicDistributedSampler(dataset, seed=seed, shuffle=shuffle)
        self.batch_sampler = DynamicBatchSampler(
            self.sampler,
            aspect_ratio_range,
            image_nums,
            seed=seed,
            max_img_per_gpu=max_img_per_gpu,
        )

    def get_loader(self, epoch: int = 0) -> DataLoader:
        """Build and return a ``DataLoader`` for the given epoch."""
        self.sampler.set_epoch(epoch)
        if hasattr(self.dataset, "epoch"):
            self.dataset.epoch = epoch
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

        # DataLoader raises if prefetch_factor is passed at all when
        # num_workers == 0 (no worker processes to prefetch in), so it's
        # only included in the kwargs when workers are actually in use.
        extra_kwargs = {}
        if self.num_workers > 0 and self.prefetch_factor is not None:
            extra_kwargs["prefetch_factor"] = self.prefetch_factor

        return DataLoader(
            self.dataset,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            batch_sampler=self.batch_sampler,
            collate_fn=self.collate_fn,
            persistent_workers=self.persistent_workers,
            **extra_kwargs,
        )


# ---------------------------------------------------------------------------
# Copied verbatim from VGGT training/data/dynamic_dataloader.py
# ---------------------------------------------------------------------------


class DynamicBatchSampler(Sampler):
    """
    A custom batch sampler that dynamically adjusts batch size, aspect ratio, and image number
    for each sample. Batches within a sample share the same aspect ratio and image number.
    """

    def __init__(
        self,
        sampler,
        aspect_ratio_range,
        image_nums,
        epoch=0,
        seed=42,
        max_img_per_gpu=48,
    ):
        """
        Args:
            sampler: DynamicDistributedSampler.
            aspect_ratio_range: [min, max] aspect ratio.
            image_nums: Candidate frame counts per batch, e.g. [2, 8, 32].
            max_img_per_gpu: Frames per batch.
        """
        self.sampler = sampler
        self.aspect_ratio_range = aspect_ratio_range
        self.image_nums = list(image_nums)
        self.rng = random.Random()

        # Possible image numbers, e.g., [2, 8, 32]
        self.possible_nums = np.array(self.image_nums)

        # Uniform sampling weights over image_nums.
        self.normalized_weights = np.full(len(self.image_nums), 1.0 / len(self.image_nums))

        # Maximum image number per GPU
        self.max_img_per_gpu = max_img_per_gpu

        # Set the epoch for the sampler
        self.set_epoch(epoch + seed)

    def set_epoch(self, epoch):
        """
        Sets the epoch for this sampler, affecting the random sequence.

        Args:
            epoch: The epoch number.
        """
        self.sampler.set_epoch(epoch)
        self.epoch = epoch
        self.rng.seed(epoch * 100)

    def __iter__(self):
        """
        Yields batches of samples with synchronized dynamic parameters.

        Returns:
            Iterator yielding batches of indices with associated parameters.
        """
        sampler_iterator = iter(self.sampler)

        while True:
            try:
                # Draw N with self.rng (seeded identically on every rank), not np.random,
                # so all ranks get the same batch sizes and step counts.
                random_image_num = self.rng.choices(
                    self.image_nums, weights=list(self.normalized_weights)
                )[0]
                if self.aspect_ratio_range is not None:
                    random_aspect_ratio = round(
                        self.rng.uniform(
                            self.aspect_ratio_range[0], self.aspect_ratio_range[1]
                        ),
                        2,
                    )
                else:
                    random_aspect_ratio = None
                    # print("Warning: aspect_ratio_range is None, using dataset native aspect ratio. This requires that the dataset has all same aspect ratios.")

                # Update sampler parameters
                self.sampler.update_parameters(
                    aspect_ratio=random_aspect_ratio, image_num=random_image_num
                )

                # Calculate batch size based on max images per GPU and current image number
                batch_size = self.max_img_per_gpu / random_image_num
                batch_size = np.floor(batch_size).astype(int)
                batch_size = max(1, batch_size)  # Ensure batch size is at least 1

                # Collect samples for the current batch
                current_batch = []
                for _ in range(batch_size):
                    try:
                        item = next(
                            sampler_iterator
                        )  # item is (idx, aspect_ratio, image_num)
                        current_batch.append(item)
                    except StopIteration:
                        break  # No more samples

                if not current_batch:
                    break  # No more data to yield

                yield current_batch

            except StopIteration:
                break  # End of sampler's iterator

    def __len__(self):
        # Epoch length from the expected batch size, averaged over per-N batch sizes
        # (mean of floor(max_img / N), not max_img / mean(N), which underestimates it).
        import math

        per_n_batch_sizes = np.maximum(1, self.max_img_per_gpu // self.possible_nums)
        expected_batch_size = float(np.sum(per_n_batch_sizes * self.normalized_weights))
        expected_batch_size = max(1.0, expected_batch_size)
        return math.floor(len(self.sampler) / expected_batch_size)


class DynamicDistributedSampler(DistributedSampler):
    """
    Extends PyTorch's DistributedSampler to include dynamic aspect_ratio and image_num
    parameters, which can be passed into the dataset's __getitem__ method.
    """

    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
    ):
        # Default to single-process (no dist.init_process_group required).
        if num_replicas is None:
            try:
                import torch.distributed as dist

                num_replicas = dist.get_world_size() if dist.is_initialized() else 1
            except Exception:
                num_replicas = 1
        if rank is None:
            try:
                import torch.distributed as dist

                rank = dist.get_rank() if dist.is_initialized() else 0
            except Exception:
                rank = 0
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        self.aspect_ratio = None
        self.image_num = None

    def __iter__(self):
        """
        Yields a sequence of (index, image_num, aspect_ratio).
        Relies on the parent class's logic for shuffling/distributing
        the indices across replicas, then attaches extra parameters.
        """
        indices_iter = super().__iter__()

        for idx in indices_iter:
            yield (
                idx,
                self.image_num,
                self.aspect_ratio,
            )

    def update_parameters(self, aspect_ratio, image_num):
        """
        Updates dynamic parameters for each new epoch or iteration.

        Args:
            aspect_ratio: The aspect ratio to set.
            image_num: The number of images to set.
        """
        self.aspect_ratio = aspect_ratio
        self.image_num = image_num


class InferenceDistributedSampler(Sampler):
    """Non-padding distributed sampler for evaluation: each index goes to exactly one rank.

    Indices are assigned round-robin (rank r gets r, r + world_size, ...), so shard sizes differ
    by at most one and per-sample cost (e.g. cached predictions in a low-index prefix) spreads
    evenly. Ranks may get empty shards if world_size > dataset size. No shuffling.
    """

    def __init__(self, dataset_size: int, rank: int, world_size: int):
        self.indices = list(range(rank, dataset_size, world_size))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)
