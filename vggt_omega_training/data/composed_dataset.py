"""ComposedDataset: build several CD datasets by name (``DATASET_REGISTRY``) and concatenate them.

A lighter version of VGGT's composed dataset; augmentation lives in each dataset class.
"""

from __future__ import annotations

import bisect
import random
from typing import Dict, List, Optional, Union

from torch.utils.data import ConcatDataset, Dataset

from vggt_omega_training.data.datasets import DATASET_REGISTRY


# ---------------------------------------------------------------------------
# TupleSubset
# ---------------------------------------------------------------------------

class TupleSubset(Dataset):
    """``Subset`` that accepts ``(idx, num_images, aspect_ratio)`` tuple indices."""

    def __init__(self, dataset: Dataset, indices: list) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            global_idx = self.indices[idx[0]]
            return self.dataset[(global_idx,) + idx[1:]]
        return self.dataset[self.indices[idx]]


# ---------------------------------------------------------------------------
# TupleConcatDataset
# ---------------------------------------------------------------------------

class TupleConcatDataset(ConcatDataset):
    """ConcatDataset with ``(global_idx, ...)`` tuple indexing (adapted from VGGT).

    Args:
        weights: Sampling weights for ``inside_random`` (default: dataset sizes).
        inside_random: Ignore the index and draw a dataset and sample by ``weights``.
    """

    def __init__(
        self,
        datasets: List[Dataset],
        weights: Optional[List[float]] = None,
        inside_random: bool = False,
    ) -> None:
        super().__init__(datasets)
        self.inside_random = inside_random
        if weights is not None:
            if len(weights) != len(datasets):
                raise ValueError(
                    f"len(weights)={len(weights)} must equal len(datasets)={len(datasets)}"
                )
            total = sum(weights)
            self._weights = [w / total for w in weights]
        else:
            # Default: weight proportional to dataset size.
            total = self.cumulative_sizes[-1]
            self._weights = [len(d) / total for d in datasets]

    def __getitem__(self, idx: Union[int, tuple]) -> Dict:
        """Return a sample; a tuple index forwards its extra entries to the chosen dataset."""
        if isinstance(idx, tuple):
            global_idx = idx[0]
        else:
            global_idx = idx

        if self.inside_random:
            # Ignore the provided index; sample a dataset by weight, then a
            # random sample within that dataset.
            ds_idx = random.choices(range(len(self.datasets)), weights=self._weights)[0]
            sample_idx = random.randrange(len(self.datasets[ds_idx]))
        else:
            if global_idx < 0:
                if -global_idx > len(self):
                    raise ValueError(
                        "Absolute value of index exceeds dataset length."
                    )
                global_idx = len(self) + global_idx
            ds_idx = bisect.bisect_right(self.cumulative_sizes, global_idx)
            sample_idx = (
                global_idx
                if ds_idx == 0
                else global_idx - self.cumulative_sizes[ds_idx - 1]
            )

        # Forward the full tuple (with local sample_idx substituted) so that
        # aspect_ratio and num_images reach BaseCDDataset._finalize — mirroring
        # VGGT's TupleConcatDataset.  Plain-int path stays unchanged.
        if isinstance(idx, tuple):
            child_idx = (sample_idx,) + idx[1:]
        else:
            child_idx = sample_idx
        return self.datasets[ds_idx][child_idx]


# ---------------------------------------------------------------------------
# ComposedDataset
# ---------------------------------------------------------------------------

class ComposedDataset(Dataset):
    """Combine several CD datasets for joint training.

    Args:
        dataset_specs: ``[{"name": registry key, "kwargs": {...}}]``; kwargs override ``common_config``.
        common_config: Keyword arguments shared by every dataset (split, resolution, augmentation).
        weights: Sampling weights for ``inside_random`` (default: dataset sizes).
        inside_random: Ignore the DataLoader index and sample randomly by ``weights``.
    """

    def __init__(
        self,
        dataset_specs: List[Dict],
        common_config: Optional[Dict] = None,
        weights: Optional[List[float]] = None,
        inside_random: bool = False,
    ) -> None:
        super().__init__()
        if not dataset_specs:
            raise ValueError("dataset_specs must be a non-empty list.")
        common_config = common_config or {}

        self.datasets: List[Dataset] = []
        for spec in dataset_specs:
            name = spec["name"]
            if name not in DATASET_REGISTRY:
                raise KeyError(
                    f"Unknown dataset {name!r}.  "
                    f"Available: {sorted(DATASET_REGISTRY)}"
                )
            cls = DATASET_REGISTRY[name]
            # Merge common + spec-specific kwargs; spec takes precedence.
            merged = {**common_config, **spec.get("kwargs", {})}
            self.datasets.append(cls(**merged))

        self._concat = TupleConcatDataset(self.datasets, weights, inside_random)
        self.inside_random = inside_random

    @property
    def cumulative_sizes(self):
        return self._concat.cumulative_sizes

    def __len__(self) -> int:
        return len(self._concat)

    def __getitem__(self, idx: Union[int, tuple]) -> Dict:
        """Return the sample at ``idx`` (int or ``(global_idx, num_images, aspect_ratio)``)."""
        return self._concat[idx]
