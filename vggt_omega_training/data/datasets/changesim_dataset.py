"""ChangeSimCD: paired ChangeSim samples (T0 reference, T1 query) for each query frame.

Only Seq_0/Seq_1 are used (no lighting/adverse variants). T0 frames are not pixel-aligned with
the labels, so they get an all-invalid mask. Change types come from the ``idx2color.txt``
palette index (0 static, 1 add, 2 remove, 3 rotated, 4 replace); ``ignore_types`` excludes
types from the loss. Layout: ``<root>/Query/Query_Seq_{Train,Test}/Warehouse_*/Seq_*/{rgb,
t0/rgb, change_segmentation}``, with numeric, unpadded filenames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from vggt_omega_training.data.datasets.base_dataset import BaseCDDataset
from vggt_omega_training.data.datasets.changesim_labels import ChangeSimLabelDecoder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TRAIN_WAREHOUSES = [f"Warehouse_{i}" for i in range(6)]  # 0..5
_TEST_WAREHOUSES = [f"Warehouse_{i}" for i in range(6, 10)]  # 6..9
_SEQS = ["Seq_0", "Seq_1"]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ChangeSimCD(BaseCDDataset):
    """Paired ChangeSim samples: [T0 reference, T1 query], with the label on the query.

    Args:
        data_root: Directory containing ``Query/``.
        split: "train" or "test".
        palette_path: Override for ``idx2color.txt``.
        ignore_types: Change types excluded from the loss (default none).
        Other keyword arguments go to ``BaseCDDataset``.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        image_resolution: int = 512,
        patch_size: int = 16,
        color_jitter: bool = True,
        horizontal_flip: bool = True,
        random_order_swap: bool = True,
        palette_path: Optional[str | Path] = None,
        ignore_types: tuple = (),
        force_aspect_ratio: float = None,
        stretch: bool = False,
        only_center_crop: bool = False,
        lighting_aug: str | None = None,
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        super().__init__(
            split=split,
            image_resolution=image_resolution,
            patch_size=patch_size,
            color_jitter=color_jitter,
            horizontal_flip=horizontal_flip,
            random_order_swap=random_order_swap,
            force_aspect_ratio=force_aspect_ratio,
            stretch=stretch,
            only_center_crop=only_center_crop,
            lighting_aug=lighting_aug,
        )
        self.data_root = Path(data_root)
        if palette_path is None:
            palette_path = self.data_root / "idx2color.txt"
        self.label_decoder = ChangeSimLabelDecoder(
            palette_path, ignore_types=ignore_types
        )

        # Build file list -------------------------------------------------------
        warehouses = _TRAIN_WAREHOUSES if split == "train" else _TEST_WAREHOUSES
        seq_dir = (
            self.data_root / "Query" / "Query_Seq_Train"
            if split == "train"
            else self.data_root / "Query" / "Query_Seq_Test"
        )

        self.samples: List[Path] = []
        for wh in warehouses:
            for seq in _SEQS:
                rgb_dir = seq_dir / wh / seq / "rgb"
                if rgb_dir.exists():
                    self.samples.extend(sorted(rgb_dir.glob("*.png")))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No query RGB images found under {seq_dir}.  "
                "Check that data_root points to the ChangeSim data directory."
            )

    # ------------------------------------------------------------------

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        assert num_images in (None, 2), (
            f"[ChangeSimCD] paired dataset only serves 2 frames, got num_images={num_images}"
        )
        query_rgb_path = self.samples[index]
        ref_rgb_path = Path(str(query_rgb_path).replace("/rgb/", "/t0/rgb/"))
        label_path = Path(str(query_rgb_path).replace("/rgb/", "/change_segmentation/"))

        query_img = Image.open(query_rgb_path).convert("RGB")
        ref_img = Image.open(ref_rgb_path).convert("RGB")

        # Decode label at native resolution — _finalize will resize NEAREST.
        label_np = np.array(Image.open(label_path).convert("RGB"), dtype=np.uint8)
        change_t, valid_t = self.label_decoder.decode(label_np)
        change_np = change_t.numpy()  # (H, W) float32 {0,1}
        valid_np = valid_t.numpy()  # (H, W) bool

        # T0 (reference) has no pixel-aligned annotation → all-invalid.
        H, W = change_np.shape
        zeros_np = np.zeros((H, W), dtype=np.float32)
        no_valid_np = np.zeros((H, W), dtype=bool)

        # Slot 0 = T0 (reference, unlabeled), slot 1 = T1 (query, labeled).
        # This matches the natural temporal order T0→T1 and makes the GT mask
        # appear on the correct (T1) frame in visualizations.
        return {
            "images": [ref_img, query_img],
            "masks": [zeros_np, change_np],
            "valid_masks": [no_valid_np, valid_np],
            "frame_paths": [str(ref_rgb_path), str(query_rgb_path)],
            "session_boundaries": [1, 1],
        }
