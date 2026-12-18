"""VL-CMU-CD datasets: ``VLCMUCD`` (RGB class-coded GT) and ``VLCMUCDBinary`` (binary-255 release).

Paired samples [T1, T2]; the GT labels T1, so T2 gets an all-invalid mask.
Layout: ``<root>/{train,test}_split.txt``, ``images/<seq>/RGB/{1,2}_NN.png``, ``GTclass/<seq>/gtNN.png``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from vggt_omega_training.data.datasets.base_dataset import BaseCDDataset
from vggt_omega_training.data.datasets.vl_cmu_cd_labels import VLCMUCDLabelDecoder


def _read_split_file(path: Path) -> List[str]:
    """Return zero-padded 3-digit sequence ids, e.g. ['001', '002']."""
    indices = path.read_text().split()
    return [f"{int(i):03d}" for i in indices]


class VLCMUCD(BaseCDDataset):
    """VL-CMU-CD pairs with the RGB class-coded GT.

    Args:
        data_root: Directory with the split files, ``images/`` and ``GTclass/``.
        split: "train" or "test".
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
        self.label_decoder = VLCMUCDLabelDecoder()

        split_file = self.data_root / f"{split}_split.txt"
        if not split_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {split_file}.  "
                "Ensure data_root points to the VL-CMU-CD directory."
            )
        seq_ids = _read_split_file(split_file)

        self.samples: List[tuple] = []
        for seq in seq_ids:
            rgb_dir = self.data_root / "images" / seq / "RGB"
            gt_dir = self.data_root / "GTclass" / seq
            if not rgb_dir.exists():
                continue
            for t1_path in sorted(rgb_dir.glob("1_*.png")):
                stem = t1_path.stem
                frame_idx = stem[2:]
                t2_path = rgb_dir / f"2_{frame_idx}.png"
                gt_path = gt_dir / f"gt{frame_idx}.png"
                if t2_path.exists() and gt_path.exists():
                    self.samples.append((t1_path, t2_path, gt_path))

        if not self.samples:
            raise RuntimeError(
                f"No valid (T1, T2, GT) triplets found under {self.data_root} "
                f"for split '{split}'.  Check images/ and GTclass/ subdirs."
            )

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        assert num_images in (None, 2), (
            f"[VLCMUCD] paired dataset only serves 2 frames, got num_images={num_images}"
        )
        t1_path, t2_path, gt_path = self.samples[index]

        t1_img = Image.open(t1_path).convert("RGB")
        t2_img = Image.open(t2_path).convert("RGB")

        gt_np = np.array(Image.open(gt_path).convert("RGB"), dtype=np.uint8)
        change_t, valid_t = self.label_decoder.decode(gt_np)
        change_np = change_t.numpy()  # (H,W) float32 {0,1}
        valid_np = valid_t.numpy()  # (H,W) bool

        H, W = change_np.shape
        zeros_np = np.zeros((H, W), dtype=np.float32)
        no_valid_np = np.zeros((H, W), dtype=bool)

        # T1 is labeled; T2 has no ground truth → all-invalid.
        return {
            "images": [t1_img, t2_img],
            "masks": [change_np, zeros_np],
            "valid_masks": [valid_np, no_valid_np],
            "frame_paths": [str(t1_path), str(t2_path)],
            "session_boundaries": [1, 1],
        }


class VLCMUCDBinary(BaseCDDataset):
    """VL-CMU-CD binary-255 release (``{train,test}/{t0,t1,mask}/<group>_1_<seq>_<angle>.png``).

    Args:
        data_root: Directory containing ``train/`` and ``test/``.
        split: "train" or "test".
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
        self.data_root = Path(data_root) / split
        self.t0_path = self.data_root / "t0"
        self.t1_path = self.data_root / "t1"
        self.mask_path = self.data_root / "mask"

        self.samples = sorted(
            file_path.name for file_path in self.t0_path.glob("*.png")
        )

        if not self.samples:
            raise RuntimeError(
                f"No valid file names from t0 folder found under {self.data_root} "
                f"for split '{split}'.  Check images/ and GTclass/ subdirs."
            )

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        assert num_images in (None, 2), (
            f"[VLCMUCDBinary] paired dataset only serves 2 frames, got num_images={num_images}"
        )
        file_name = self.samples[index]

        t0_path = self.t0_path / file_name
        t1_path = self.t1_path / file_name
        mask_path = self.mask_path / file_name

        t0_img = Image.open(t0_path).convert("RGB")
        t1_img = Image.open(t1_path).convert("RGB")

        change_np = (np.array(Image.open(mask_path).convert("L")) > 0).astype(
            np.float32
        )
        valid_np = np.ones_like(change_np, dtype=bool)  # (H,W) bool

        H, W = change_np.shape
        zeros_np = np.zeros((H, W), dtype=np.float32)
        no_valid_np = np.zeros((H, W), dtype=bool)

        # T1 is labeled; T2 has no ground truth → all-invalid.
        return {
            "images": [t0_img, t1_img],
            "masks": [change_np, zeros_np],
            "valid_masks": [valid_np, no_valid_np],
            "frame_paths": [str(t0_path), str(t1_path)],
            "session_boundaries": [1, 1],
        }
