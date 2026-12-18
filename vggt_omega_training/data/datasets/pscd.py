"""PSCD change-detection datasets (masks for both T0 and T1).

* ``PSCDPers``: author-provided perspective sub-images.
* ``PSCD``: panorama crops reproducing RSCD's ``CroppedPSCD`` (1024x224 variant).

Both use the RSCD split (train = official train + val); index files live in ``indices/RSCD``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
from PIL import Image

from vggt_omega_training.data.datasets.base_dataset import BaseCDDataset

INDICES_DIR = Path(__file__).parent / "indices"

# Per-split-source index file registry (see module docstring). Each entry
# maps split name -> index file path; a missing "val" key means that source
# has no validation set (its panoramas are not merged into train).
_SPLIT_INDEX_FILES = {
    "rscd": {
        "train": INDICES_DIR / "RSCD" / "pscd.train.index",
        "val": INDICES_DIR / "RSCD" / "pscd.val.index",
        "test": INDICES_DIR / "RSCD" / "pscd.test.index",
    },
}


def _load_index_file(path: Path) -> set:
    with open(path, "r") as f:
        return {line.strip() for line in f if line.strip()}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_mask_np(path: Path, size_wh: Tuple[int, int]) -> np.ndarray:
    """Load a binary grayscale mask, resize NEAREST → (H,W) float32 {0,1}."""
    mask = Image.open(path).convert("L")
    mask = mask.resize(size_wh, Image.Resampling.NEAREST)
    return (np.array(mask) > 127).astype(np.float32)


# ---------------------------------------------------------------------------
# Base class (split logic + combined-vs-per-frame mask)
# ---------------------------------------------------------------------------


class _PSCDBase(BaseCDDataset):
    """Shared split logic for PSCD and PSCDPers.

    Subclasses populate ``self._all_samples`` (the full unsplit list, each
    entry carrying a ``"pano_name"`` key) and call ``self._apply_split()``;
    they also implement ``load_raw``.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        image_resolution: int = 512,
        patch_size: int = 16,
        use_combined_mask: bool = False,
        color_jitter: bool = True,
        horizontal_flip: bool = True,
        random_order_swap: bool = True,
        force_aspect_ratio: float = None,
        stretch: bool = False,
        only_center_crop: bool = False,
        lighting_aug: str | None = None,
        split_source: str = "rscd",
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        if split_source not in _SPLIT_INDEX_FILES:
            raise ValueError(
                f"split_source must be one of {sorted(_SPLIT_INDEX_FILES)}, "
                f"got {split_source!r}"
            )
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
        self.use_combined_mask = use_combined_mask
        self.split_source = split_source
        self._all_samples: List[Dict] = []

    def _apply_split(self) -> None:
        """Filter the full sample list by ``self.split_source``'s index files.

        ``split="train"`` keeps panoramas listed in that source's train index
        (merged with its val index, if one exists); ``split="test"`` keeps
        panoramas listed in its test index. Must be called by each subclass
        after populating ``self._all_samples``.
        """
        files = _SPLIT_INDEX_FILES[self.split_source]
        if self.split == "train":
            allowed = _load_index_file(files["train"])
            if "val" in files:
                allowed |= _load_index_file(files["val"])
        else:
            allowed = _load_index_file(files["test"])

        self.samples = [s for s in self._all_samples if s["pano_name"] in allowed]

        if not self.samples:
            raise RuntimeError(
                f"No samples for split={self.split!r} (split_source="
                f"{self.split_source!r}) in {self.data_root}. Check data_root "
                "and the pscd.*.index files."
            )

    def _select_masks(
        self,
        m0: np.ndarray,
        m1: np.ndarray,
        mc: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mask_for_slot0, mask_for_slot1) per use_combined_mask flag."""
        if self.use_combined_mask:
            return mc, mc
        return m0, m1


# ---------------------------------------------------------------------------
# PSCDPers — author-provided perspective sub-images
# ---------------------------------------------------------------------------


class PSCDPers(_PSCDBase):
    """PSCD perspective sub-images (``PSCD_pers/``, 4 views per panorama); all pixels valid.

    Args:
        data_root: The ``PSCD_pers/`` directory.
        Other arguments: see ``_PSCDBase``.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        image_resolution: int = 512,
        patch_size: int = 16,
        use_combined_mask: bool = False,
        color_jitter: bool = True,
        horizontal_flip: bool = True,
        random_order_swap: bool = True,
        force_aspect_ratio: float = None,
        stretch: bool = False,
        only_center_crop: bool = False,
        lighting_aug: str | None = None,
        split_source: str = "rscd",
    ) -> None:
        super().__init__(
            data_root=data_root,
            split=split,
            image_resolution=image_resolution,
            patch_size=patch_size,
            use_combined_mask=use_combined_mask,
            color_jitter=color_jitter,
            horizontal_flip=horizontal_flip,
            random_order_swap=random_order_swap,
            force_aspect_ratio=force_aspect_ratio,
            stretch=stretch,
            only_center_crop=only_center_crop,
            lighting_aug=lighting_aug,
            split_source=split_source,
        )

        t0_dir = self.data_root / "t0"
        all_t0 = sorted(p for p in t0_dir.glob("*.png") if not p.name.startswith("._"))
        if not all_t0:
            raise RuntimeError(
                f"No perspective images found under {t0_dir}. "
                "Check that data_root points to PSCD_pers/."
            )

        self._all_samples = [
            {
                "t0_path": p,
                "t1_path": self.data_root / "t1" / p.name,
                "mask_t0_path": self.data_root / "mask_t0" / p.name,
                "mask_t1_path": self.data_root / "mask_t1" / p.name,
                "mask_path": self.data_root / "mask" / p.name,
                # e.g. "00000000_F.png" -> "00000000.png", so all 4 directions
                # of a panorama land in the same split.
                "pano_name": p.name.rsplit("_", 1)[0] + ".png",
            }
            for p in all_t0
        ]
        self._apply_split()

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        assert num_images in (None, 2), (
            f"[PSCDPers] paired dataset only serves 2 frames, got num_images={num_images}"
        )
        s = self.samples[index]

        t0_img = Image.open(s["t0_path"]).convert("RGB")
        t1_img = Image.open(s["t1_path"]).convert("RGB")

        # Load masks at native image resolution; _finalize will resize.
        W, H = t0_img.size
        size_wh = (W, H)
        m0 = _load_mask_np(s["mask_t0_path"], size_wh)
        m1 = _load_mask_np(s["mask_t1_path"], size_wh)
        mc = _load_mask_np(s["mask_path"], size_wh)

        tgt0, tgt1 = self._select_masks(m0, m1, mc)
        ones = np.ones((H, W), dtype=bool)

        return {
            "images": [t0_img, t1_img],
            "masks": [tgt0, tgt1],
            "valid_masks": [ones, ones],
            "frame_paths": [str(s["t0_path"]), str(s["t1_path"])],
            "session_boundaries": [1, 1],
        }


# ---------------------------------------------------------------------------
# PSCD — panoramic images, mirrors RSCD baseline's CroppedPSCD dataloading
# ---------------------------------------------------------------------------


class PSCD(_PSCDBase):
    """PSCD panoramas cropped exactly like RSCD's ``CroppedPSCD`` (no resize before cropping).

    Args:
        data_root: Panorama directory; use the 1024x224 variant to reproduce RSCD.
        crop_num: Overlapping square windows per panorama (default 15), for train and test.
        crop_size: Window size (default 224, the panorama height).
        mask_source: "t0" (default, as RSCD; T1 invalid), "t1", or "both".
        Other arguments: see ``_PSCDBase`` (``split_source`` "rscd"; square stretch by default).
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
        crop_num: int = 15,
        crop_size: int = 224,
        mask_source: Literal["t0", "t1", "both"] = "t0",
        force_aspect_ratio: float = 1,
        stretch: bool = True,
        only_center_crop: bool = False,
        lighting_aug: str | None = None,
        split_source: str = "rscd",
    ) -> None:
        if mask_source not in ("t0", "t1", "both"):
            raise ValueError(
                f"mask_source must be 't0', 't1', or 'both', got {mask_source!r}"
            )
        super().__init__(
            data_root=data_root,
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
            split_source=split_source,
        )
        self.crop_num = crop_num
        self.crop_size = crop_size
        self.mask_source = mask_source

        t0_dir = self.data_root / "t0"
        all_t0 = sorted(p for p in t0_dir.glob("*.png") if not p.name.startswith("._"))
        if not all_t0:
            raise RuntimeError(
                f"No panoramic images found under {t0_dir}. "
                "Check that data_root points to the 1024x224/ variant."
            )

        self._all_samples = [
            {
                "t0_path": p,
                "t1_path": self.data_root / "t1" / p.name,
                "mask_t0_path": self.data_root / "mask_t0" / p.name,
                "mask_t1_path": self.data_root / "mask_t1" / p.name,
                "pano_name": p.name,
            }
            for p in all_t0
        ]
        self._apply_split()

        # RSCD's CroppedPSCD two-stage crop geometry (verbatim port), measured
        # from the actual panorama size rather than RSCD's hardcoded figsize.
        first_img = Image.open(self.samples[0]["t0_path"])
        pano_W, _pano_H = first_img.size  # e.g. (1024, 224)
        self._stride = (pano_W - crop_size) // (crop_num - 1)
        self._cropped_length = crop_size + (crop_num - 1) * self._stride
        self._cropped_prefix = (pano_W - self._cropped_length) // 2

    def __len__(self) -> int:
        return len(self.samples) * self.crop_num

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        assert num_images in (None, 2), (
            f"[PSCD] paired dataset only serves 2 frames, got num_images={num_images}"
        )
        pano_idx, tile_idx = divmod(index, self.crop_num)
        s = self.samples[pano_idx]
        crop = self.crop_size

        # --- load at native resolution — no resize before cropping ---------
        t0_img = Image.open(s["t0_path"]).convert("RGB")
        t1_img = Image.open(s["t1_path"]).convert("RGB")
        W, H = t0_img.size
        m0_np = _load_mask_np(s["mask_t0_path"], (W, H)) if self.mask_source != "t1" else None
        m1_np = _load_mask_np(s["mask_t1_path"], (W, H)) if self.mask_source != "t0" else None

        # --- two-stage RSCD crop: centered slice, then strided window ------
        x0 = self._cropped_prefix + self._stride * tile_idx

        def _crop_img(img: Image.Image) -> Image.Image:
            return img.crop((x0, 0, x0 + crop, crop))

        def _crop_mask(arr: np.ndarray) -> np.ndarray:
            return arr[:crop, x0 : x0 + crop].copy()

        t0_crop = _crop_img(t0_img)
        t1_crop = _crop_img(t1_img)
        m0_crop = _crop_mask(m0_np) if m0_np is not None else None
        m1_crop = _crop_mask(m1_np) if m1_np is not None else None

        zeros = np.zeros((crop, crop), dtype=np.float32)
        ones = np.ones((crop, crop), dtype=bool)
        none_valid = np.zeros((crop, crop), dtype=bool)

        if self.mask_source == "t0":
            masks = [m0_crop, zeros]
            valid_masks = [ones, none_valid]
        elif self.mask_source == "t1":
            masks = [zeros, m1_crop]
            valid_masks = [none_valid, ones]
        else:  # "both"
            masks = [m0_crop, m1_crop]
            valid_masks = [ones, ones]

        return {
            "images": [t0_crop, t1_crop],
            "masks": masks,
            "valid_masks": valid_masks,
            "frame_paths": [str(s["t0_path"]), str(s["t1_path"])],
            "session_boundaries": [1, 1],
        }
