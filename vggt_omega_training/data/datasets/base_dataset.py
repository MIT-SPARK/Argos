"""BaseCDDataset: shared preprocessing and augmentation for all change-detection datasets.

Subclasses implement ``load_raw``; this class resizes every frame to one shared H x W (the same
shape helpers as inference), applies shared color jitter and flip (train only), an optional
cross-session lighting change, and a session-level order swap. Each sample is a sequence of
sessions: ``images`` (N, 3, H, W), ``change_target`` and ``change_valid_mask`` (N, H, W),
``frame_paths`` and ``session_boundaries`` (session sizes summing to N, e.g. [1, 1] or [T, T]).
"""

from __future__ import annotations

import random
from typing import Dict, List

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageFile
from torch.utils.data import Dataset

from vggt_omega.utils.load_fn import (
    _balanced_target_shape,
    _crop_to_supported_aspect_ratio,
)

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True


# ---------------------------------------------------------------------------
# Mask resize helpers (module-level so PSCD can reuse them for crop step)
# ---------------------------------------------------------------------------


def resize_float_mask(arr: np.ndarray, size_wh: tuple) -> np.ndarray:
    """Resize a ``(H,W) float32 {0,1}`` mask via NEAREST; returns numpy."""
    pil = Image.fromarray((arr * 255).astype(np.uint8), mode="L")
    pil = pil.resize(size_wh, Image.Resampling.NEAREST)
    return (np.array(pil) > 127).astype(np.float32)


def resize_bool_mask(arr: np.ndarray, size_wh: tuple) -> np.ndarray:
    """Resize a ``(H,W) bool`` mask via NEAREST; returns numpy."""
    pil = Image.fromarray(arr.astype(np.uint8) * 255, mode="L")
    pil = pil.resize(size_wh, Image.Resampling.NEAREST)
    return np.array(pil) > 127


# ---------------------------------------------------------------------------
# Cross-session lighting augmentation (rebuttal failure analysis)
# ---------------------------------------------------------------------------

# preset name -> (gain, gamma);  out = clamp(gain * x ** gamma, 0, 1)
LIGHTING_PRESETS: Dict[str, tuple] = {
    "mild_dark": (0.6, 1.2),
    "extreme_dark": (0.25, 1.6),
    "mild_bright": (1.1, 0.6),
    "extreme_bright": (1.2, 0.4),
}


def apply_lighting(images: torch.Tensor, gain: float, gamma: float) -> torch.Tensor:
    """Exposure gain + gamma on a float tensor in [0, 1]; returns a new tensor."""
    return (gain * images.clamp(0.0, 1.0).pow(gamma)).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class BaseCDDataset(Dataset):
    """Base class for CD datasets; subclasses set ``self.samples`` and implement ``load_raw``.

    Args:
        split: "train", "val" or "test"; jitter and flip only apply to "train".
        image_resolution, patch_size: Target size for ``_balanced_target_shape``.
        color_jitter, horizontal_flip: Shared across all frames (train only).
        random_order_swap: Swap the order of the sessions (also at eval unless disabled).
        lighting_aug: Optional ``LIGHTING_PRESETS`` key; changes the exposure of session 2
            only, on every split.
    """

    # Number of frames per __getitem__ call.  Subclasses with N>2 override this.
    frames_per_sample: int = 2

    # True for paired (N=2 only) datasets, False for video datasets (any even N); used to
    # split training data into the paired and video loaders.
    is_paired: bool = True

    def __init__(
        self,
        split: str,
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
        super().__init__()
        if lighting_aug is not None and lighting_aug not in LIGHTING_PRESETS:
            raise ValueError(
                f"lighting_aug must be None or one of {sorted(LIGHTING_PRESETS)}, "
                f"got {lighting_aug!r}"
            )
        self.lighting_aug = lighting_aug
        self.split = split
        self.training = split == "train"
        self.image_resolution = image_resolution
        self.patch_size = patch_size
        self.color_jitter = color_jitter and self.training
        self.horizontal_flip = horizontal_flip and self.training
        self.random_order_swap = random_order_swap
        self.force_aspect_ratio = force_aspect_ratio
        # stretch=True: resize full frame to target H×W without cropping (BILINEAR),
        #   mirrors C-3PO's Resize((H,W)). Mutually exclusive with only_center_crop.
        self.stretch = stretch
        # only_center_crop=True: lossless center-crop to target H×W (no resize),
        #   mirrors RSCD's CenterCrop(figsize). Requires source >= target. Mutually
        #   exclusive with stretch.
        self.only_center_crop = only_center_crop
        assert not (stretch and only_center_crop), (
            "stretch and only_center_crop are mutually exclusive"
        )

        self._jitter = (
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
            if self.color_jitter
            else None
        )

        # Subclasses populate this.
        self.samples: List = []

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        """Load sample ``index`` before augmentation (CPU only).

        Returns:
            dict with ``images`` (N PIL images), ``masks`` (N float32 {0, 1} arrays),
            ``valid_masks`` (N bool arrays), ``frame_paths`` (N str) and ``session_boundaries``
            (required; [1, 1] for paired datasets).

        Args:
            num_images: Requested frame count from the dynamic sampler (``None`` = dataset
                default); video datasets split it evenly across the two sessions.
        """
        raise NotImplementedError("Subclasses must implement load_raw(index) -> dict.")

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx) -> Dict:
        """Return an augmented sample for an int or ``(idx, num_images, aspect_ratio)`` index.

        A given ``aspect_ratio`` forces one shape for the whole batch, so samples can be stacked.
        """
        aspect_ratio = None
        num_images = None
        if isinstance(idx, tuple):
            num_images = idx[1] if len(idx) > 1 else None
            aspect_ratio = idx[2] if len(idx) > 2 else None
            idx = idx[0]
        raw = self.load_raw(idx, num_images=num_images)
        return self._finalize(raw, aspect_ratio=aspect_ratio)

    # ------------------------------------------------------------------
    # Shared augmentation + tensorization pipeline
    # ------------------------------------------------------------------

    @staticmethod
    def _center_crop_to_aspect(
        img: "Image.Image",
        mask: np.ndarray,
        valid: np.ndarray,
        target_aspect: float,
    ):
        """Center-crop *img*, *mask*, and *valid* to *target_aspect* (H/W).

        Preserves as much of the image as possible.  All three are cropped
        with the same box so pixel alignment is maintained.
        """
        W, H = img.size
        src_aspect = H / max(W, 1)
        if src_aspect > target_aspect:
            # Image is too tall → crop height
            new_h = max(1, int(round(W * target_aspect)))
            top = (H - new_h) // 2
            box = (0, top, W, top + new_h)
            img = img.crop(box)
            mask = mask[top : top + new_h, :]
            valid = valid[top : top + new_h, :]
        elif src_aspect < target_aspect:
            # Image is too wide → crop width
            new_w = max(1, int(round(H / target_aspect)))
            left = (W - new_w) // 2
            box = (left, 0, left + new_w, H)
            img = img.crop(box)
            mask = mask[:, left : left + new_w]
            valid = valid[:, left : left + new_w]
        return img, mask, valid

    def _finalize(self, raw: Dict, aspect_ratio: float | None = None) -> Dict:
        """Run the shared preprocessing on ``load_raw`` output and return the sample dict.

        Args:
            aspect_ratio: Forced target aspect ratio from the sampler; ``None`` uses frame 0's own.
        """
        pil_images = raw["images"]  # list[PIL.Image], len N
        np_masks = raw["masks"]  # list[np.ndarray (H,W) float32]
        np_valids = raw["valid_masks"]  # list[np.ndarray (H,W) bool]
        frame_paths = list(raw["frame_paths"])

        n = len(pil_images)

        if aspect_ratio is None:
            # TODO hacky way to get the forced aspect ratio without dynamic sampler
            # will be overridden by the dynamic batch sampler aspect ratio
            aspect_ratio = self.force_aspect_ratio
        # ------------------------------------------------------------------
        # 1. Shared target H x W (forced aspect ratio, or frame 0's own).
        # ------------------------------------------------------------------
        if aspect_ratio is not None:
            # Sampler already clipped to a supported range; use as-is.
            target_h, target_w = _balanced_target_shape(
                aspect_ratio, self.image_resolution, self.patch_size
            )
        else:
            img0 = _crop_to_supported_aspect_ratio(pil_images[0])
            W0, H0 = img0.size
            aspect = H0 / max(W0, 1)
            target_h, target_w = _balanced_target_shape(
                aspect, self.image_resolution, self.patch_size
            )
        size_wh = (target_w, target_h)
        target_aspect = target_h / max(target_w, 1)

        # ------------------------------------------------------------------
        # 2. Resize images (bicubic) and masks (nearest) to the shared H x W. Frames with a
        # different aspect ratio than frame 0 get cropped, so keep one ratio per sample.
        # ------------------------------------------------------------------
        resized_imgs: List[Image.Image] = []
        if aspect_ratio is not None:
            # Forced path: only_center_crop (pixel crop, as RSCD), stretch (full-frame
            # resize, as C-3PO), or default (crop to the aspect ratio, then resize).
            new_masks: List[np.ndarray] = []
            new_valids: List[np.ndarray] = []
            for img, msk, vld in zip(pil_images, np_masks, np_valids):
                if self.only_center_crop:
                    W_src, H_src = img.size
                    assert target_h <= H_src and target_w <= W_src, (
                        f"only_center_crop requires target ({target_h},{target_w}) "
                        f"<= source ({H_src},{W_src})"
                    )
                    top = (H_src - target_h) // 2
                    left = (W_src - target_w) // 2
                    img = img.crop((left, top, left + target_w, top + target_h))
                    msk = msk[top : top + target_h, left : left + target_w]
                    vld = vld[top : top + target_h, left : left + target_w]
                elif self.stretch:
                    img = img.resize(size_wh, Image.Resampling.BILINEAR)
                else:
                    img, msk, vld = self._center_crop_to_aspect(
                        img, msk, vld, target_aspect
                    )
                    img = img.resize(size_wh, Image.Resampling.BICUBIC)
                resized_imgs.append(img)
                new_masks.append(msk)
                new_valids.append(vld)
            np_masks = new_masks
            np_valids = new_valids
        else:
            # Default path: use _crop_to_supported_aspect_ratio as before.
            for img in pil_images:
                img = _crop_to_supported_aspect_ratio(img)
                img = img.resize(size_wh, Image.Resampling.BICUBIC)
                resized_imgs.append(img)

        resized_masks = [resize_float_mask(m, size_wh) for m in np_masks]
        resized_valids = [resize_bool_mask(v, size_wh) for v in np_valids]

        # ------------------------------------------------------------------
        # 3. Symmetric color jitter (same parameters to every frame).
        # ------------------------------------------------------------------
        if self.color_jitter and self._jitter is not None:
            fn_idx, b_f, c_f, s_f, h_f = T.ColorJitter.get_params(
                self._jitter.brightness,
                self._jitter.contrast,
                self._jitter.saturation,
                self._jitter.hue,
            )
            for fn_id in fn_idx:
                for i in range(n):
                    if fn_id == 0 and b_f is not None:
                        resized_imgs[i] = TF.adjust_brightness(resized_imgs[i], b_f)
                    elif fn_id == 1 and c_f is not None:
                        resized_imgs[i] = TF.adjust_contrast(resized_imgs[i], c_f)
                    elif fn_id == 2 and s_f is not None:
                        resized_imgs[i] = TF.adjust_saturation(resized_imgs[i], s_f)
                    elif fn_id == 3 and h_f is not None:
                        resized_imgs[i] = TF.adjust_hue(resized_imgs[i], h_f)

        # ------------------------------------------------------------------
        # 4. Shared horizontal flip (p = 0.5).
        # ------------------------------------------------------------------
        if self.horizontal_flip and random.random() < 0.5:
            resized_imgs = [TF.hflip(img) for img in resized_imgs]
            resized_masks = [np.flip(m, axis=1).copy() for m in resized_masks]
            resized_valids = [np.flip(v, axis=1).copy() for v in resized_valids]

        # ------------------------------------------------------------------
        # 5. To tensors and stack → (N, 3, H, W) / (N, H, W).
        # ------------------------------------------------------------------
        to_tensor = T.ToTensor()
        img_tensors = [to_tensor(img) for img in resized_imgs]
        mask_tensors = [torch.from_numpy(m.astype(np.float32)) for m in resized_masks]
        valid_tensors = [torch.from_numpy(v) for v in resized_valids]

        images_t = torch.stack(img_tensors)  # (N, 3, H, W)
        targets_t = torch.stack(mask_tensors)  # (N, H, W)
        valids_t = torch.stack(valid_tensors)  # (N, H, W)

        # ------------------------------------------------------------------
        # 5b. Lighting change on session 2 (before the order swap).
        # ------------------------------------------------------------------
        if self.lighting_aug is not None:
            sb = raw.get("session_boundaries", None)
            assert sb is not None and len(sb) >= 2, (
                "lighting_aug requires session_boundaries with >= 2 sessions"
            )
            start, end = sb[0], sb[0] + sb[1]
            gain, gamma = LIGHTING_PRESETS[self.lighting_aug]
            images_t[start:end] = apply_lighting(images_t[start:end], gain, gamma)

        # ------------------------------------------------------------------
        # 6. Random order swap of whole session blocks; frame order within a session is kept.
        # ------------------------------------------------------------------
        session_boundaries = raw.get("session_boundaries", None)
        assert session_boundaries is not None, (
            "load_raw() must return 'session_boundaries' (list[int] summing to N); "
            "e.g. [1, 1] for paired T0/T1 datasets. See BaseCDDataset docstring."
        )
        session_boundaries = list(session_boundaries)
        assert sum(session_boundaries) == n, (
            f"session_boundaries {session_boundaries} must sum to N={n}"
        )

        # Optional per-slot cross-session match (view-match index) for paired-image baselines.
        match_index = raw.get("match_index", None)
        if match_index is not None:
            match_index = torch.as_tensor(match_index, dtype=torch.long)
            assert match_index.shape == (n,), (
                f"match_index must be shape (N,)=({n},), got {tuple(match_index.shape)}"
            )

        if self.random_order_swap and random.random() < 0.5:
            # Build block index ranges from session_boundaries.
            blocks: List[List[int]] = []
            cursor = 0
            for size in session_boundaries:
                blocks.append(list(range(cursor, cursor + size)))
                cursor += size

            # Reverse the session order (swap for 2 sessions; generalise later).
            blocks = blocks[::-1]
            session_boundaries = session_boundaries[::-1]

            # Flatten back to a per-frame permutation.
            perm = [i for block in blocks for i in block]
            images_t = images_t[perm]
            targets_t = targets_t[perm]
            valids_t = valids_t[perm]
            frame_paths = [frame_paths[i] for i in perm]

            if match_index is not None:
                # match_index holds slot indices, so remap them into the new slot order:
                # new slot i -> inv[match_index[perm[i]]].
                perm_t = torch.as_tensor(perm, dtype=torch.long)
                inv = torch.empty(n, dtype=torch.long)
                inv[perm_t] = torch.arange(n)
                match_index = inv[match_index[perm_t]]

        out = {
            "images": images_t,  # (N, 3, H, W) float32 [0,1]
            "change_target": targets_t,  # (N, H, W)   float32 {0,1}
            "change_valid_mask": valids_t,  # (N, H, W)   bool
            "frame_paths": frame_paths,  # list[str] len N
            "session_boundaries": session_boundaries,  # list[int], post-swap order
        }
        if match_index is not None:
            out["match_index"] = match_index  # (N,) long, post-swap slot indices
        return out
