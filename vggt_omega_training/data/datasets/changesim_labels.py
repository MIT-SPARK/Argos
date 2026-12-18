"""CPU-only decoder from ChangeSim's RGB change labels to a binary target and valid mask.

The palette index is the change type (0 static, 1 add, 2 remove, 3 rotated, 4 replace).
Index 0 is negative, types in ``ignore_types`` are invalid, any other type is positive; colors
not in the palette are invalid. With ``ignore_types=()`` this matches ``label > 0`` (C-3PO).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Palette loading
# ---------------------------------------------------------------------------

def _load_palette(palette_path: str | Path) -> np.ndarray:
    """Load the idx2color palette.  Returns shape (N, 3) uint8 array."""
    path = Path(palette_path).resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"idx2color.txt not found at {path}.  Pass palette_path explicitly."
        )
    # Each line looks like: "[  0   0   0]" or "[ 81  38   0]"
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip().strip("[]")
            if not line:
                continue
            entries.append([int(v) for v in line.split()])
    return np.array(entries, dtype=np.uint8)  # (N, 3)


# --- Change-type binary map (palette index -> binary / valid); the PNGs store the change
# type directly as the palette index.


def _build_binary_and_valid_luts(
    num_palette: int,
    ignore_types: Tuple[int, ...] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (binary_lut, valid_lut) indexed by palette index, following the ``ignore_types`` policy."""
    _ignore = set(ignore_types)
    binary_lut = np.zeros(num_palette, dtype=np.float32)
    valid_lut = np.ones(num_palette, dtype=bool)

    for idx in range(num_palette):
        if idx in _ignore:  # caller-specified exclusion
            binary_lut[idx] = 0.0
            valid_lut[idx] = False
        elif idx == 0:  # static / background
            binary_lut[idx] = 0.0
            valid_lut[idx] = True
        else:  # any non-background change type
            binary_lut[idx] = 1.0
            valid_lut[idx] = True

    return binary_lut, valid_lut


# ---------------------------------------------------------------------------
# Decoder class  (caches the LUTs; instantiate once and reuse)
# ---------------------------------------------------------------------------


class ChangeSimLabelDecoder:
    """Decode a ChangeSim RGB change label into a binary target and valid mask.

    Args:
        palette_path: ``idx2color.txt``.
        ignore_types: Change types marked invalid (default none; ``(3,)`` drops rotations).
    """

    def __init__(
        self,
        palette_path: str | Path,
        ignore_types: Tuple[int, ...] = (),
    ) -> None:
        palette = _load_palette(palette_path)  # (N, 3) uint8
        self._palette = palette  # for debug
        self._num_palette = len(palette)

        # RGB -> palette index lookup table; unknown colors map to -1.
        lut = np.full((256, 256, 256), -1, dtype=np.int16)
        for idx, (r, g, b) in enumerate(palette):
            lut[int(r), int(g), int(b)] = idx
        self._rgb_to_idx_lut = lut  # (256,256,256)

        self._binary_lut, self._valid_lut = _build_binary_and_valid_luts(
            self._num_palette, ignore_types=ignore_types
        )

    # ------------------------------------------------------------------

    def decode(
        self,
        label_rgb: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode an (H, W, 3) uint8 RGB label (or an (H, W) index map).

        Returns:
            ``(change_target, valid_mask)``: (H, W) float {0, 1} and (H, W) bool.
        """
        if label_rgb.ndim == 2:
            raise ValueError("Expected (H,W,3) RGB array, not greyscale.")
        H, W, _ = label_rgb.shape

        r = label_rgb[:, :, 0].astype(np.int32)
        g = label_rgb[:, :, 1].astype(np.int32)
        b = label_rgb[:, :, 2].astype(np.int32)

        # Lookup: (H,W) int16 palette indices; -1 = unknown
        palette_idx = self._rgb_to_idx_lut[r, g, b]  # (H, W)

        # For any pixel not in the palette, mark invalid and treat as static
        unknown_mask = palette_idx < 0
        palette_idx_safe = np.where(unknown_mask, 0, palette_idx).astype(np.int32)

        binary_np = self._binary_lut[palette_idx_safe]  # (H, W) float32
        valid_np = self._valid_lut[palette_idx_safe]  # (H, W) bool
        valid_np = valid_np & ~unknown_mask  # also exclude unknowns

        return (
            torch.from_numpy(binary_np),  # (H, W) float32
            torch.from_numpy(valid_np),  # (H, W) bool
        )
