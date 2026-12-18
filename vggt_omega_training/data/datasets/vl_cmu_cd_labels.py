"""CPU-only decoder from VL-CMU-CD's RGB class labels (``imreadgtpng.m`` table) to binary + valid.

Class 0 (black) is masked out (invalid), class 1 (white) is no-change, classes 2-11 are
change; unknown colors are invalid.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Color table (from imreadgtpng.m), indexed 0-11 as (R, G, B)
# ---------------------------------------------------------------------------
_CLASS_COLORS: list[tuple[int, int, int]] = [
    (0,   0,   0),    # 0  mask-out (ignore)
    (255, 255, 255),  # 1  no-change
    (136,   0,  21),  # 2  barrier
    (237,  28,  36),  # 3  bin
    (255, 127,  39),  # 4  construction-maintenance
    (255, 242,   0),  # 5  misc
    ( 34, 177,  76),  # 6  other-objects
    (  0, 162, 232),  # 7  person-cycle
    ( 63,  72, 204),  # 8  rubbish
    (163,  73, 164),  # 9  sign
    (255, 174, 201),  # 10 traffic-cone
    (181, 230,  29),  # 11 vehicle
]

# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class VLCMUCDLabelDecoder:
    """Decode a VL-CMU-CD RGB change-label image to a binary target + valid mask.

    Instantiate once and reuse — the 256³ LUT is built on first construction.
    """

    def __init__(self) -> None:
        # Build a (256,256,256) int16 lookup: RGB → class_id, or -1 if unknown.
        lut: np.ndarray = np.full((256, 256, 256), -1, dtype=np.int16)
        for class_id, (r, g, b) in enumerate(_CLASS_COLORS):
            lut[r, g, b] = class_id
        self._lut = lut  # (256, 256, 256) int16

    # ------------------------------------------------------------------

    def decode(
        self,
        label_rgb: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode an (H, W, 3) uint8 RGB label.

        Returns:
            ``(change_target, valid_mask)``: (H, W) float {0, 1} and (H, W) bool.
        """
        if label_rgb.ndim != 3 or label_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected (H,W,3) RGB array, got shape {label_rgb.shape}"
            )
        r = label_rgb[:, :, 0].astype(np.int32)
        g = label_rgb[:, :, 1].astype(np.int32)
        b = label_rgb[:, :, 2].astype(np.int32)

        class_id = self._lut[r, g, b]  # (H, W) int16; -1 = unknown

        # Binary: class >= 2 → changed
        binary = (class_id >= 2).astype(np.float32)   # (H, W) float32

        # Valid: class != 0 (ignore/mask-out) AND known color
        valid = (class_id >= 1)                         # (H, W) bool

        return (
            torch.from_numpy(binary),
            torch.from_numpy(valid),
        )
