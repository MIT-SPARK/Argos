# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Figure helpers: ``make_change_figure`` overlays predictions and GT on every frame slot."""

from __future__ import annotations

from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch


def make_change_figure(
    images,
    change_prob,
    change_target,
    valid_mask,
    max_samples: int = 8,
    non_interactive: bool = True,
    sample_indices: Optional[list] = None,
) -> plt.Figure:
    """Figure with two rows per sample (prediction in red, valid GT in green) and one column per frame.

    Args:
        images: (B, N, 3, H, W) in [0, 1], or a list of per-sample (N, 3, H, W) with any H x W.
        change_prob, change_target, valid_mask: Same layout, (B, N, H, W) or lists.
        sample_indices: Dataset indices shown in the row labels (default: position in batch).

    Returns:
        matplotlib Figure; close it after use.
    """
    if non_interactive:
        matplotlib.use("Agg")  # non-interactive backend — safe in training workers

    # --- normalize to per-sample lists so samples of different H×W are supported.
    # ``list(tensor)`` decomposes a batched (B, ...) tensor along dim 0 into
    # per-sample slices; a list input is just shallow-copied through unchanged.
    images = list(images)
    change_prob = list(change_prob)
    change_target = list(change_target)
    valid_mask = list(valid_mask)

    B = min(len(images), max_samples)

    def _to_hwc(t: torch.Tensor) -> np.ndarray:
        """(C, H, W) float → (H, W, C) numpy clipped to [0, 1]."""
        return t.detach().float().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy()

    def _overlay(rgb: np.ndarray, mask: np.ndarray, color: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """Blend ``color`` into ``rgb`` wherever ``mask`` is True."""
        out = rgb.copy()
        out[mask] = out[mask] * (1.0 - alpha) + color * alpha
        return out

    pred_color = np.array([1.0, 0.0, 0.0])  # red
    gt_color = np.array([0.0, 1.0, 0.0])  # green

    N = images[0].shape[0]  # number of frames per sample (session_boundaries-derived; constant across samples)

    # Per-sample, per-frame numpy arrays (H×W may differ sample-to-sample within a column).
    pred_masks = [
        (change_prob[i].detach().cpu().numpy() > 0.5) for i in range(B)
    ]  # list[(N, H_i, W_i) bool]
    gt_masks = [
        (change_target[i].detach().cpu().numpy() > 0.5)
        & valid_mask[i].detach().cpu().numpy().astype(bool)
        for i in range(B)
    ]  # list[(N, H_i, W_i) bool]

    # --- per-column width ratios: widest (w/h) image seen in that frame slot, across all samples ---
    width_ratios = []
    for s in range(N):
        ar = max(images[i][s].shape[-1] / images[i][s].shape[-2] for i in range(B))
        width_ratios.append(ar)

    # --- layout: 2*B rows × N cols. Row pair per sample: [Pred, GT]. Column width ∝ widest image. ---
    unit_w, row_h = 3.5, 3.2
    fig = plt.figure(figsize=(unit_w * sum(width_ratios), row_h * 2 * B))
    gs = fig.add_gridspec(2 * B, N, width_ratios=width_ratios)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(N)] for r in range(2 * B)]

    for col in range(N):
        axes[0][col].set_title(f"Frame {col}", fontsize=9)

    for i in range(B):
        pred_row = 2 * i
        gt_row = 2 * i + 1
        for s in range(N):
            rgb = _to_hwc(images[i][s])
            axes[pred_row][s].imshow(_overlay(rgb, pred_masks[i][s], pred_color))
            axes[pred_row][s].axis("off")
            axes[gt_row][s].imshow(_overlay(rgb, gt_masks[i][s], gt_color))
            axes[gt_row][s].axis("off")

        # NOTE: axis("off") above hides *all* axis decorations, including a
        # normal set_ylabel — so row labels are drawn as free-floating text
        # to the left of the axes instead (independent of axis("off")).
        row_label = f"idx {sample_indices[i]}" if sample_indices is not None else f"sample {i}"
        axes[pred_row][0].text(
            -0.1, 0.5, f"{row_label}\nPred", transform=axes[pred_row][0].transAxes,
            fontsize=7, rotation=0, ha="right", va="center",
        )
        axes[gt_row][0].text(
            -0.1, 0.5, "GT", transform=axes[gt_row][0].transAxes,
            fontsize=7, rotation=0, ha="right", va="center",
        )

    fig.suptitle(f"Change-detection predictions ({B} samples)", fontsize=12, y=1.01)
    plt.tight_layout()
    return fig
