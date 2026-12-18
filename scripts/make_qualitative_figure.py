#!/usr/bin/env python3
"""Stage 2 of the qualitative pipeline: render per-scene comparison figures from the dump tree.

Reads only ``<dump-root>/<dataset>/<scene>/{rgb,gt,valid,pred/<model>}`` (no torch or model code),
so the rows shown are whatever models were dumped in stage 1.

    python scripts/make_qualitative_figure.py --dump-root qualitative_results --dataset vscd \
        --all-scenes --models vscdnet:VSCDNet ours:Ours --frames uniform:2 --out-dir figures/
    python scripts/make_qualitative_figure.py ... --width 512 --height 384      # fixed panel size
    python scripts/make_qualitative_figure.py ... --stack-sessions              # reference row on top
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

# Times-like serif; Liberation Serif / Nimbus Roman are metric-compatible fallbacks.
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman", "Nimbus Roman", "Liberation Serif",
    "FreeSerif", "DejaVu Serif",
]
plt.rcParams["mathtext.fontset"] = "dejavuserif"

TP_COLOR = np.array([0.0, 1.0, 0.0])  # green
FP_COLOR = np.array([1.0, 0.0, 0.0])  # red
FN_COLOR = np.array([1.0, 1.0, 0.0])  # yellow
GT_COLOR = np.array([0.0, 1.0, 0.0])  # green (RGB+GT overlay row)


# ===========================================================================
# Dump-tree reading
# ===========================================================================


def _load_meta(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _load_mask(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L")) > 127


def _load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def _resize_mask_to(mask: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    """NEAREST-resize a boolean mask to ``(H, W)`` — binary data, so
    bilinear/bicubic would introduce fractional values."""
    h, w = size_hw
    if mask.shape == (h, w):
        return mask
    pil = Image.fromarray((mask.astype(np.uint8) * 255))
    pil = pil.resize((w, h), Image.Resampling.NEAREST)
    return np.array(pil) > 127


def _resize_rgb_to(rgb: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    """BILINEAR-resize a ``(H, W, 3)`` float32 [0,1] RGB array to ``(H, W)``.

    Used for the optional ``--width``/``--height`` output-shape override
    (see :func:`render_scene`) — deliberately allows a non-native aspect
    ratio (stretch), unlike the rest of the pipeline's aspect-preserving
    resizes.
    """
    h, w = size_hw
    if rgb.shape[:2] == (h, w):
        return rgb
    pil = Image.fromarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))
    pil = pil.resize((w, h), Image.Resampling.BILINEAR)
    return np.array(pil).astype(np.float32) / 255.0


def discover_models(scene_dir: Path) -> List[str]:
    pred_dir = scene_dir / "pred"
    if not pred_dir.is_dir():
        return []
    return sorted(p.name for p in pred_dir.iterdir() if p.is_dir())


def resolve_model_order(scene_dir: Path, models_arg: Optional[List[str]]) -> List[Tuple[str, Optional[str]]]:
    """Return ``[(model_key, label_override_or_None), ...]`` in render order.

    Default (``models_arg`` is None): every subdir of ``pred/``, sorted, with
    ``ours`` forced last (matches the "baselines then ours" convention).
    """
    if models_arg:
        out = []
        for spec in models_arg:
            if ":" in spec:
                key, label = spec.split(":", 1)
            else:
                key, label = spec, None
            out.append((key, label))
        return out
    keys = discover_models(scene_dir)
    if "ours" in keys:
        keys = [k for k in keys if k != "ours"] + ["ours"]
    return [(k, None) for k in keys]


def resolve_frame_slots(
    scene_meta: dict, frames_arg: Optional[str], sessions_arg: str
) -> List[int]:
    """Resolve ``--frames`` into a sorted list of global frame-slot indices.

    ``uniform:K`` picks K evenly spaced slots *within each session block*
    (from ``session_boundaries``); an explicit comma list is used verbatim.
    N=2 paired datasets (``session_boundaries == [1, 1]``) always include
    both slots regardless of ``--frames``.
    """
    boundaries = scene_meta.get("session_boundaries") or [scene_meta["num_frames"]]
    n = scene_meta["num_frames"]

    if len(boundaries) == 2 and boundaries[0] == 1 and boundaries[1] == 1:
        slots = [0, 1]
    elif frames_arg is None:
        slots = list(range(n))
    elif frames_arg.startswith("uniform:"):
        k = int(frames_arg.split(":", 1)[1])
        slots = []
        cursor = 0
        for size in boundaries:
            if size <= 0:
                cursor += size
                continue
            kk = min(k, size)
            picks = np.linspace(0, size - 1, num=kk)
            picks = sorted(set(int(round(p)) for p in picks))
            slots.extend(cursor + p for p in picks)
            cursor += size
    else:
        slots = sorted(int(x) for x in frames_arg.split(",") if x.strip())

    if sessions_arg != "both":
        cursor = 0
        keep_range = None
        for i, size in enumerate(boundaries):
            tag = "a" if i == 0 else "b" if i == 1 else str(i)
            if tag == sessions_arg:
                keep_range = (cursor, cursor + size)
            cursor += size
        if keep_range is not None:
            slots = [s for s in slots if keep_range[0] <= s < keep_range[1]]

    return sorted(set(slots))


def session_tag_for_slot(boundaries: List[int], slot: int) -> Tuple[str, int]:
    """Return ``(session_tag, local_index)`` for a global slot index."""
    cursor = 0
    for i, size in enumerate(boundaries):
        if cursor <= slot < cursor + size:
            tag = chr(ord("A") + i) if i < 26 else str(i)
            return tag, slot - cursor
        cursor += size
    return "?", slot


# ===========================================================================
# Rendering
# ===========================================================================


def _overlay_tp_fp_fn(rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, alpha: float) -> np.ndarray:
    out = rgb.copy()
    tp = pred & gt & valid
    fp = pred & ~gt & valid
    fn = (~pred) & gt & valid
    invalid = ~valid
    out[tp] = out[tp] * (1 - alpha) + TP_COLOR * alpha
    out[fp] = out[fp] * (1 - alpha) + FP_COLOR * alpha
    out[fn] = out[fn] * (1 - alpha) + FN_COLOR * alpha
    out[invalid] = out[invalid] * 0.5  # dim invalid pixels
    return out


ROW_LABEL_FONTSIZE = 24
SESSION_LABEL_FONTSIZE = 24
# Inches reserved under the grid for the V0/V1 arrows (added to the figure height so the
# image grid is not squeezed).
SESSION_ARROW_RESERVE_IN = 1.3
# Blank column between sessions, as a fraction of one image column (--session-gap).
SESSION_GAP_RATIO = 0.06


def _bare_axis(ax) -> None:
    """Hide ticks/spines like ``ax.axis("off")`` but, unlike it, leaves the
    y-axis label (used by :func:`_add_row_label`) visible and under
    ``tight_layout``'s normal, font-size-aware spacing management -- a fixed
    manual text offset (the previous approach) has to be re-tuned by hand
    every time the label font size changes, and stops clearing the image the
    moment the offset is too small for the new size."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _add_row_label(ax, text: str) -> None:
    """Vertical, bold row label to the left of *ax* — mirrors the "G.T." /
    "SceneDiff" style row labels in published qualitative figures. Uses a
    real ``ylabel`` (rotation=90 is its default) so ``tight_layout`` reserves
    exactly the margin this text needs, at any font size — see
    :func:`_bare_axis`.
    """
    ax.set_ylabel(text, fontsize=ROW_LABEL_FONTSIZE, fontweight="bold", labelpad=14)


def _fit_grid_height_to_images(fig: plt.Figure, axes: List[List], img_aspect: float,
                               hspace: float, extra_bottom_in: float) -> None:
    """Trim the figure height so each grid cell is exactly as tall as its image (removes row slack).

    Run after the final ``subplots_adjust`` and before ``_add_session_arrows``.
    """
    fig_w, fig_h = fig.get_size_inches()
    # original=True: the gridspec cell itself, not the aspect-shrunk box the axes
    # is actually drawn in (which would always look like a perfect fit).
    pos = axes[0][0].get_position(original=True)
    cell_w, cell_h = pos.width * fig_w, pos.height * fig_h
    target_h = cell_w / img_aspect
    if target_h >= cell_h:
        return
    n_rows = len(axes)
    sp = fig.subplotpars
    top_in, bottom_in = (1.0 - sp.top) * fig_h, sp.bottom * fig_h
    region_in = target_h * (n_rows + (n_rows - 1) * hspace) + extra_bottom_in
    new_h = top_in + bottom_in + region_in
    fig.set_size_inches(fig_w, new_h)
    fig.subplots_adjust(top=1.0 - top_in / new_h, bottom=bottom_in / new_h)


def _add_session_arrows(fig: plt.Figure, axes: List[List], boundaries: List[int], slots: List[int]) -> None:
    """Draw a labeled horizontal arrow under each session's columns (e.g.
    ``V0`` under the reference-session columns, ``V1`` under the query-session
    columns) — mirrors the "Before"/"After" arrows in published qualitative
    figures. A session with none of its slots displayed (e.g. ``--sessions a``)
    is skipped. Must run after ``plt.tight_layout()`` so axes positions (in
    figure-fraction coordinates) are final.
    """
    bottom_row = axes[-1]
    session_cols: Dict[int, List[int]] = {}
    cursor = 0
    for i, size in enumerate(boundaries):
        for c, slot in enumerate(slots):
            if cursor <= slot < cursor + size:
                session_cols.setdefault(i, []).append(c)
        cursor += size
    if not session_cols:
        return

    # Reserve space below the grid for the arrow and label (pre-added to the figure height).
    fig_h = fig.get_size_inches()[1]
    extra_frac = SESSION_ARROW_RESERVE_IN / fig_h
    top, bottom, left, right = (
        fig.subplotpars.top, fig.subplotpars.bottom,
        fig.subplotpars.left, fig.subplotpars.right,
    )
    new_bottom = bottom + extra_frac
    fig.subplots_adjust(top=top, bottom=new_bottom, left=left, right=right)

    arrow_y = new_bottom - extra_frac * 0.25
    label_y = new_bottom - extra_frac * 0.4

    for i in sorted(session_cols):
        cols = session_cols[i]
        if not cols:
            continue
        x0 = bottom_row[cols[0]].get_position().x0
        x1 = bottom_row[cols[-1]].get_position().x1
        pad = (x1 - x0) * 0.03
        arrow = mpatches.FancyArrowPatch(
            (x0 + pad, arrow_y), (x1 - pad, arrow_y), transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=32, linewidth=3.5, color="black",
            clip_on=False,
        )
        fig.add_artist(arrow)
        fig.text(
            (x0 + x1) / 2, label_y, f"V{i}", ha="center", va="top",
            fontsize=SESSION_LABEL_FONTSIZE, fontweight="bold",
        )


def _session_of_slots(boundaries: List[int], slots: List[int]) -> List[str]:
    """Session tag ('A', 'B', ...) for each displayed slot, in column order."""
    return [session_tag_for_slot(boundaries, s)[0] for s in slots]


def _add_reference_divider(fig: plt.Figure, axes: List[List]) -> None:
    """Dashed rule between the reference row and the query rows in ``--stack-sessions`` mode,
    since they are not positionally paired. Run after the final layout."""
    if len(axes) < 2:
        return
    ref_bottom = axes[0][0].get_position().y0
    qry_top = axes[1][0].get_position().y1
    y = 0.5 * (ref_bottom + qry_top)
    x0 = axes[0][0].get_position().x0
    x1 = axes[0][-1].get_position().x1
    pad = (x1 - x0) * 0.015
    line = Line2D(
        [x0 - pad, x1 + pad], [y, y], transform=fig.transFigure,
        color="black", linewidth=2.6, linestyle=(0, (4, 2)), clip_on=False,
    )
    fig.add_artist(line)


def _overlay_gt(rgb: np.ndarray, gt: np.ndarray, valid: np.ndarray, alpha: float) -> np.ndarray:
    out = rgb.copy()
    mask = gt & valid
    out[mask] = out[mask] * (1 - alpha) + GT_COLOR * alpha
    out[~valid] = out[~valid] * 0.5
    return out


def _gt_boxes(gt: np.ndarray, valid: np.ndarray, pad: int, min_area: int) -> List[Tuple[int, int, int, int]]:
    """Padded ``(x0, y0, x1, y1)`` boxes around each connected GT change region.

    Regions smaller than ``min_area`` pixels are dropped; boxes that overlap
    after padding are merged so one object never gets two nested boxes.
    """
    from scipy import ndimage

    lab, _ = ndimage.label((gt > 0) & valid)
    h, w = gt.shape
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or int((lab[sl] == i).sum()) < min_area:
            continue
        boxes.append([max(sl[1].start - pad, 0), max(sl[0].start - pad, 0),
                      min(sl[1].stop + pad, w), min(sl[0].stop + pad, h)])
    merged = True
    while merged:
        merged = False
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                A, B = boxes[a], boxes[b]
                if A[0] < B[2] and B[0] < A[2] and A[1] < B[3] and B[1] < A[3]:
                    boxes[a] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]
                    del boxes[b]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in boxes]


def render_scene(
    scene_dir: Path,
    models: List[Tuple[str, Optional[str]]],
    frames_arg: Optional[str],
    sessions_arg: str,
    alpha: float,
    show_rgb_row: bool,
    show_gt_row: bool,
    show_row_labels: bool = True,
    show_frame_names: bool = False,
    show_legend: bool = False,
    show_title: bool = False,
    session_gap: Optional[float] = None,
    out_size_hw: Optional[Tuple[int, int]] = None,
    stack_sessions: bool = False,
    gt_boxes: bool = False,
    gt_box_pad: int = 8,
    gt_box_min_area: int = 20,
    gt_box_width: float = 2.0,
) -> plt.Figure:
    """
    Args:
        out_size_hw: Optional (height, width) every panel is resized to (may stretch);
            default keeps the scene's native aspect ratio.
        stack_sessions: Show query frames as columns with the reference frames in a top row
            (for datasets whose reference session is unlabeled); the two are not paired.
            Needs two equal session blocks and ``sessions_arg == "both"``.
    """
    scene_meta = _load_meta(scene_dir / "meta.json")
    boundaries = scene_meta.get("session_boundaries") or [scene_meta["num_frames"]]
    frame_paths = scene_meta.get("frame_paths") or []
    slots = resolve_frame_slots(scene_meta, frames_arg, sessions_arg)
    if not slots:
        raise ValueError(f"No frame slots resolved for scene {scene_dir.name!r}.")

    ref_slots: List[int] = []
    if stack_sessions:
        if sessions_arg != "both":
            raise ValueError("--stack-sessions requires --sessions both (it needs both session's frames).")
        if len(boundaries) != 2:
            raise ValueError(
                f"--stack-sessions requires exactly two session blocks; scene {scene_dir.name!r} "
                f"has session_boundaries={boundaries!r}."
            )
        if boundaries == [1, 1]:
            # Refuse for N=2 paired datasets: their reference frame carries real labels.
            raise ValueError(
                f"--stack-sessions is for multi-image video-session datasets, not "
                f"N=2 paired datasets (scene {scene_dir.name!r} has "
                f"session_boundaries=[1, 1] -- its single V0 frame may carry real GT)."
            )
        sess_tags_all = _session_of_slots(boundaries, slots)
        ref_slots = [s for s, t in zip(slots, sess_tags_all) if t == "A"]
        qry_slots = [s for s, t in zip(slots, sess_tags_all) if t == "B"]
        if len(ref_slots) != len(qry_slots):
            raise ValueError(
                f"--stack-sessions requires equal reference/query slot counts for scene "
                f"{scene_dir.name!r}; got {len(ref_slots)} reference vs {len(qry_slots)} query."
            )
        col_slots = qry_slots
    else:
        col_slots = slots

    canon_h, canon_w = out_size_hw or (scene_meta["height"], scene_meta["width"])

    load_rgb_slots = sorted(set(col_slots) | set(ref_slots))
    rgb_by_slot = {
        s: _resize_rgb_to(_load_rgb(scene_dir / "rgb" / f"frame_{s:03d}.png"), (canon_h, canon_w))
        for s in load_rgb_slots
    }
    gt_by_slot = {
        s: _resize_mask_to(_load_mask(scene_dir / "gt" / f"frame_{s:03d}.png"), (canon_h, canon_w))
        for s in col_slots
    }
    valid_by_slot = {
        s: _resize_mask_to(_load_mask(scene_dir / "valid" / f"frame_{s:03d}.png"), (canon_h, canon_w))
        for s in col_slots
    }

    model_data = []  # (key, label, preds_by_slot, pred_valid_by_slot, sig_mismatch)
    for key, label_override in models:
        model_dir = scene_dir / "pred" / key
        meta_path = model_dir / "meta.json"
        if not meta_path.exists():
            print(f"[make_qualitative_figure] WARNING: scene {scene_dir.name!r} has no "
                  f"pred/{key}/ — skipping this row.", file=sys.stderr)
            continue
        model_meta = _load_meta(meta_path)
        label = label_override or model_meta.get("display_name") or key
        pred_valid = model_meta.get("pred_valid") or [True] * scene_meta["num_frames"]

        sig_mismatch = False
        msig = model_meta.get("preproc_signature") or {}
        ssig = scene_meta.get("preproc_signature") or {}
        if msig.get("stretch") != ssig.get("stretch") or msig.get("only_center_crop") != ssig.get("only_center_crop"):
            sig_mismatch = True
            print(
                f"[make_qualitative_figure] WARNING: scene {scene_dir.name!r} model {key!r} "
                f"preproc_signature disagrees with the canonical framing "
                f"(stretch/only_center_crop) — row may be misaligned.",
                file=sys.stderr,
            )

        preds_by_slot = {}
        for s in col_slots:
            p = _load_mask(model_dir / f"frame_{s:03d}.png")
            preds_by_slot[s] = _resize_mask_to(p, (canon_h, canon_w))
        model_data.append((key, label, preds_by_slot, pred_valid, sig_mismatch))

    n_cols = len(col_slots)
    n_rows = int(stack_sessions) + int(show_rgb_row) + int(show_gt_row) + len(model_data)
    if n_rows == 0:
        raise ValueError(f"No rows to render for scene {scene_dir.name!r}.")

    # unit_w must equal row_h: with aspect="equal" axes and width ratios set to the image
    # aspect, that is what makes images fill their cells (and fixes the row height in inches).
    ROW_HEIGHT_IN = 3.0
    unit_w = row_h = ROW_HEIGHT_IN
    # tight_layout collapses the gutters, so HSPACE/WSPACE are re-applied afterwards; the
    # session break is a separate spacer column.
    HSPACE, WSPACE = 0.023, 0.026

    img_aspect = canon_w / max(canon_h, 1)
    gap_ratio = SESSION_GAP_RATIO if session_gap is None else max(float(session_gap), 0.0)
    # Stacked mode's columns are all query-session frames -- no session
    # boundary is ever crossed within the row, so the gap spacer column
    # never applies regardless of gap_ratio.
    sess_tags = ["B"] * n_cols if stack_sessions else _session_of_slots(boundaries, col_slots)
    # width_ratios interleaves image columns with a thin blank column wherever
    # the session tag changes; grid_col_of_img maps a display column index to
    # its gridspec column so axes are only placed on the image columns.
    width_ratios: List[float] = []
    grid_col_of_img: List[int] = []
    for c in range(n_cols):
        grid_col_of_img.append(len(width_ratios))
        width_ratios.append(img_aspect)
        if gap_ratio > 0 and c < n_cols - 1 and sess_tags[c] != sess_tags[c + 1]:
            width_ratios.append(img_aspect * gap_ratio)

    # Extra height for the session arrows (none in stacked mode, which has no arrows).
    arrow_reserve = 0.0 if stack_sessions else SESSION_ARROW_RESERVE_IN
    fig = plt.figure(figsize=(
        max(unit_w * sum(width_ratios), 4), row_h * n_rows + arrow_reserve,
    ))
    # hspace/wspace are deliberately NOT passed to add_gridspec() (only later
    # via subplots_adjust after tight_layout): setting them here makes
    # tight_layout() fall back to crude oversized margins on every side.
    gs = fig.add_gridspec(n_rows, len(width_ratios), width_ratios=width_ratios)
    axes = [[fig.add_subplot(gs[r, grid_col_of_img[c]]) for c in range(n_cols)]
            for r in range(n_rows)]

    if show_frame_names and not stack_sessions:
        for c, slot in enumerate(col_slots):
            tag, local_idx = session_tag_for_slot(boundaries, slot)
            basename = Path(frame_paths[slot]).name if slot < len(frame_paths) else f"slot{slot}"
            axes[0][c].set_title(f"{tag}{local_idx} · {basename}", fontsize=7)

    row = 0
    if stack_sessions:
        for c, slot in enumerate(ref_slots):
            axes[row][c].imshow(np.clip(rgb_by_slot[slot], 0, 1), aspect="equal")
            _bare_axis(axes[row][c])
            if show_frame_names:
                basename = Path(frame_paths[slot]).name if slot < len(frame_paths) else f"slot{slot}"
                axes[row][c].set_title(f"ref · {basename}", fontsize=7)
        if show_row_labels:
            _add_row_label(axes[row][0], "Reference")
        row += 1
        if show_frame_names:
            # The next row rendered (RGB, GT, or the first model) is the one
            # holding the query-session columns -- title it here since none
            # of those branches know they're "first" in stack mode.
            for c, slot in enumerate(col_slots):
                basename = Path(frame_paths[slot]).name if slot < len(frame_paths) else f"slot{slot}"
                axes[row][c].set_title(f"qry · {basename}", fontsize=7)

    if show_rgb_row:
        for c, slot in enumerate(col_slots):
            axes[row][c].imshow(np.clip(rgb_by_slot[slot], 0, 1), aspect="equal")
            _bare_axis(axes[row][c])
        if show_row_labels:
            _add_row_label(axes[row][0], "RGB")
        row += 1

    if show_gt_row:
        for c, slot in enumerate(col_slots):
            img = _overlay_gt(rgb_by_slot[slot], gt_by_slot[slot], valid_by_slot[slot], alpha)
            axes[row][c].imshow(np.clip(img, 0, 1), aspect="equal")
            _bare_axis(axes[row][c])
        if show_row_labels:
            _add_row_label(axes[row][0], "Query + GT" if stack_sessions else "RGB+GT")
        row += 1

    for key, label, preds_by_slot, pred_valid, _mismatch in model_data:
        for c, slot in enumerate(col_slots):
            ax = axes[row][c]
            if slot < len(pred_valid) and not pred_valid[slot]:
                ax.imshow(np.clip(rgb_by_slot[slot], 0, 1), aspect="equal")
                ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, fontsize=10,
                        color="white", ha="center", va="center",
                        bbox=dict(facecolor="black", alpha=0.6, boxstyle="round"))
            else:
                img = _overlay_tp_fp_fn(
                    rgb_by_slot[slot], preds_by_slot[slot], gt_by_slot[slot],
                    valid_by_slot[slot], alpha,
                )
                ax.imshow(np.clip(img, 0, 1), aspect="equal")
            _bare_axis(ax)
        if show_row_labels:
            _add_row_label(axes[row][0], label)
        row += 1

    if gt_boxes:
        # Red boxes around each GT change region, repeated on every
        # GT/RGB/model row of that column (not the stacked reference row,
        # whose frames are different views) so small changes are easy to find.
        first_row = 1 if stack_sessions else 0
        for c, slot in enumerate(col_slots):
            for x0, y0, x1, y1 in _gt_boxes(gt_by_slot[slot], valid_by_slot[slot], gt_box_pad, gt_box_min_area):
                for r in range(first_row, row):
                    axes[r][c].add_patch(mpatches.Rectangle(
                        (x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False,
                        edgecolor="red", linewidth=gt_box_width))

    if show_legend:
        legend_handles = [
            mpatches.Patch(color=TP_COLOR, label="TP"),
            mpatches.Patch(color=FP_COLOR, label="FP"),
            mpatches.Patch(color=FN_COLOR, label="FN"),
        ]
        # Legend anchored in the top-right panel: a figure-level legend makes tight_layout
        # reserve a large blank margin.
        axes[0][-1].legend(
            handles=legend_handles, loc="upper right", fontsize=7,
            framealpha=0.85, borderpad=0.4, handlelength=1.2,
        )
    if show_title:
        fig.suptitle(f"{scene_meta.get('dataset_name', '')} · {scene_dir.name}", fontsize=11)
    plt.tight_layout()
    # Re-apply the gutters after tight_layout, and lower the top margin when a suptitle is
    # shown so it doesn't overlap the column titles.
    top_nudge = 0.03 if show_title else 0.0
    fig.subplots_adjust(hspace=HSPACE, wspace=WSPACE, top=fig.subplotpars.top - top_nudge)
    _fit_grid_height_to_images(fig, axes, img_aspect, HSPACE, arrow_reserve)
    if stack_sessions:
        _add_reference_divider(fig, axes)
    else:
        _add_session_arrows(fig, axes, boundaries, slots)
    return fig


# ===========================================================================
# CLI
# ===========================================================================


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump-root", required=True, type=Path)
    p.add_argument("--dataset", required=True)
    p.add_argument("--scene", default=None, help="Scene folder name (mutually exclusive with --all-scenes).")
    p.add_argument("--all-scenes", action="store_true", help="Render every scene folder under <dump-root>/<dataset>/.")
    p.add_argument("--models", nargs="*", default=None, metavar="key[:Label]",
                    help="Model rows in render order (default: every pred/ subdir, 'ours' forced last).")
    p.add_argument("--frames", default=None, metavar="uniform:K|i,j,k",
                    help="Frame slot selection (default: all frames).")
    p.add_argument("--sessions", choices=["a", "b", "both"], default="both")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--rgb-row", dest="show_rgb_row", action="store_true", default=False,
                    help="Add a plain-RGB row above the RGB+GT row (debug/frame-selection aid; hidden by default).")
    p.add_argument("--no-gt-row", dest="show_gt_row", action="store_false", default=True)
    p.add_argument("--no-row-labels", dest="show_row_labels", action="store_false", default=True,
                    help="Hide the left-side row labels (RGB+GT / model names) — for a figure "
                    "placed right of a labeled leftmost figure in a side-by-side strip.")
    p.add_argument("--show-frame-names", dest="show_frame_names", action="store_true", default=False,
                    help="Show per-column frame-slot/basename titles (debug aid; hidden by default).")
    p.add_argument("--show-legend", dest="show_legend", action="store_true", default=False,
                    help="Show the TP/FP/FN color legend (hidden by default).")
    p.add_argument("--show-title", dest="show_title", action="store_true", default=False,
                    help="Show the dataset/scene figure suptitle (hidden by default).")
    p.add_argument("--session-gap", type=float, default=None, metavar="RATIO",
                    help="Width of the blank column between sessions (V0 | V1), as a "
                    f"fraction of one image column (default {SESSION_GAP_RATIO}); 0 removes it.")
    p.add_argument("--stack-sessions", dest="stack_sessions", action="store_true", default=False,
                    help="Alternate layout for two-session scenes where the reference (V0) "
                    "session has no GT and isn't usefully predicted (e.g. vscd_oscd): columns "
                    "are query-session (V1) frames only, with an extra unoverlaid top row "
                    "showing the reference-session (V0) frames in time order (NOT positionally "
                    "paired with the query column below it -- the two sessions are independently "
                    "sampled traversals). Drops the V0/V1 arrows. Requires exactly two session "
                    "blocks with equal slot counts and --sessions both.")
    p.add_argument("--gt-boxes", dest="gt_boxes", action="store_true", default=False,
                   help="Draw a red box around each GT change region, on every row of that column.")
    p.add_argument("--gt-box-pad", type=int, default=8, help="Box padding in panel pixels (default 8).")
    p.add_argument("--gt-box-min-area", type=int, default=20,
                   help="Ignore GT regions smaller than this many pixels (default 20).")
    p.add_argument("--gt-box-width", type=float, default=2.0, help="Box line width in points (default 2).")
    p.add_argument("--out-suffix", default="", help="Appended to the output file stem, e.g. '__compact'.")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--format", default="png", help="Comma-separated output formats, e.g. png,pdf.")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument(
        "--width", type=int, default=None, metavar="PX",
        help="Resize every panel (RGB/GT/predictions) to this width in pixels "
        "before compositing, overriding the scene's own native aspect ratio. "
        "Must be given together with --height; if the requested "
        "width:height ratio differs from the scene's native one, panels are "
        "deliberately stretched (not letterboxed) -- e.g. to fit a paper's "
        "column width.",
    )
    p.add_argument(
        "--height", type=int, default=None, metavar="PX",
        help="Resize every panel to this height in pixels -- see --width.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if bool(args.scene) == bool(args.all_scenes):
        raise SystemExit("Exactly one of --scene or --all-scenes must be given.")
    if bool(args.width) != bool(args.height):
        raise SystemExit("--width and --height must be given together.")
    out_size_hw = (args.height, args.width) if args.width and args.height else None

    dataset_dir = args.dump_root / args.dataset
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset dir not found: {dataset_dir}")

    if args.all_scenes:
        scene_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    else:
        scene_dirs = [dataset_dir / args.scene]
        if not scene_dirs[0].is_dir():
            raise SystemExit(f"Scene dir not found: {scene_dirs[0]}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    formats = [f.strip() for f in args.format.split(",") if f.strip()]

    for scene_dir in scene_dirs:
        models = resolve_model_order(scene_dir, args.models)
        fig = render_scene(
            scene_dir, models, args.frames, args.sessions, args.alpha,
            args.show_rgb_row, args.show_gt_row,
            show_row_labels=args.show_row_labels,
            show_frame_names=args.show_frame_names,
            show_legend=args.show_legend,
            show_title=args.show_title,
            session_gap=args.session_gap,
            out_size_hw=out_size_hw,
            stack_sessions=args.stack_sessions,
            gt_boxes=args.gt_boxes,
            gt_box_pad=args.gt_box_pad,
            gt_box_min_area=args.gt_box_min_area,
            gt_box_width=args.gt_box_width,
        )
        for fmt in formats:
            out_path = args.out_dir / f"{args.dataset}__{scene_dir.name}{args.out_suffix}.{fmt}"
            fig.savefig(out_path, bbox_inches="tight", dpi=args.dpi)
            print(f"[make_qualitative_figure] wrote {out_path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
