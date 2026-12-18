#!/usr/bin/env python3
"""Extract VSCD mp4 videos (scenes and change masks) into the jpg frame folders ``VSCDCD`` reads.

Skips videos whose output folder is already complete; stops without deleting anything if the
disk fills up. Mask videos are ``change_mask_sceneA_to_sceneB.mp4`` (original VSCD release) or
``appear_mask_sceneA_to_sceneB.mp4`` (two-way release); both extract to
``change_mask_sceneA_to_sceneB_frames/``.

    # Original VSCD benchmark (Data/VSCD)
    python scripts/extract_vscd_frames.py --data-root Data/VSCD --split both
    # Two-way release (Data/VSCD_new), as used by the label_both_sessions configs
    python scripts/extract_vscd_frames.py --data-root Data/VSCD_new --split both --max-dim 512 --both-directions
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple
from tqdm import tqdm 

import cv2
import numpy as np

# The 5 directed pairs used by the VSCD benchmark protocol (copied verbatim from
# cd_baselines/VSCD/dataset/dataset.py).
DEFAULT_PAIRS: List[Tuple[int, int]] = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
ALL_PAIRS = [(a, b) for a in range(5) for b in range(5) if a != b]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resize_frame(
    frame: np.ndarray,
    max_dim: Optional[int],
) -> np.ndarray:
    """Resize *frame* so that its longest side is at most *max_dim*.

    Preserves aspect ratio; no-op if frame already fits or max_dim is None.
    """
    if max_dim is None:
        return frame
    h, w = frame.shape[:2]
    longer = max(h, w)
    if longer <= max_dim:
        return frame
    scale = max_dim / longer
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _count_existing_frames(out_dir: Path, prefix: str) -> int:
    """Count jpg files matching ``prefix_####.jpg`` in *out_dir*."""
    if not out_dir.is_dir():
        return 0
    return sum(
        1
        for f in out_dir.iterdir()
        if f.is_file()
        and f.suffix.lower() == ".jpg"
        and f.stem.startswith(prefix + "_")
    )


def _extract_video(
    video_path: Path,
    out_dir: Path,
    prefix: str,
    max_dim: Optional[int],
    quality: int,
    dry_run: bool,
) -> int:
    """Extract all frames of *video_path* to *out_dir* as ``prefix_{####}.jpg``.

    Returns the number of frames written (0 if skipped).
    Raises ``IOError`` if disk is full.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [WARN] Cannot open {video_path.name} — skipping.", file=sys.stderr)
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Idempotency: skip if output dir already has all expected frames.
    existing = _count_existing_frames(out_dir, prefix)
    if existing == total:
        print(f"  [SKIP] {out_dir.name}  ({total} frames already extracted)")
        return 0
    if existing > 0 and existing != total:
        print(
            f"  [WARN] {out_dir.name}: {existing}/{total} frames found — "
            "re-extracting all."
        )

    if dry_run:
        print(f"  [DRY ] {video_path.name} → {out_dir.name}  ({total} frames)")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    written = 0
    frame_idx = 0
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = _resize_frame(frame, max_dim)
        out_path = out_dir / f"{prefix}_{frame_idx:04d}.jpg"
        try:
            cv2.imwrite(str(out_path), frame, encode_params)
        except OSError as exc:
            cap.release()
            print(
                f"\n[ERROR] Disk full or write error after {written} frames: {exc}\n"
                "Stopping. Free up disk space and re-run — the script is idempotent.\n"
                "DO NOT delete dataset files to free space; ask the user to clean up.",
                file=sys.stderr,
            )
            sys.exit(1)
        written += 1
        frame_idx += 1

    cap.release()
    return written


# ---------------------------------------------------------------------------
# Per-space extraction
# ---------------------------------------------------------------------------


def _extract_space(
    space_dir: Path,
    max_dim: Optional[int],
    quality: int,
    dry_run: bool,
    all_pairs: bool = False,
    both_directions: bool = False,
) -> None:
    """Extract all relevant videos under a single space directory."""
    print(f"\n=== {space_dir.name} ===")

    # 1. Scene videos (5 per space: scene0.mp4 … scene4.mp4)
    for idx in range(5):
        video_path = space_dir / f"scene{idx}.mp4"
        if not video_path.is_file():
            print(f"  [WARN] Missing {video_path.name} — skipping.", file=sys.stderr)
            continue
        out_dir = space_dir / f"scene{idx}_frames"
        prefix = f"scene{idx}"
        n = _extract_video(video_path, out_dir, prefix, max_dim, quality, dry_run)
        if n:
            print(f"  [OK]   {video_path.name} → {out_dir.name}  ({n} frames)")

    # 2. Mask videos: the 5 benchmark pairs, plus their reverses with both_directions.
    if all_pairs:
        pairs = ALL_PAIRS
    elif both_directions:
        pairs = DEFAULT_PAIRS + [(b, a) for a, b in DEFAULT_PAIRS]
    else:
        pairs = DEFAULT_PAIRS
    for a, b in pairs:
        mask_stem = f"change_mask_scene{a}_to_scene{b}"
        video_path = space_dir / f"{mask_stem}.mp4"
        if not video_path.is_file():
            video_path = space_dir / f"appear_mask_scene{a}_to_scene{b}.mp4"
        if not video_path.is_file():
            print(f"  [WARN] Missing {mask_stem}.mp4 — skipping.", file=sys.stderr)
            continue
        out_dir = space_dir / f"{mask_stem}_frames"
        prefix = mask_stem
        n = _extract_video(video_path, out_dir, prefix, max_dim, quality, dry_run)
        if n:
            print(f"  [OK]   {video_path.name} → {out_dir.name}  ({n} frames)")

        # Sanity check: query frame count vs mask frame count.
        # (Only possible after extraction; warn but don't abort — the loader
        #  handles mismatches via drop_query_without_mask.)
        if not dry_run:
            qry_dir = space_dir / f"scene{b}_frames"
            mask_dir = space_dir / f"{mask_stem}_frames"
            qry_n = _count_existing_frames(qry_dir, f"scene{b}")
            mask_n = _count_existing_frames(mask_dir, mask_stem)
            if qry_n != mask_n:
                print(
                    f"  [INFO] {mask_stem}: query={qry_n} frames, "
                    f"mask={mask_n} frames — mismatch handled by loader "
                    "(drop_query_without_mask=True)."
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Extract VSCD mp4 videos to jpg frame directories.\n\n"
            "Default --max-dim 1024 saves ~70 GB total vs ~200 GB native (1920×1080).\n"
            "Still well above the model's 512-px input resolution."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--data-root",
        required=True,
        help="Root of the VSCD dataset (parent of train/ and test/).",
    )
    p.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="both",
        help="Which split to extract. Default: both.",
    )
    p.add_argument(
        "--max-dim",
        type=int,
        default=1024,
        help=(
            "Resize so the longest side is at most this many pixels. "
            "Default 1024 (saves ~3× disk vs native 1920×1080). "
            "Pass 0 or a very large number to keep native resolution "
            "(warning: ~200 GB for the full dataset)."
        ),
    )
    p.add_argument(
        "--quality",
        type=int,
        default=85,
        help="JPEG quality (1–100). Default 85.",
    )
    p.add_argument(
        "--space",
        nargs="+",
        default=None,
        help=(
            "Process only these space names (substring match). "
            "Useful for testing on a single space, e.g. --space test_BedroomScene18."
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be extracted without writing anything.",
    )
    p.add_argument(
        "--all-pairs",
        action="store_true",
        help=(
            "Extract all 20 directed mask pairs (sceneA → sceneB for A≠B). "
            "Default: only the 5 benchmark pairs."
        ),
    )
    p.add_argument(
        "--both-directions",
        action="store_true",
        help=(
            "Also extract the reverse of each benchmark pair (sceneB → sceneA), which the "
            "two-way VSCD release ships for label_both_sessions."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    data_root = Path(args.data_root)
    max_dim = args.max_dim if args.max_dim and args.max_dim > 0 else None

    if not data_root.is_dir():
        print(f"[ERROR] data_root not found: {data_root}", file=sys.stderr)
        sys.exit(1)

    splits = ["train", "test"] if args.split == "both" else [args.split]

    for split in splits:
        split_dir = data_root / split
        if not split_dir.is_dir():
            print(f"[WARN] {split_dir} does not exist — skipping.", file=sys.stderr)
            continue

        spaces = sorted(split_dir.iterdir())
        spaces = [s for s in spaces if s.is_dir()]
        if args.space:
            spaces = [s for s in spaces if any(pat in s.name for pat in args.space)]
        print(
            f"\n{'[DRY RUN] ' if args.dry_run else ''}"
            f"Split: {split}  |  {len(spaces)} space(s)  |  "
            f"max_dim={max_dim or 'native'}  |  quality={args.quality}"
        )

        for space_dir in tqdm(spaces, desc=f"Processing {split} spaces"):
            _extract_space(space_dir, max_dim, args.quality, args.dry_run, args.all_pairs, args.both_directions)

    print("\n[DONE]")


if __name__ == "__main__":
    main()
