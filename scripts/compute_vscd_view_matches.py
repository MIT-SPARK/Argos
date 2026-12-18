#!/usr/bin/env python3
"""Precompute two-way SALAD view-match tables for VSCD at a fixed num_frames_fixed (T).

Paired-image baselines need a reference/query pairing (``match_index``). This samples the same
T + T frames as ``VSCDCD`` and writes ``<out-root>/<space>_<a>to<b>/view_match_salad_T<TT>.npz``
(``v1_ids``, ``v2_ids``, ``idx_1to2``/``idx_2to1`` top-k slot indices and scores). Pass the same
``--all-pairs``/``--drop-query-without-mask``/``--label-both-sessions`` as the dataset config.
Existing files are skipped unless ``--overwrite``.

    python scripts/compute_vscd_view_matches.py --split train --label-both-sessions
    python scripts/compute_vscd_view_matches.py --split train --data-root ./Data/VSCD --num-frames-fixed 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
from tqdm import tqdm

from vggt_omega_training.data.datasets.vscd_dataset import (
    _sample_ids_fixed_count,
    list_match_units,
)
from vggt_omega_training.utils.frame_matching import MatchUnit, match_unit_to_arrays

DEFAULT_DATA_ROOT = str(repo_root / "Data" / "VSCD_new")
SUPPORTED_SPLITS = ("train", "test")


def _subsample_unit(unit: MatchUnit, num_frames_fixed: int) -> MatchUnit:
    """Restrict a full-pool MatchUnit to the T frames VSCDCD.load_raw would sample,
    via the identical helper/args (`_sample_ids_fixed_count`, called the same way at
    `vscd_dataset.py`'s `load_raw`).
    """
    ref_id_to_path = dict(zip(unit.ref_frame_ids, unit.ref_frame_paths))
    qry_id_to_path = dict(zip(unit.qry_frame_ids, unit.qry_frame_paths))

    ref_ids = _sample_ids_fixed_count(unit.ref_frame_ids, num_frames_fixed)
    qry_ids = _sample_ids_fixed_count(unit.qry_frame_ids, num_frames_fixed)

    return MatchUnit(
        key=unit.key,
        ref_frame_ids=ref_ids,
        ref_frame_paths=[ref_id_to_path[fid] for fid in ref_ids],
        qry_frame_ids=qry_ids,
        qry_frame_paths=[qry_id_to_path[fid] for fid in qry_ids],
    )


def process_split(
    split: str,
    data_root: str,
    out_root: Path,
    num_frames_fixed: int,
    all_pairs: bool,
    drop_query_without_mask: bool,
    label_both_sessions: bool,
    method: str,
    k: int,
    salad_image_size: tuple[int, int],
    overwrite: bool,
    limit_scenes: int | None,
) -> None:
    units = list_match_units(
        data_root,
        split,
        all_pairs=all_pairs,
        drop_query_without_mask=drop_query_without_mask,
        label_both_sessions=label_both_sessions,
    )
    if limit_scenes is not None:
        units = units[:limit_scenes]

    print(f"[vscd/{split}] {len(units)} (space, pair) units found under {data_root}")
    for unit in tqdm(units, desc=f"vscd/{split}"):
        out_dir = out_root / unit.key
        out_path = out_dir / f"view_match_salad_T{num_frames_fixed:02d}.npz"
        if out_path.exists() and not overwrite:
            continue

        sampled_unit = _subsample_unit(unit, num_frames_fixed)
        arrays = match_unit_to_arrays(
            sampled_unit, method=method, k=k, salad_image_size=salad_image_size
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            v1_ids=np.array(sampled_unit.ref_frame_ids),
            v2_ids=np.array(sampled_unit.qry_frame_ids),
            idx_1to2=arrays["idx_ref_to_qry"],
            score_1to2=arrays["score_ref_to_qry"],
            idx_2to1=arrays["idx_qry_to_ref"],
            score_2to1=arrays["score_qry_to_ref"],
            scene_name=unit.key,
            method=method,
            num_frames_fixed=num_frames_fixed,
            k=k,
            salad_image_size=np.array(salad_image_size, dtype=np.int64),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-root",
        default=DEFAULT_DATA_ROOT,
        help=f"VSCD data root (defaults to VSCD_new: {DEFAULT_DATA_ROOT}).",
    )
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument(
        "--out-root",
        default=None,
        help="Defaults to <data_root> / 'scenes-cd-meta' (self-contained under the "
        "dataset's own root, matching ArgosCDHSSD's convention).",
    )
    parser.add_argument("--num-frames-fixed", type=int, default=32, help="T, per session.")

    # These three are forwarded straight to list_match_units and MUST match however
    # the target VSCDCD instance is constructed, or VSCDCD.load_raw's v1_ids/v2_ids
    # freshness assert will fire against a stale table.
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="Use ALL_PAIRS (20 directed pairs) instead of VSCDCD's default "
        "DEFAULT_PAIRS (5). Must match VSCDCD(all_pairs=...).",
    )
    _mask_grp = parser.add_mutually_exclusive_group()
    _mask_grp.add_argument(
        "--drop-query-without-mask", dest="drop_query_without_mask", action="store_true"
    )
    _mask_grp.add_argument(
        "--no-drop-query-without-mask", dest="drop_query_without_mask", action="store_false"
    )
    parser.set_defaults(drop_query_without_mask=True)
    parser.add_argument(
        "--label-both-sessions",
        action="store_true",
        help="Mirrors VSCDCD(label_both_sessions=True): only present on VSCD_new "
        "(reverse-direction masks). Changes which (space, pair) items exist and "
        "which reference frame-id pool is sampled from -- must match VSCDCD's "
        "construction. Off by default (matches the classic Data/VSCD release, "
        "which has no reverse masks).",
    )

    parser.add_argument("--method", default="salad", choices=["salad", "rgb32_cosine"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--salad-image-size", type=int, nargs=2, default=[322, 322], metavar=("H", "W")
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--limit-scenes",
        type=int,
        default=None,
        help="Debug: only process the first N (space, pair) units.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root
    out_root = (
        Path(args.out_root) if args.out_root is not None else Path(data_root) / "scenes-cd-meta"
    )

    splits = SUPPORTED_SPLITS if args.split == "all" else [args.split]
    for split in splits:
        process_split(
            split=split,
            data_root=data_root,
            out_root=out_root,
            num_frames_fixed=args.num_frames_fixed,
            all_pairs=args.all_pairs,
            drop_query_without_mask=args.drop_query_without_mask,
            label_both_sessions=args.label_both_sessions,
            method=args.method,
            k=args.k,
            salad_image_size=tuple(args.salad_image_size),
            overwrite=args.overwrite,
            limit_scenes=args.limit_scenes,
        )


if __name__ == "__main__":
    main()
