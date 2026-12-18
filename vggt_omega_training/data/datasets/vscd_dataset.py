"""VSCDCD: VSCD video change-detection dataset (directed scene pairs a -> b within a space).

Each sample has T reference frames followed by T query frames (``session_boundaries = [T, T]``).
The classic ``Data/VSCD`` release labels only the query session; ``Data/VSCD_new`` also has the
reverse masks (``label_both_sessions``). Frame-selection helpers are copied from the VSCD
baseline so both pick the same frames. Raw ``.mp4`` releases need
``scripts/extract_vscd_frames.py`` first.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from vggt_omega_training.data.datasets.base_dataset import BaseCDDataset
from vggt_omega_training.utils.frame_matching import MatchUnit

# ---------------------------------------------------------------------------
# VSCD stratification table (test split): video length / graphic level / object changes.
# ---------------------------------------------------------------------------

STRATIFICATION_CSV = (
    Path(__file__).parent / "indices" / "VSCD" / "vscd_stratification.csv"
)
STRATIFICATION_KEYS = {
    "video_length": "video length",
    "graphic_level": "graphic level",
    "object_changes": "object changes",
}
STRATIFICATION_LEVELS = {"low", "mid", "high"}
_PAIR_RE = re.compile(r"^\s*(\d+)\s*-+>\s*(\d+)\s*$")


@lru_cache(maxsize=1)
def _load_stratification() -> Dict[Tuple[str, Tuple[int, int]], Dict[str, str]]:
    """Parse the VSCD stratification CSV into ``{(space, (a,b)): {key: level}}``.

    ``dataset name`` is only populated on the first row of each space in the
    sheet, so it must be forward-filled. Level cells carry Korean glosses in
    parentheses (e.g. ``"low (30초 미만)"``); only the leading token is kept.
    Cached module-wide (parsed once per process; safe in DataLoader workers).
    """
    table: Dict[Tuple[str, Tuple[int, int]], Dict[str, str]] = {}
    current_space: Optional[str] = None
    with open(STRATIFICATION_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = (row.get("dataset name") or "").strip()
            if name:
                current_space = name
            if current_space is None:
                continue
            match = _PAIR_RE.match(row.get("video number") or "")
            if not match:
                continue
            pair = (int(match.group(1)), int(match.group(2)))
            entry = {}
            for attr, csv_col in STRATIFICATION_KEYS.items():
                cell = (row.get(csv_col) or "").strip()
                entry[attr] = cell.split()[0].strip().lower() if cell else ""
            table[(current_space, pair)] = entry
    return table

# ---------------------------------------------------------------------------
# Frame-selection helpers — copied verbatim from cd_baselines/VSCD/dataset/dataset.py
# ---------------------------------------------------------------------------

DEFAULT_PAIRS: List[Tuple[int, int]] = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
ALL_PAIRS = [(a, b) for a in range(5) for b in range(5) if a != b]
IMG_EXTS = (".jpg", ".jpeg", ".JPG", ".JPEG")


def _is_image(path: str) -> bool:
    return path.rsplit(".", 1)[-1].lower() in {"jpg", "jpeg"}


def _frame_regex(scene_idx: int) -> re.Pattern:
    return re.compile(rf"^scene{scene_idx}_(\d{{4}})\.jpg$", re.IGNORECASE)


def _list_frame_ids_strict(scene_dir: Path, scene_idx: int) -> List[str]:
    """Return sorted four-digit frame IDs for files named scene{idx}_{####}.jpg."""
    if not scene_dir.is_dir():
        return []

    pattern = _frame_regex(scene_idx)
    frame_ids: List[str] = []

    for path in scene_dir.iterdir():
        if not path.is_file() or not _is_image(str(path)):
            continue
        match = pattern.match(path.name)
        if match is not None:
            frame_ids.append(match.group(1))

    frame_ids.sort(key=lambda x: int(x))
    return frame_ids


def _frame_path(scene_dir: Path, scene_idx: int, frame_id: str) -> Path:
    return scene_dir / f"scene{scene_idx}_{str(frame_id).zfill(4)}.jpg"


def _mask_dir(space_dir: Path, a: int, b: int) -> Path:
    return space_dir / f"change_mask_scene{a}_to_scene{b}_frames"


def _mask_path(space_dir: Path, a: int, b: int, frame_id: str) -> Path:
    return (
        _mask_dir(space_dir, a, b)
        / f"change_mask_scene{a}_to_scene{b}_{str(frame_id).zfill(4)}.jpg"
    )


def _sample_ids_fixed_count(frame_ids: Sequence[str], num_frames: int) -> List[str]:
    """Uniformly sample exactly *num_frames* IDs (repeated if shorter)."""
    import torch

    ids = list(frame_ids)
    length = len(ids)
    num_frames = int(num_frames)

    if length == 0 or num_frames <= 0:
        return []
    if length == 1:
        return [ids[0]] * num_frames

    indices = torch.linspace(0, length - 1, steps=num_frames).round().long().tolist()
    indices = [max(0, min(length - 1, i)) for i in indices]
    return [ids[i] for i in indices]


# ---------------------------------------------------------------------------
# Mask regex (different naming convention from frame files)
# ---------------------------------------------------------------------------


def _mask_frame_regex(a: int, b: int) -> re.Pattern:
    return re.compile(
        rf"^change_mask_scene{a}_to_scene{b}_(\d{{4}})\.jpg$", re.IGNORECASE
    )


def _list_mask_frame_ids(mask_dir: Path, a: int, b: int) -> List[str]:
    """Return sorted four-digit frame IDs for mask files."""
    if not mask_dir.is_dir():
        return []
    pattern = _mask_frame_regex(a, b)
    frame_ids: List[str] = []
    for path in mask_dir.iterdir():
        if not path.is_file() or not _is_image(str(path)):
            continue
        match = pattern.match(path.name)
        if match is not None:
            frame_ids.append(match.group(1))
    frame_ids.sort(key=lambda x: int(x))
    return frame_ids


# ---------------------------------------------------------------------------
# Frame-matching support (scripts/compute_vscd_view_matches.py)
# ---------------------------------------------------------------------------


def list_match_units(
    data_root: str | Path,
    split: str = "train",
    all_pairs: bool = False,
    include_spaces: Optional[Sequence[str]] = None,
    drop_query_without_mask: bool = True,
    label_both_sessions: bool = False,
) -> List[MatchUnit]:
    """List every (space, directed pair) with its full frame-id/path pools, for frame matching.

    Uses the same filtering as ``VSCDCD._scan_items`` (including ``label_both_sessions``), so
    precomputed match tables line up with what ``load_raw`` samples.
    """
    split_dir = Path(data_root) / split
    include = (
        {str(s).strip() for s in include_spaces if str(s).strip()}
        if include_spaces is not None
        else None
    )
    pairs = ALL_PAIRS if all_pairs else DEFAULT_PAIRS

    space_dirs = [p for p in split_dir.iterdir() if p.is_dir()]
    if include is not None:
        space_dirs = [p for p in space_dirs if p.name in include]
    space_dirs.sort(key=lambda p: p.name)

    units: List[MatchUnit] = []
    for space_dir in space_dirs:
        for a, b in pairs:
            ref_dir = space_dir / f"scene{a}_frames"
            qry_dir = space_dir / f"scene{b}_frames"
            m_dir = _mask_dir(space_dir, a, b)
            if not (ref_dir.is_dir() and qry_dir.is_dir() and m_dir.is_dir()):
                continue

            if label_both_sessions and not _mask_dir(space_dir, b, a).is_dir():
                continue

            ref_ids_all = _list_frame_ids_strict(ref_dir, a)
            qry_ids_all = _list_frame_ids_strict(qry_dir, b)
            if drop_query_without_mask:
                mask_ids = set(_list_mask_frame_ids(m_dir, a, b))
                qry_ids = [fid for fid in qry_ids_all if fid in mask_ids]
            else:
                qry_ids = qry_ids_all
            if label_both_sessions and drop_query_without_mask:
                rev_mask_ids = set(_list_mask_frame_ids(_mask_dir(space_dir, b, a), b, a))
                ref_ids = [fid for fid in ref_ids_all if fid in rev_mask_ids]
            else:
                ref_ids = ref_ids_all

            if not ref_ids or not qry_ids:
                continue

            units.append(
                MatchUnit(
                    key=f"{space_dir.name}_{a}to{b}",
                    ref_frame_ids=ref_ids,
                    ref_frame_paths=[str(_frame_path(ref_dir, a, fid)) for fid in ref_ids],
                    qry_frame_ids=qry_ids,
                    qry_frame_paths=[str(_frame_path(qry_dir, b, fid)) for fid in qry_ids],
                )
            )
    return units


# ---------------------------------------------------------------------------
# VSCDCD dataset
# ---------------------------------------------------------------------------


class VSCDCD(BaseCDDataset):
    """VSCD change-detection dataset; one sample per directed scene pair (a, b).

    Args:
        data_root: Extracted VSCD root (contains ``train/`` and ``test/``).
        split: "train" or "test".
        num_frames_fixed: Frames sampled per session (default 8, so N = 16).
        pairs: Directed pairs (default ``DEFAULT_PAIRS``: (0,1), (1,2), (2,3), (3,4), (4,0)).
        drop_query_without_mask: Skip query frames without a mask file (default True).
        label_both_sessions: Load the reverse masks for the reference session (VSCD_new only);
            pairs without them are dropped.
        include_spaces, include_pairs: Whitelists of space names or exact (space, a, b) triples.
        video_length, graphic_level, object_changes: At most one stratification filter
            ("low"/"mid"/"high"), test split and default pairs only.
        use_view_match, view_match_dir: Add a precomputed SALAD ``match_index`` (2T,) for
            paired-image baselines; the table must be built with the same pair/mask settings
            (``scripts/compute_vscd_view_matches.py``). Default dir: ``data_root/scenes-cd-meta``.
        Other keyword arguments go to ``BaseCDDataset``.
    """

    # Frames per sample (2 * num_frames_fixed); set in __init__.
    frames_per_sample: int = 16  # class-level default; instance value set below
    # Video dataset: load_raw accepts any even num_images (T = num_images // 2 per session).
    is_paired: bool = False

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        num_frames_fixed: int = 8,
        all_pairs: bool = False,
        drop_query_without_mask: bool = True,
        label_both_sessions: bool = False,
        include_spaces: Optional[Sequence[str]] = None,
        include_pairs: Optional[Sequence[Tuple[str, int, int]]] = None,
        video_length: Optional[str] = None,
        graphic_level: Optional[str] = None,
        object_changes: Optional[str] = None,
        image_resolution: int = 512,
        patch_size: int = 16,
        color_jitter: bool = True,
        horizontal_flip: bool = True,
        random_order_swap: bool = True,
        force_aspect_ratio: Optional[float] = None,
        stretch: bool = False,
        only_center_crop: bool = False,
        lighting_aug: str | None = None,
        use_view_match: bool = False,
        view_match_dir: Optional[str | Path] = None,
    ) -> None:
        if split not in {"train", "test"}:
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
        self.split_dir = self.data_root / split
        self.num_frames_fixed = int(num_frames_fixed)
        self.use_view_match = bool(use_view_match)
        self.view_match_dir = (
            Path(view_match_dir) if view_match_dir is not None
            else self.data_root / "scenes-cd-meta"
        )
        self._view_match_cache: Dict[Path, Dict[str, np.ndarray]] = {}
        self.pairs = list(DEFAULT_PAIRS if not all_pairs else ALL_PAIRS)
        self.drop_query_without_mask = bool(drop_query_without_mask)
        self.label_both_sessions = bool(label_both_sessions)
        self.include_spaces = (
            {str(s).strip() for s in include_spaces if str(s).strip()}
            if include_spaces is not None
            else None
        )
        self.include_pairs = (
            {(str(s), int(a), int(b)) for (s, a, b) in include_pairs}
            if include_pairs is not None
            else None
        )

        # --- Stratification filter (video_length / graphic_level / object_changes) ---
        strat_filters = {
            "video_length": video_length,
            "graphic_level": graphic_level,
            "object_changes": object_changes,
        }
        active = {k: v for k, v in strat_filters.items() if v is not None}
        if len(active) > 1:
            raise ValueError(
                "VSCDCD stratification filters are mutually exclusive; got "
                f"multiple set: {active!r}"
            )
        self.stratification: Optional[Tuple[str, str]] = None
        if active:
            (attr, level), = active.items()
            level = str(level).strip().lower()
            if level not in STRATIFICATION_LEVELS:
                raise ValueError(
                    f"{attr}={level!r} invalid; must be one of {sorted(STRATIFICATION_LEVELS)}"
                )
            if attr == "graphic_level" and level == "low":
                raise ValueError(
                    "graphic_level='low' has no matching rows in the VSCD "
                    "stratification CSV (only 'mid'/'high' occur)."
                )
            if split != "test":
                raise ValueError(
                    f"Stratification filter {attr}={level!r} requires split='test' "
                    f"(the CSV only annotates the test split), got split={split!r}."
                )
            if all_pairs:
                raise ValueError(
                    f"Stratification filter {attr}={level!r} requires all_pairs=False "
                    "(the CSV only annotates the 5 DEFAULT_PAIRS)."
                )
            self.stratification = (attr, level)

        # Each sample has ref + query sessions; expose for batch size calculation.
        self.frames_per_sample = 2 * self.num_frames_fixed

        if not self.split_dir.is_dir():
            raise FileNotFoundError(
                f"Split directory not found: {self.split_dir}\n"
                "Run extract_vscd_frames.py first."
            )

        self.samples: List[Dict[str, Any]] = self._scan_items()
        if not self.samples:
            strat_msg = (
                f" with stratification filter {self.stratification!r}"
                if self.stratification is not None
                else ""
            )
            raise RuntimeError(
                f"[VSCDCD] No valid (space, pair) found under: {self.split_dir}{strat_msg}\n"
                "Check that frames have been extracted with extract_vscd_frames.py."
            )

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def _list_spaces(self) -> List[Path]:
        spaces = [p for p in self.split_dir.iterdir() if p.is_dir()]
        if self.include_spaces is not None:
            spaces = [p for p in spaces if p.name in self.include_spaces]
        spaces.sort(key=lambda p: p.name)
        return spaces

    def _ids_with_masks(
        self, space_dir: Path, src: int, dst: int, ids_all: Sequence[str]
    ) -> List[str]:
        """Filter frame IDs to those with a corresponding ``src -> dst`` mask file."""
        if not self.drop_query_without_mask:
            return list(ids_all)
        mask_ids = set(_list_mask_frame_ids(_mask_dir(space_dir, src, dst), src, dst))
        return [fid for fid in ids_all if fid in mask_ids]

    def _scan_items(self) -> List[Dict[str, Any]]:
        strat_table = _load_stratification() if self.stratification is not None else None
        items: List[Dict[str, Any]] = []
        num_dropped_no_reverse = 0
        dropped_examples: List[Tuple[str, Tuple[int, int]]] = []
        for space_dir in self._list_spaces():
            for a, b in self.pairs:
                if self.include_pairs is not None and (space_dir.name, a, b) not in self.include_pairs:
                    continue
                if strat_table is not None:
                    attr, level = self.stratification
                    entry = strat_table.get((space_dir.name, (a, b)))
                    if entry is None or entry.get(attr) != level:
                        continue

                ref_dir = space_dir / f"scene{a}_frames"
                qry_dir = space_dir / f"scene{b}_frames"
                m_dir = _mask_dir(space_dir, a, b)

                if not (ref_dir.is_dir() and qry_dir.is_dir() and m_dir.is_dir()):
                    continue

                if self.label_both_sessions and not _mask_dir(space_dir, b, a).is_dir():
                    num_dropped_no_reverse += 1
                    if len(dropped_examples) < 5:
                        dropped_examples.append((space_dir.name, (a, b)))
                    continue

                ref_ids_all = _list_frame_ids_strict(ref_dir, a)
                qry_ids_all = _list_frame_ids_strict(qry_dir, b)
                qry_ids_for_sampling = self._ids_with_masks(space_dir, a, b, qry_ids_all)
                ref_ids_for_sampling = (
                    self._ids_with_masks(space_dir, b, a, ref_ids_all)
                    if self.label_both_sessions
                    else ref_ids_all
                )

                if len(ref_ids_for_sampling) == 0 or len(qry_ids_for_sampling) == 0:
                    continue

                items.append(
                    {
                        "space": space_dir.name,
                        "space_dir": str(space_dir),
                        "pair": (a, b),
                        "ref_dir": str(ref_dir),
                        "qry_dir": str(qry_dir),
                        # Full frame-id pools; load_raw samples T = num_images // 2
                        # (or self.num_frames_fixed when num_images is None) from
                        # these at call time, so the same item supports any N.
                        "ref_ids_all": ref_ids_for_sampling,
                        "qry_ids_all": qry_ids_for_sampling,
                    }
                )

        if self.label_both_sessions and num_dropped_no_reverse > 0:
            print(
                f"[VSCDCD] label_both_sessions=True: skipped {num_dropped_no_reverse} "
                f"(space, pair) item(s) missing the reverse mask directory, "
                f"e.g. {dropped_examples}"
            )

        return items

    # ------------------------------------------------------------------
    # View match (offline SALAD precompute; see scripts/compute_vscd_view_matches.py)
    # ------------------------------------------------------------------

    def _view_match_key(self, item: Dict[str, Any]) -> str:
        """Matches `list_match_units`'s `unit.key` format exactly -- VSCD's "scene
        identity" is a (space, directed pair), not just a space (unlike SceneDiff)."""
        a, b = item["pair"]
        return f"{item['space']}_{a}to{b}"

    def _view_match_path(self, unit_key: str) -> Path:
        return self.view_match_dir / unit_key / f"view_match_salad_T{self.num_frames_fixed:02d}.npz"

    def _load_view_match(self, unit_key: str) -> Dict[str, np.ndarray]:
        path = self._view_match_path(unit_key)
        cached = self._view_match_cache.get(path)
        if cached is not None:
            return cached
        if not path.is_file():
            raise FileNotFoundError(
                f"[VSCDCD] View match file not found: {path}. Precompute it with:\n"
                f"    python scripts/compute_vscd_view_matches.py "
                f"--data-root {self.data_root} --split {self.split} "
                f"--num-frames-fixed {self.num_frames_fixed}\n"
                f"(also pass --label-both-sessions / --all-pairs / "
                f"--no-drop-query-without-mask to match however this VSCDCD instance "
                f"was constructed)."
            )
        with np.load(path) as data:
            cached = {k: data[k] for k in data.files}
        self._view_match_cache[path] = cached
        return cached

    # ------------------------------------------------------------------
    # load_raw
    # ------------------------------------------------------------------

    def _load_pil(self, path: Path) -> Image.Image:
        """Load an RGB frame as a PIL image."""
        return Image.open(path).convert("RGB")

    def _load_mask_np(
        self, path: Path, shape_hw: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """Load a binary change mask from a jpg file.

        The mask is stored as a jpeg (possibly greyscale-saved-as-RGB).
        Threshold at >127 to avoid jpeg ringing producing false positives.

        Returns float32 {0, 1} array of shape (H, W).
        """
        img = Image.open(path).convert("L")
        arr = np.asarray(img, dtype=np.uint8)
        return (arr > 127).astype(np.float32)

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        """Return T reference frames then T query frames for sample ``index``.

        ``num_images`` (from the dynamic sampler) overrides T = num_images // 2; must be even.
        Reference masks are invalid unless ``label_both_sessions``.
        """
        item = self.samples[index]
        a, b = item["pair"]
        space_dir = Path(item["space_dir"])
        ref_dir = Path(item["ref_dir"])
        qry_dir = Path(item["qry_dir"])
        if num_images is None:
            T = self.num_frames_fixed
        else:
            assert num_images >= 2 and num_images % 2 == 0, (
                f"[VSCDCD] num_images must be an even integer >= 2, got {num_images}"
            )
            T = num_images // 2
        ref_ids: List[str] = _sample_ids_fixed_count(item["ref_ids_all"], T)
        qry_ids: List[str] = _sample_ids_fixed_count(item["qry_ids_all"], T)

        pil_images: List[Image.Image] = []
        np_masks: List[np.ndarray] = []
        np_valids: List[np.ndarray] = []
        frame_paths: List[str] = []

        # --- Reference frames ---
        if self.label_both_sessions:
            # Reverse-direction mask, aligned to the reference frames (VSCD_new only).
            for fid in ref_ids:
                path = _frame_path(ref_dir, a, fid)
                mask_path = _mask_path(space_dir, b, a, fid)

                pil_images.append(self._load_pil(path))
                mask_arr = self._load_mask_np(mask_path)
                np_masks.append(mask_arr)
                np_valids.append(np.ones(mask_arr.shape, dtype=bool))
                frame_paths.append(str(path))
        else:
            first_ref_path = _frame_path(ref_dir, a, ref_ids[0])
            ref_img0 = self._load_pil(first_ref_path)
            W0, H0 = ref_img0.size
            zeros = np.zeros((H0, W0), dtype=np.float32)
            no_valid = np.zeros((H0, W0), dtype=bool)

            for fid in ref_ids:
                path = _frame_path(ref_dir, a, fid)
                pil_images.append(self._load_pil(path))
                np_masks.append(zeros)
                np_valids.append(no_valid)
                frame_paths.append(str(path))

        # --- Query frames (binary change masks, all valid) ---
        for fid in qry_ids:
            qry_path = _frame_path(qry_dir, b, fid)
            mask_path = _mask_path(space_dir, a, b, fid)

            pil_images.append(self._load_pil(qry_path))
            mask_arr = self._load_mask_np(mask_path)
            np_masks.append(mask_arr)
            np_valids.append(np.ones(mask_arr.shape, dtype=bool))
            frame_paths.append(str(qry_path))

        out: Dict[str, Any] = {
            "images": pil_images,  # list[PIL.Image], len 2T
            "masks": np_masks,  # list[np.ndarray (H,W) float32 {0,1}]
            "valid_masks": np_valids,  # list[np.ndarray (H,W) bool]
            "frame_paths": frame_paths,  # list[str], len 2T
            "session_boundaries": [T, T],  # consumed by _finalize for block swap
        }

        if self.use_view_match:
            if T != self.num_frames_fixed:
                raise ValueError(
                    f"[VSCDCD] use_view_match=True requires num_images-derived T "
                    f"({T}) to equal num_frames_fixed ({self.num_frames_fixed}) — "
                    "the precomputed view-match table is keyed by num_frames_fixed. "
                    "Either disable dynamic num_images overrides for this dataset, "
                    "or regenerate the table at the desired T with "
                    "scripts/compute_vscd_view_matches.py."
                )
            unit_key = self._view_match_key(item)
            match_data = self._load_view_match(unit_key)
            assert list(match_data["v1_ids"]) == ref_ids, (
                f"[VSCDCD] view-match table's v1_ids for {unit_key!r} don't match "
                "the sampled reference ids — the table is stale; regenerate it with "
                "scripts/compute_vscd_view_matches.py (check all_pairs/"
                "drop_query_without_mask/label_both_sessions match this instance)."
            )
            assert list(match_data["v2_ids"]) == qry_ids, (
                f"[VSCDCD] view-match table's v2_ids for {unit_key!r} don't match "
                "the sampled query ids — the table is stale; regenerate it with "
                "scripts/compute_vscd_view_matches.py."
            )
            match_index = np.empty(2 * T, dtype=np.int64)
            match_index[:T] = T + match_data["idx_1to2"][:, 0]  # slot i (ref) <- best qry slot
            match_index[T:] = match_data["idx_2to1"][:, 0]      # slot T+j (qry) <- best ref slot
            out["match_index"] = match_index

        return out
