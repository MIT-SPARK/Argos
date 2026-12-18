"""ArgosCDHSSD: Argos-CD-HSSD, three scene states per space rendered along independent trajectories.

A sample is a directed pair a -> b: T query frames are drawn first, and each one's reference
frame is its top-1 match from ``scenes-cd-meta/<scene>/view_match_default_{ij}.npz``, so
ref[i] and qry[i] correspond. Both sessions carry change masks. Optional windowing
(``window_size``/``random_window``) controls how query frames are drawn from long sequences.
Layout: ``<root>/{train,test}/<scene>/scene{k}_frames/`` and
``change_mask_scene{a}_to_scene{b}_frames/``.
"""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from vggt_omega_training.data.datasets.base_dataset import BaseCDDataset
from vggt_omega_training.data.datasets.vscd_dataset import _sample_ids_fixed_count

# ---------------------------------------------------------------------------
# Frame-selection helpers
# ---------------------------------------------------------------------------

# Only 3 scenes per space (unlike VSCD's 5). Both directions of every unordered pair
# are distinct, valid samples here since the query session is always sampled first.
DEFAULT_PAIRS: List[Tuple[int, int]] = [(0, 1), (0, 2), (1, 2)]
ALL_PAIRS: List[Tuple[int, int]] = [(a, b) for a in range(3) for b in range(3) if a != b]
IMG_EXTS = (".jpg", ".jpeg", ".JPG", ".JPEG")

# Fallback window size used only to size __len__ (see "Windowing" below) when
# random_window=True but window_size is unset (the pure "T consecutive frames" mode
# has no explicit window to measure against).
_DEFAULT_RANDOM_WINDOW_SIZE = 32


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


# ---------------------------------------------------------------------------
# ArgosCDHSSD dataset
# ---------------------------------------------------------------------------


class ArgosCDHSSD(BaseCDDataset):
    """Argos-CD-HSSD dataset; one sample per directed pair (or per query window).

    Args:
        data_root: Root with ``train/``, ``test/`` and ``scenes-cd-meta/``.
        split: "train" or "test".
        num_frames_fixed: Frames per session when the sampler gives no ``num_images`` (default 8).
        all_pairs: Use all 6 directed pairs instead of ``DEFAULT_PAIRS`` (3).
        window_size: Split each query sequence into windows of this length (one sample each);
            T frames are spread over each window.
        random_window: Draw one random window per call (or T consecutive frames if no
            ``window_size``); ``__len__`` repeats pairs to cover the sequence length.
        match_metric: "combined" (default, no unmatched frames), "coverage" or "iou".
        include_spaces: Whitelist of scene ids.
        Other keyword arguments go to ``BaseCDDataset``.
    """

    frames_per_sample: int = 16  # class-level default; instance value set in __init__
    is_paired: bool = False

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        num_frames_fixed: int = 8,
        all_pairs: bool = False,
        window_size: Optional[int] = None,
        random_window: bool = False,
        match_metric: str = "combined",
        include_spaces: Optional[Sequence[str]] = None,
        image_resolution: int = 512,
        patch_size: int = 16,
        color_jitter: bool = True,
        horizontal_flip: bool = True,
        random_order_swap: bool = True,
        force_aspect_ratio: Optional[float] = None,
        stretch: bool = False,
        only_center_crop: bool = False,
        lighting_aug: str | None = None,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        if match_metric not in {"combined", "coverage", "iou"}:
            raise ValueError(
                f"match_metric must be 'combined', 'coverage', or 'iou', got {match_metric!r}"
            )
        if window_size is not None and int(window_size) <= 0:
            raise ValueError(f"window_size must be a positive int, got {window_size!r}")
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
        self.meta_dir = self.data_root / "scenes-cd-meta"
        self.num_frames_fixed = int(num_frames_fixed)
        self.pairs = list(DEFAULT_PAIRS if not all_pairs else ALL_PAIRS)
        self.window_size = int(window_size) if window_size is not None else None
        self.random_window = bool(random_window)
        self.match_metric = match_metric
        self.include_spaces = (
            {str(s).strip() for s in include_spaces if str(s).strip()}
            if include_spaces is not None
            else None
        )

        # Each sample has ref + query sessions; expose for batch size calculation.
        self.frames_per_sample = 2 * self.num_frames_fixed

        # Per-(space, pair) view-match npz cache — avoids re-reading the same npz from
        # disk on every load_raw call. Safe inside DataLoader workers (plain dict, CPU).
        self._view_match_cache: Dict[Path, Dict[str, np.ndarray]] = {}

        if not self.split_dir.is_dir():
            raise FileNotFoundError(
                f"Split directory not found: {self.split_dir}\n"
                "Check that the data was extracted correctly."
            )

        self.samples: List[Dict[str, Any]] = self._scan_items()
        if not self.samples:
            raise RuntimeError(
                f"[ArgosCDHSSD] No valid (space, pair) found under: {self.split_dir}\n"
                "Check that data was generated correctly."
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

    def _view_match_path(self, space_dir: Path, a: int, b: int) -> Path:
        space_id = space_dir.name
        first, second = min(a, b), max(a, b)
        return self.meta_dir / space_id / f"view_match_default_{first:02d}{second:02d}.npz"

    def _load_view_match(self, space_dir: Path, a: int, b: int) -> Dict[str, np.ndarray]:
        path = self._view_match_path(space_dir, a, b)
        cached = self._view_match_cache.get(path)
        if cached is not None:
            return cached
        if not path.is_file():
            raise FileNotFoundError(f"View match file not found: {path}")
        suffix = "" if self.match_metric == "combined" else f"_{self.match_metric}"
        keys = [f"idx_i_to_j{suffix}", f"idx_j_to_i{suffix}"]
        with np.load(path) as data:
            missing = [k for k in keys if k not in data]
            if missing:
                raise KeyError(
                    f"[ArgosCDHSSD] View match file {path} is missing key(s) {missing} required by "
                    f"match_metric={self.match_metric!r}. If this is an older npz generated "
                    "before the 'combined' field was added, pass match_metric='coverage' or "
                    "'iou', or regenerate the dataset's view-match npz files."
                )
            cached = {k: data[k] for k in keys}
        self._view_match_cache[path] = cached
        return cached

    def _match_key(self, ref_a: int, query_b: int) -> str:
        # scene `i = min(a,b)`; direction key picks the match table indexed by query_b.
        suffix = "" if self.match_metric == "combined" else f"_{self.match_metric}"
        return f"idx_{'i_to_j' if query_b < ref_a else 'j_to_i'}{suffix}"

    def _matched_query_ids(
        self, space_dir: Path, ref_a: int, query_b: int, qry_ids_all: Sequence[str]
    ) -> List[str]:
        """Keep query frames that have at least one valid reference match (no-op for "combined")."""
        match_data = self._load_view_match(space_dir, ref_a, query_b)
        topk_match = match_data[self._match_key(ref_a, query_b)]
        query_index = [int(fid) for fid in qry_ids_all]
        top1 = topk_match[query_index][:, 0]
        return [fid for fid, idx in zip(qry_ids_all, top1) if idx >= 0]

    def _find_matching_ref_ids(
        self, space_dir: Path, ref_a: int, query_b: int, query_ids: Sequence[str]
    ) -> List[str]:
        """Return, for each query frame id, the top-1 matching reference frame id."""
        match_data = self._load_view_match(space_dir, ref_a, query_b)
        topk_match = match_data[self._match_key(ref_a, query_b)]
        query_index = [int(fid) for fid in query_ids]
        ref_index = topk_match[query_index][:, 0]  # top-1 match
        assert (ref_index >= 0).all(), (
            f"[ArgosCDHSSD] Encountered an unmatched query frame (top-1 == -1) for "
            f"scene{ref_a}<->scene{query_b} in {space_dir.name}; query ids should "
            f"already be pre-filtered by _matched_query_ids in _scan_items."
        )
        return [f"{int(idx):04d}" for idx in ref_index]

    def _scan_items(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for space_dir in self._list_spaces():
            for a, b in self.pairs:
                ref_dir = space_dir / f"scene{a}_frames"
                qry_dir = space_dir / f"scene{b}_frames"
                qry_mask_dir = _mask_dir(space_dir, a, b)
                ref_mask_dir = _mask_dir(space_dir, b, a)

                if not (
                    ref_dir.is_dir()
                    and qry_dir.is_dir()
                    and qry_mask_dir.is_dir()
                    and ref_mask_dir.is_dir()
                    and self._view_match_path(space_dir, a, b).is_file()
                ):
                    continue

                qry_ids_all = _list_frame_ids_strict(qry_dir, b)
                if len(qry_ids_all) == 0:
                    continue

                # Drop query frames with no valid matched reference view at all
                # (top-1 == -1 across the whole top-k row) — see _matched_query_ids.
                qry_ids_all = self._matched_query_ids(space_dir, a, b, qry_ids_all)
                if len(qry_ids_all) == 0:
                    continue

                base_item = {
                    "space": space_dir.name,
                    "space_dir": str(space_dir),
                    "pair": (a, b),
                    "ref_dir": str(ref_dir),
                    "qry_dir": str(qry_dir),
                    "qry_ids_all": qry_ids_all,
                }

                if self.window_size is not None and not self.random_window:
                    # Deterministic windows over the sorted query sequence; keep the
                    # final (possibly short) window rather than dropping it.
                    for start in range(0, len(qry_ids_all), self.window_size):
                        window_ids = qry_ids_all[start : start + self.window_size]
                        items.append({**base_item, "qry_window_ids": window_ids})
                elif self.random_window:
                    # Each call draws a new random window, so repeat the entry to make
                    # __len__ roughly the number of windows in the sequence.
                    effective_window = self.window_size or _DEFAULT_RANDOM_WINDOW_SIZE
                    multiplier = max(1, math.ceil(len(qry_ids_all) / effective_window))
                    items.extend([base_item] * multiplier)
                else:
                    # Whole-sequence pool; per-call sampling handles the remaining
                    # window/random modes inside load_raw.
                    items.append(base_item)
        return items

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

    def _select_query_ids(self, item: Dict[str, Any], T: int) -> List[str]:
        """Select T query frame ids per the window_size/random_window mode."""
        window_ids = item.get("qry_window_ids")

        if window_ids is not None:
            # Deterministic-window item: sample uniformly within this fixed window.
            return _sample_ids_fixed_count(window_ids, T)

        qry_ids_all = item["qry_ids_all"]
        n = len(qry_ids_all)

        if self.window_size is not None and self.random_window:
            # Pick one random window_size-length window, then sample T from it.
            w = min(self.window_size, n)
            start = random.randint(0, n - w) if n > w else 0
            window_ids = qry_ids_all[start : start + w]
            return _sample_ids_fixed_count(window_ids, T)

        if self.random_window:
            # T temporally consecutive query frames at a random start offset.
            span = min(T, n)
            start = random.randint(0, n - span) if n > span else 0
            consecutive = qry_ids_all[start : start + span]
            return _sample_ids_fixed_count(consecutive, T)

        # Neither flag set: exact VSCD-style uniform sampling over the full sequence.
        return _sample_ids_fixed_count(qry_ids_all, T)

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        """Return T reference frames then T query frames (both labeled) for ``index``.

        ``num_images`` from the dynamic sampler overrides T = num_images // 2.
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
                f"[ArgosCDHSSD] num_images must be an even integer >= 2, got {num_images}"
            )
            T = num_images // 2

        qry_ids: List[str] = self._select_query_ids(item, T)
        ref_ids: List[str] = self._find_matching_ref_ids(space_dir, a, b, qry_ids)

        pil_images: List[Image.Image] = []
        np_masks: List[np.ndarray] = []
        np_valids: List[np.ndarray] = []
        frame_paths: List[str] = []

        # --- Reference frames (matched via view-match npz; real masks, all valid) ---
        for fid in ref_ids:
            ref_path = _frame_path(ref_dir, a, fid)
            mask_path = _mask_path(space_dir, b, a, fid)

            pil_images.append(self._load_pil(ref_path))
            mask_arr = self._load_mask_np(mask_path)
            np_masks.append(mask_arr)
            np_valids.append(np.ones(mask_arr.shape, dtype=bool))
            frame_paths.append(str(ref_path))

        # --- Query frames (real masks, all valid) ---
        for fid in qry_ids:
            qry_path = _frame_path(qry_dir, b, fid)
            mask_path = _mask_path(space_dir, a, b, fid)

            pil_images.append(self._load_pil(qry_path))
            mask_arr = self._load_mask_np(mask_path)
            np_masks.append(mask_arr)
            np_valids.append(np.ones(mask_arr.shape, dtype=bool))
            frame_paths.append(str(qry_path))

        return {
            "images": pil_images,  # list[PIL.Image], len 2T
            "masks": np_masks,  # list[np.ndarray (H,W) float32 {0,1}]
            "valid_masks": np_valids,  # list[np.ndarray (H,W) bool]
            "frame_paths": frame_paths,  # list[str], len 2T
            "session_boundaries": [T, T],  # consumed by _finalize for block swap
        }
