"""SceneDiff: two videos per scene (reference, query), with change masks for both.

Layout (from ``scripts/process_scenediff_data.py``): ``<data_root>/<scene>/original_video{1,2}/``
and ``original_video{1,2}_masks/``. The benchmark has no train split: ``split="train"`` reads
``splits/test_split.json`` and ``split="test"`` reads ``splits/val_split.json``. Frames are
sampled independently and uniformly per session.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from vggt_omega_training.data.datasets.base_dataset import BaseCDDataset
from vggt_omega_training.data.datasets.vscd_dataset import _sample_ids_fixed_count
from vggt_omega_training.utils.frame_matching import MatchUnit

_SPLIT_TO_JSON = {"train": "test_split.json", "test": "val_split.json"}


def _list_frame_ids(frame_dir: Path) -> List[str]:
    """Return sorted frame-id stems (e.g. '00000') for *.jpg files in *frame_dir*."""
    if not frame_dir.is_dir():
        return []
    return sorted(p.stem for p in frame_dir.glob("*.jpg"))


def list_match_units(
    data_root: str | Path,
    split: str = "train",
    splits_dir: Optional[str | Path] = None,
    include_scenes: Optional[Sequence[str]] = None,
    is_argos_cd_real: bool = False,
) -> List[MatchUnit]:
    """Enumerate every scene's video1/video2 pair for frame matching.

    Mirrors ``SceneDiff._scan_items`` / ``ArgosCDReal._resolve_scene_names`` but
    returns full frame-id/path pools with no ``BaseCDDataset`` instantiation.
    ``is_argos_cd_real=True`` lists scene subdirectories directly (ArgosCDReal has no
    splits json) instead of reading ``val_split.json``/``test_split.json``.
    """
    data_root = Path(data_root)
    include = (
        {str(s).strip() for s in include_scenes if str(s).strip()}
        if include_scenes is not None
        else None
    )

    if is_argos_cd_real:
        scene_names = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    else:
        if split not in _SPLIT_TO_JSON:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        resolved_splits_dir = Path(splits_dir) if splits_dir is not None else data_root.parent / "splits"
        with open(resolved_splits_dir / _SPLIT_TO_JSON[split], "r") as f:
            split_data = json.load(f)
        scene_names = sorted(set(split_data.get("varied", [])) | set(split_data.get("kitchen", [])))
    if include is not None:
        scene_names = [s for s in scene_names if s in include]

    units: List[MatchUnit] = []
    for scene_name in scene_names:
        scene_dir = data_root / scene_name
        v1_dir = scene_dir / "original_video1"
        v2_dir = scene_dir / "original_video2"
        if not (v1_dir.is_dir() and v2_dir.is_dir()):
            continue

        v1_ids = _list_frame_ids(v1_dir)
        v2_ids = _list_frame_ids(v2_dir)
        if not v1_ids or not v2_ids:
            continue

        units.append(
            MatchUnit(
                key=scene_name,
                ref_frame_ids=v1_ids,
                ref_frame_paths=[str(v1_dir / f"{fid}.jpg") for fid in v1_ids],
                qry_frame_ids=v2_ids,
                qry_frame_paths=[str(v2_dir / f"{fid}.jpg") for fid in v2_ids],
            )
        )
    return units


class SceneDiff(BaseCDDataset):
    """SceneDiff dataset; one sample per scene, T reference + T query frames, both labeled.

    Args:
        data_root: The benchmark's ``data`` directory.
        split: "train" (test_split.json scenes) or "test" (val_split.json scenes).
        splits_dir: Directory with the split JSONs (default ``data_root.parent / "splits"``).
        num_frames_fixed: Frames sampled per session (default 8).
        include_scenes: Whitelist of scene names.
        use_view_match, view_match_dir: Add a precomputed SALAD ``match_index`` for paired
            baselines (default dir ``data_root.parent / "scenes-cd-meta"``).
        Other keyword arguments go to ``BaseCDDataset``.
    """

    frames_per_sample: int = 16  # class-level default; instance value set below
    # Non-paired: load_raw honors a dynamic num_images (any even N >= 2),
    # splitting it //2 across the two sessions. See TupleConcatDataset routing.
    is_paired: bool = False
    registry_name: str = "scenediff"  # --dataset value for the view-match precompute script

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        splits_dir: Optional[str | Path] = None,
        num_frames_fixed: int = 8,
        include_scenes: Optional[Sequence[str]] = None,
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
        if split not in _SPLIT_TO_JSON:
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
        self.splits_dir = Path(splits_dir) if splits_dir is not None else self.data_root.parent / "splits"
        self.num_frames_fixed = int(num_frames_fixed)
        self.include_scenes = (
            {str(s).strip() for s in include_scenes if str(s).strip()}
            if include_scenes is not None
            else None
        )
        self.use_view_match = bool(use_view_match)
        self.view_match_dir = (
            Path(view_match_dir) if view_match_dir is not None else self.data_root.parent / "scenes-cd-meta"
        )
        self._view_match_cache: Dict[Path, Dict[str, np.ndarray]] = {}

        self.frames_per_sample = 2 * self.num_frames_fixed

        self.samples: List[Dict[str, Any]] = self._scan_items()
        if not self.samples:
            raise RuntimeError(
                f"[SceneDiff] No valid scenes found under: {self.data_root} "
                f"(split={split!r})"
            )

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def _resolve_scene_names(self) -> List[str]:
        split_json = self.splits_dir / _SPLIT_TO_JSON[self.split]
        with open(split_json, "r") as f:
            data = json.load(f)
        scene_names = sorted(set(data.get("varied", [])) | set(data.get("kitchen", [])))
        if self.include_scenes is not None:
            scene_names = [s for s in scene_names if s in self.include_scenes]
        return scene_names

    def _scan_items(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for scene_name in self._resolve_scene_names():
            scene_dir = self.data_root / scene_name
            v1_dir = scene_dir / "original_video1"
            v2_dir = scene_dir / "original_video2"
            v1_mask_dir = scene_dir / "original_video1_masks"
            v2_mask_dir = scene_dir / "original_video2_masks"

            if not (v1_dir.is_dir() and v2_dir.is_dir() and v1_mask_dir.is_dir() and v2_mask_dir.is_dir()):
                continue

            v1_ids = _list_frame_ids(v1_dir)
            v2_ids = _list_frame_ids(v2_dir)
            if len(v1_ids) == 0 or len(v2_ids) == 0:
                continue

            items.append(
                {
                    "scene_name": scene_name,
                    "scene_dir": str(scene_dir),
                    "video1_ids": v1_ids,
                    "video2_ids": v2_ids,
                }
            )
        return items

    # ------------------------------------------------------------------
    # View match (offline SALAD precompute; see scripts/compute_scenediff_view_matches.py)
    # ------------------------------------------------------------------

    def _view_match_path(self, scene_name: str) -> Path:
        return self.view_match_dir / scene_name / f"view_match_salad_T{self.num_frames_fixed:02d}.npz"

    def _load_view_match(self, scene_name: str) -> Dict[str, np.ndarray]:
        path = self._view_match_path(scene_name)
        cached = self._view_match_cache.get(path)
        if cached is not None:
            return cached
        if not path.is_file():
            raise FileNotFoundError(
                f"[SceneDiff] View match file not found: {path}. Precompute it with:\n"
                f"    python scripts/compute_scenediff_view_matches.py "
                f"--dataset {self.registry_name} "
                f"--split {self.split} --num-frames-fixed {self.num_frames_fixed}"
            )
        with np.load(path) as data:
            cached = {k: data[k] for k in data.files}
        self._view_match_cache[path] = cached
        return cached

    # ------------------------------------------------------------------
    # load_raw
    # ------------------------------------------------------------------

    def _load_pil(self, path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _load_mask_np(self, path: Path) -> np.ndarray:
        """Load a binary change mask from a png file.

        Masks are already exact 0/255 from ``save_mask_frames``; threshold
        at >127 as a safety net (matches VSCDCD's jpg-based loader).
        """
        img = Image.open(path).convert("L")
        arr = np.asarray(img, dtype=np.uint8)
        return (arr > 127).astype(np.float32)

    def _load_session(
        self, frame_dir: Path, mask_dir: Path, frame_ids: List[str]
    ) -> tuple[List[Image.Image], List[np.ndarray], List[np.ndarray], List[str]]:
        pil_images: List[Image.Image] = []
        np_masks: List[np.ndarray] = []
        np_valids: List[np.ndarray] = []
        frame_paths: List[str] = []
        for fid in frame_ids:
            frame_path = frame_dir / f"{fid}.jpg"
            mask_path = mask_dir / f"{fid}.png"
            pil_images.append(self._load_pil(frame_path))
            mask_arr = self._load_mask_np(mask_path)
            np_masks.append(mask_arr)
            np_valids.append(np.ones(mask_arr.shape, dtype=bool))
            frame_paths.append(str(frame_path))
        return pil_images, np_masks, np_valids, frame_paths

    def load_raw(self, index: int, num_images: int | None = None) -> Dict:
        """Return T video1 frames then T video2 frames (both labeled) for ``index``.

        ``num_images`` from the dynamic sampler overrides T = num_images // 2.
        """
        item = self.samples[index]
        scene_dir = Path(item["scene_dir"])
        if num_images is None:
            T = self.num_frames_fixed
        else:
            assert num_images >= 2 and num_images % 2 == 0, (
                f"[SceneDiff] num_images must be an even integer >= 2, got {num_images}"
            )
            T = num_images // 2

        v1_ids = _sample_ids_fixed_count(item["video1_ids"], T)
        v2_ids = _sample_ids_fixed_count(item["video2_ids"], T)

        v1_imgs, v1_masks, v1_valids, v1_paths = self._load_session(
            scene_dir / "original_video1", scene_dir / "original_video1_masks", v1_ids
        )
        v2_imgs, v2_masks, v2_valids, v2_paths = self._load_session(
            scene_dir / "original_video2", scene_dir / "original_video2_masks", v2_ids
        )

        out: Dict[str, Any] = {
            "images": v1_imgs + v2_imgs,
            "masks": v1_masks + v2_masks,
            "valid_masks": v1_valids + v2_valids,
            "frame_paths": v1_paths + v2_paths,
            "session_boundaries": [T, T],
        }

        if self.use_view_match:
            if T != self.num_frames_fixed:
                raise ValueError(
                    f"[SceneDiff] use_view_match=True requires num_images-derived T "
                    f"({T}) to equal num_frames_fixed ({self.num_frames_fixed}) — the "
                    "precomputed view-match table is keyed by num_frames_fixed. Either "
                    "disable dynamic num_images overrides for this dataset, or regenerate "
                    "the table at the desired T with scripts/compute_scenediff_view_matches.py."
                )
            scene_name = item["scene_name"]
            match_data = self._load_view_match(scene_name)
            assert list(match_data["v1_ids"]) == v1_ids, (
                f"[SceneDiff] view-match table's v1_ids for scene {scene_name!r} don't match "
                "the sampled ids — the table is stale; regenerate it with "
                "scripts/compute_scenediff_view_matches.py."
            )
            assert list(match_data["v2_ids"]) == v2_ids, (
                f"[SceneDiff] view-match table's v2_ids for scene {scene_name!r} don't match "
                "the sampled ids — the table is stale; regenerate it with "
                "scripts/compute_scenediff_view_matches.py."
            )
            match_index = np.empty(2 * T, dtype=np.int64)
            match_index[:T] = T + match_data["idx_1to2"][:, 0]  # slot i (v1) <- best v2 slot
            match_index[T:] = match_data["idx_2to1"][:, 0]      # slot T+j (v2) <- best v1 slot
            out["match_index"] = match_index

        return out

