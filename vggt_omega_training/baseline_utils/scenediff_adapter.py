"""SceneDiffZeroShotModel: eval-only wrapper for the training-free SceneDiff pipeline.

It passes the original frame paths to ``SceneDiff.process_scene`` (which runs at its own
working resolution), unions the detected objects into per-frame binary masks, resizes them to
the batch size and returns them as ``change_prob``. Per-scene results are cached in
``cache_dir``. Runs in the ``scenediff`` env; ``cd_baselines/scene_diff`` is added to sys.path
lazily.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import os
import pickle
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _expand_env(obj):
    """Recursively ``os.path.expandvars`` every string in a nested dict/list
    (mirrors ``scene_diff/scripts/demo.py``'s ``load_config``)."""
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def _deep_merge(base: dict, overrides: dict) -> dict:
    """In-place recursive dict merge; ``overrides`` wins at the leaves."""
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def _extract_frame_paths(frame_paths_batch, b: int, n: int) -> List[str]:
    """Recover one sample's N frame paths from ``cd_collate_fn``'s batch-level
    ``frame_paths`` — ``list[N]`` of ``tuple[B]`` (or ``list[B]`` when
    ``B == 1``). Same shape-handling as
    ``qualitative_dump._extract_frame_paths`` / ``eval_cd._make_on_batch``.
    """
    out: List[str] = []
    for i in range(n):
        entry = frame_paths_batch[i]
        if isinstance(entry, (list, tuple)):
            entry = entry[b]
        out.append(str(entry))
    return out


class SceneDiffZeroShotModel(nn.Module):
    """Wrap ``cd_baselines/scene_diff`` for our eval pipeline. No parameters."""

    def __init__(
        self,
        config_path: str | Path,
        repo_root: str | Path,
        cache_dir: str | Path,
        use_sam_cache: bool = False,
        reuse_predictions: bool = False,
        legacy_cache_fallback: bool = False,
        overrides: Optional[dict] = None,
        device: str | torch.device = "cuda",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.repo_root = Path(repo_root).resolve()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.reuse_predictions = bool(reuse_predictions)
        # Opt-in: also read the old flat cache path. Only safe for datasets without window_size;
        # on windowed datasets that path may hold another window's result.
        self.legacy_cache_fallback = bool(legacy_cache_fallback)
        self._device = torch.device(device)
        self._seed = int(seed)

        self._config = self._load_and_prepare_config(
            Path(config_path), bool(use_sam_cache), overrides or {}
        )
        self._pipeline = None  # lazily built on first forward

        # Instrumentation read by callers / val_epoch's runtime harness.
        self.last_stage_times: Dict[str, float] = {}
        self.last_scene_times: List[Dict[str, float]] = []
        self.last_scene_names: List[str] = []
        self.last_forward_reused: bool = False
        # Per-scene failures ({"scene_name", "pair_subdir", "error"}); rerun with
        # reuse_predictions to retry only these.
        self.failed_scenes: List[Dict[str, str]] = []
        # Per-run failure log under cache_dir, created on the first failure.
        self._failure_log_path: Optional[Path] = None

        # SceneDiff's pipeline is deterministic-seeded in predict_multiview.py;
        # eval_cd.py does not seed, so do it here (once; per-scene re-seed in
        # _run_scene keeps results independent of scene order for reuse).
        torch.use_deterministic_algorithms(True, warn_only=True)

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    def _load_and_prepare_config(
        self, config_path: Path, use_sam_cache: bool, overrides: dict
    ) -> dict:
        import yaml

        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        cfg = _expand_env(cfg)
        if overrides:
            _deep_merge(cfg, overrides)

        # Resolve the SAM checkpoint against the repo root when it is a bare
        # relative path (the released config assumes cwd == repo root; we run
        # from the vggt-omega root instead).
        sam_ckpt = cfg.get("models", {}).get("sam", {}).get("checkpoint")
        if sam_ckpt and not os.path.isabs(sam_ckpt) and not os.path.exists(sam_ckpt):
            resolved = self.repo_root / sam_ckpt
            if resolved.exists():
                cfg["models"]["sam"]["checkpoint"] = str(resolved)

        # Prefer a locally-downloaded DINOv3 weight file over the (expiring,
        # signed) remote URL when the file is already on disk next to the repo.
        dinov3 = cfg.get("models", {}).get("dinov3", {})
        wurl = dinov3.get("weight_url", "")
        if isinstance(wurl, str) and wurl.startswith("http"):
            basename = wurl.split("?", 1)[0].rsplit("/", 1)[-1]
            local = self.repo_root / "checkpoints" / basename
            if local.exists():
                dinov3["weight_url"] = str(local)
                logger.info(f"[SceneDiff] Using local DINOv3 weights: {local}")

        # Force eval-only, no-viz, no-cache regardless of what the YAML says.
        cfg.setdefault("visualization", {})
        cfg["visualization"]["vis_pc"] = False
        cfg["visualization"]["save_detections"] = False
        cfg["visualization"]["save_gt_visualization"] = False
        cfg.setdefault("cache", {})
        cfg["cache"]["use_cache"] = False
        cfg["cache"]["save_cache"] = False
        cfg["cache"]["use_sam_cache"] = use_sam_cache
        return cfg

    # ------------------------------------------------------------------
    # Pipeline lifecycle
    # ------------------------------------------------------------------
    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return
        rr = str(self.repo_root)
        if rr not in sys.path:
            sys.path.insert(0, rr)
        from modules import SceneDiff as _SceneDiffPipeline

        self._pipeline = _SceneDiffPipeline(self._config, self._device)

    # ------------------------------------------------------------------
    # Output conversion
    # ------------------------------------------------------------------
    @staticmethod
    def _object_masks_to_binary(object_masks: dict, M: int, N: int) -> np.ndarray:
        """``object_masks.pkl`` dict → ``(N, H_sd, W_sd)`` bool, union over objects."""
        from pycocotools import mask as mask_utils

        h_sd, w_sd = int(object_masks["H"]), int(object_masks["W"])
        out = np.zeros((N, h_sd, w_sd), dtype=bool)
        for obj_id, obj_data in object_masks.items():
            if obj_id in ("H", "W"):
                continue
            for video_key, frames in obj_data.items():
                base = 0 if video_key == "video_1" else M
                for frame_idx, entry in frames.items():
                    slot = base + int(frame_idx)
                    if slot < 0 or slot >= N:
                        continue
                    m = mask_utils.decode(entry["mask"]).astype(bool)
                    out[slot] |= m
        return out

    @staticmethod
    def _pair_subdir(file_list: List[str], M: int) -> Path:
        """Cache subdirectory under ``<cache_dir>/<scene_name>/`` for one sample.

        Empty for SceneDiff-style folders (original_video1/2). Otherwise
        ``<a_dir>__<b_dir>/<hash of the frame paths>``, since several pairs and windows share one
        scene folder.
        """
        a_dir = Path(file_list[0]).parent.name
        b_dir = Path(file_list[M]).parent.name
        if (a_dir, b_dir) == ("original_video1", "original_video2"):
            return Path(".")
        # Windowed datasets give many samples per (space, pair); hash the sampled frame paths
        # (order-sensitive) so each window gets its own cache entry.
        window_tag = hashlib.md5("|".join(file_list).encode()).hexdigest()[:10]
        return Path(f"{a_dir}__{b_dir}") / window_tag

    def _log_failure_to_file(self, scene_name: str, pair_subdir: Path, exc: Exception) -> None:
        """Append a failure (with traceback) to ``cache_dir/failures_<timestamp>.log``."""
        if self._failure_log_path is None:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self._failure_log_path = self.cache_dir / f"failures_{ts}.log"
        try:
            with open(self._failure_log_path, "a") as f:
                f.write(
                    f"[{datetime.datetime.now().isoformat(timespec='seconds')}] "
                    f"scene={scene_name!r} pair_subdir={str(pair_subdir)!r} "
                    f"{type(exc).__name__}: {exc}\n"
                )
                f.write(traceback.format_exc())
                f.write("-" * 80 + "\n")
        except OSError:
            # Never let the failure log itself take down the run.
            logger.exception(f"[SceneDiff] could not write to failure log {self._failure_log_path}")

    def _run_scene(
        self, file_list: List[str], scene_name: str, M: int, N: int
    ) -> tuple[np.ndarray, Dict[str, float], bool]:
        """Return ``(binary (N,H_sd,W_sd), stage_times, reused)`` for one scene."""
        pair_subdir = self._pair_subdir(file_list, M)
        scene_pkl = self.cache_dir / scene_name / pair_subdir / "object_masks.pkl"
        if self.reuse_predictions:
            # Try the current cache path, then (if enabled) the old flat path.
            candidates = [scene_pkl]
            if self.legacy_cache_fallback:
                candidates.append(self.cache_dir / scene_name / pair_subdir.parent / "object_masks.pkl")
            for candidate in candidates:
                if candidate.is_file():
                    with open(candidate, "rb") as f:
                        object_masks = pickle.load(f)
                    return self._object_masks_to_binary(object_masks, M, N), {"total": float("nan")}, True

        self._ensure_pipeline()
        torch.manual_seed(self._seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self._seed)

        # process_scene writes <cache_dir>/<scene_name>/object_masks.pkl; move it into the pair
        # subdirectory afterwards if there is one.
        try:
            object_masks = self._pipeline.process_scene(
                file_list,
                img_1_length=M,
                img_2_length=N - M,
                output_dir=self.cache_dir,
            )
        except Exception as e:
            # A failing scene must not stop the run: log it and cache nothing, so a later
            # reuse_predictions run retries just this scene.
            stage_times = dict(getattr(self._pipeline, "last_stage_times", None) or {})
            self.failed_scenes.append(
                {
                    "scene_name": scene_name,
                    "pair_subdir": str(pair_subdir),
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            logger.error(
                f"[SceneDiff] FAILED scene={scene_name!r} pair_subdir={str(pair_subdir)!r}: "
                f"{type(e).__name__}: {e}. Skipping -- no prediction cached for this scene, "
                f"so a later run with reuse_predictions=true will retry it.",
                exc_info=True,
            )
            self._log_failure_to_file(scene_name, pair_subdir, e)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # All-False (N, 1, 1): "no change" for every slot after resizing.
            empty = np.zeros((N, 1, 1), dtype=bool)
            return empty, stage_times, False

        stage_times = dict(self._pipeline.last_stage_times)
        if pair_subdir != Path("."):
            written_path = self.cache_dir / scene_name / "object_masks.pkl"
            scene_pkl.parent.mkdir(parents=True, exist_ok=True)
            written_path.replace(scene_pkl)  # atomic rename, same filesystem
        return self._object_masks_to_binary(object_masks, M, N), stage_times, False

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        num_session_a: Optional[int] = None,
        frame_paths: Optional[Any] = None,
    ) -> Dict[str, torch.Tensor]:
        # Disable the outer bf16 autocast: SceneDiff's models manage their own precision, and
        # bf16 breaks .numpy() calls in SAM/DINOv3.
        dev_type = images.device.type
        with torch.autocast(device_type=dev_type, enabled=False):
            return self._forward_impl(images, num_session_a, frame_paths)

    def _forward_impl(
        self,
        images: torch.Tensor,
        num_session_a: Optional[int],
        frame_paths: Optional[Any],
    ) -> Dict[str, torch.Tensor]:
        if frame_paths is None:
            raise ValueError(
                "SceneDiffZeroShotModel.forward requires frame_paths (the original "
                "on-disk JPG paths). The dataset must return frame_paths and val_epoch "
                "must forward it (model_accepts_frame_paths)."
            )

        B, N, C, H, W = images.shape
        M = N // 2 if num_session_a is None else int(num_session_a)

        self.last_scene_times = []
        self.last_scene_names = []
        reused_flags: List[bool] = []

        out = images.new_zeros(B, N, H, W)
        for b in range(B):
            file_list = _extract_frame_paths(frame_paths, b, N)
            scene_name = Path(file_list[0]).parents[1].stem
            binary, stage_times, reused = self._run_scene(file_list, scene_name, M, N)

            t = torch.from_numpy(binary).to(images.device).float().unsqueeze(1)  # (N,1,h,w)
            t = F.interpolate(t, size=(H, W), mode="nearest").squeeze(1)  # (N,H,W)
            out[b] = t

            self.last_scene_names.append(scene_name)
            self.last_scene_times.append(stage_times)
            reused_flags.append(reused)

            # Clear autocast's cast cache per scene: inside the nested autocast it is never
            # cleared and VRAM grows by a scene's worth of weights each call.
            torch.clear_autocast_cache()

        self.last_stage_times = self.last_scene_times[-1] if self.last_scene_times else {}
        # Exclude this forward from the runtime mean only if EVERY sample in it
        # was cache-served (batch_size is 1 for this model, so this is all-or-none).
        self.last_forward_reused = bool(reused_flags) and all(reused_flags)
        return {"change_prob": out}
