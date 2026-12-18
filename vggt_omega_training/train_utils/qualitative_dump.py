"""Stage 1 of the qualitative pipeline: dump RGB, GT and per-model binary predictions to disk.

Layout: ``<dump.dir>/<dataset>/<scene>__idxNNNNN/{rgb,gt,valid}/frame_NNN.png`` (shared, at the
dataset's native aspect ratio) and ``pred/<model_key>/frame_NNN.png`` at each model's own size,
with a ``meta.json`` per scene and per model.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from vggt_omega_training.data.dynamic_dataloader import cd_collate_fn
from vggt_omega_training.train_utils.log_utils import (
    _run_inference_for_viz,
    seeded_sample_indices,
)

logger = logging.getLogger(__name__)


# ===========================================================================
# Small helpers
# ===========================================================================


def _sanitize(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-._") else "_" for c in name)


def scene_id_from_frame_paths(paths: List[str]) -> str:
    """Scene name from the last component of the frames' common path (or the first frame's folder)."""
    paths = [str(p) for p in paths if p]
    if not paths:
        return "scene"
    try:
        common = os.path.commonpath(paths)
    except ValueError:
        # Mixed drives/relative-absolute on some platforms; fall back.
        common = ""
    name = Path(common).name if common else ""
    if not name or name in ("", os.sep, "/"):
        name = Path(paths[0]).parent.name or Path(paths[0]).stem
    return _sanitize(name) or "scene"


def preproc_signature(cfg, dataset, H: int, W: int) -> Dict[str, Any]:
    """Preprocessing settings of ``dataset`` (a ComposedDataset), stored so the figure script can
    warn about alignment breakers (``stretch`` vs ``only_center_crop``)."""
    underlying = getattr(dataset, "datasets", [dataset])[0]
    return {
        "image_resolution": getattr(underlying, "image_resolution", None),
        "patch_size": getattr(underlying, "patch_size", None),
        "force_aspect_ratio": getattr(underlying, "force_aspect_ratio", None),
        "stretch": bool(getattr(underlying, "stretch", False)),
        "only_center_crop": bool(getattr(underlying, "only_center_crop", False)),
        "eval_resolution": getattr(cfg, "eval_resolution", None),
        "H": int(H),
        "W": int(W),
    }


def _assert_no_augmentation(dataset, dataset_name: str) -> None:
    """Raise if jitter, flip or order swap is on; they would break cross-model alignment."""
    underlying = getattr(dataset, "datasets", [dataset])
    for d in underlying:
        bad = [
            attr
            for attr in ("color_jitter", "horizontal_flip", "random_order_swap")
            if getattr(d, attr, False)
        ]
        if bad:
            raise ValueError(
                f"[qualitative_dump] dataset {dataset_name!r} ({type(d).__name__}) has "
                f"augmentation enabled: {bad}. The qualitative dump requires deterministic, "
                "identical samples across every model run so scenes line up in the folder "
                "tree — set color_jitter: false, horizontal_flip: false, "
                "random_order_swap: false in val_data.common_config (or the dataset's own "
                "kwargs) for this config."
            )


def _extract_frame_paths(frame_paths_batch, b: int, n: int) -> List[str]:
    """Recover per-sample frame paths from ``cd_collate_fn``'s batch-level
    ``frame_paths``, which is ``list[N]`` of ``tuple[B]`` (or ``list[B]``
    when ``B == 1``) — mirrors ``eval_cd.py``'s ``_make_on_batch`` logic,
    generalized from slot 0 to all N slots.
    """
    if frame_paths_batch is None:
        return [f"frame_{i:03d}" for i in range(n)]
    out = []
    for i in range(n):
        entry = frame_paths_batch[i]
        if isinstance(entry, (list, tuple)):
            entry = entry[b]
        out.append(str(entry))
    return out


def _write_mask_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray((arr.astype(np.uint8) * 255)).save(path)


def _write_rgb_png(chw: torch.Tensor, path: Path) -> None:
    hwc = chw.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    Image.fromarray((hwc * 255).round().astype(np.uint8)).save(path)


def scene_dir_for(dataset_dir: Path, dataset_index: int, frame_paths: List[str]) -> Path:
    """The scene folder for one sample — shared naming logic between the
    canonical-frame pass and the per-model prediction pass, so both agree on
    exactly the same folder for a given dataset index (they must: same
    ``frame_paths``, since resizing/reframing never changes which source
    files a sample selects).
    """
    scene_id = scene_id_from_frame_paths(frame_paths)
    return dataset_dir / f"{scene_id}__idx{dataset_index:05d}"


# ===========================================================================
# Canonical (native-aspect-ratio) scene frames
# ===========================================================================


def _dump_canonical_scene_frames(
    dataset,
    indices: List[int],
    dataset_name: str,
    cfg,
    dataset_dir: Path,
    overwrite: bool,
) -> None:
    """Write each scene's shared rgb/gt/valid frames at the dataset's native aspect ratio.

    Temporarily overrides the datasets' framing attributes (restored afterwards) so the result
    does not depend on which model's config writes it first.
    """
    dump_cfg = cfg.dump or {}
    canonical_resolution = int(dump_cfg.get("canonical_resolution", 512))
    # Pin patch_size too: it affects the rounded H x W for the same aspect ratio.
    canonical_patch_size = int(dump_cfg.get("canonical_patch_size", 16))

    underlying = getattr(dataset, "datasets", [dataset])
    saved = [
        (d, d.force_aspect_ratio, d.stretch, d.only_center_crop, d.image_resolution, d.patch_size)
        for d in underlying
    ]
    for d in underlying:
        d.force_aspect_ratio = None
        d.stretch = False
        d.only_center_crop = False
        d.image_resolution = canonical_resolution
        d.patch_size = canonical_patch_size

    try:
        n_written = 0
        for dataset_index in indices:
            sample = dataset[dataset_index]
            frame_paths = list(sample.get("frame_paths") or [])
            scene_dir = scene_dir_for(dataset_dir, dataset_index, frame_paths)
            scene_meta_path = scene_dir / "meta.json"
            if scene_meta_path.exists() and not overwrite:
                continue

            images = sample["images"]  # (N, 3, H, W)
            gt = sample["change_target"]  # (N, H, W)
            valid = sample["change_valid_mask"]  # (N, H, W)
            session_boundaries = list(sample.get("session_boundaries") or [])
            N, _, H, W = images.shape

            rgb_dir = scene_dir / "rgb"
            gt_dir = scene_dir / "gt"
            valid_dir = scene_dir / "valid"
            for d in (rgb_dir, gt_dir, valid_dir):
                d.mkdir(parents=True, exist_ok=True)
            for n in range(N):
                _write_rgb_png(images[n], rgb_dir / f"frame_{n:03d}.png")
                _write_mask_png(gt[n].numpy() > 0.5, gt_dir / f"frame_{n:03d}.png")
                _write_mask_png(valid[n].numpy(), valid_dir / f"frame_{n:03d}.png")

            sig = preproc_signature(cfg, dataset, H, W)
            scene_meta = {
                "dataset_name": dataset_name,
                "dataset_index": int(dataset_index),
                "scene_id": scene_id_from_frame_paths(frame_paths),
                "frame_paths": frame_paths,
                "session_boundaries": session_boundaries,
                "num_session_a": session_boundaries[0] if session_boundaries else None,
                "num_frames": N,
                "height": H,
                "width": W,
                "preproc_signature": sig,
                "written_by": "canonical",
            }
            with open(scene_meta_path, "w") as f:
                json.dump(scene_meta, f, indent=2)
            n_written += 1
        logger.info(
            f"[qualitative_dump] wrote canonical (native-aspect-ratio) frames for "
            f"{n_written}/{len(indices)} scene(s) in dataset={dataset_name!r} "
            f"(canonical_resolution={canonical_resolution})."
        )
    finally:
        for d, far, stretch, occ, res, patch in saved:
            d.force_aspect_ratio = far
            d.stretch = stretch
            d.only_center_crop = occ
            d.image_resolution = res
            d.patch_size = patch


# ===========================================================================
# Main entry point
# ===========================================================================


def dump_dataset_predictions(
    model: torch.nn.Module,
    dataset,
    dataset_name: str,
    cfg,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_forward_batch: int = 1,
) -> None:
    """Run inference on a seeded subset of ``dataset`` and write the dump tree for this model.

    Args:
        dataset: The full (unsharded) ComposedDataset of one ``val_data`` spec.
        dataset_name: Display name, also the dataset folder name.
        cfg: EvalConfig; reads ``cfg.dump``, ``cfg.viz_seed`` and ``cfg.num_workers``.
    """
    dump_cfg = cfg.dump or {}
    _assert_no_augmentation(dataset, dataset_name)

    dump_root = Path(dump_cfg.get("dir", "qualitative_results"))
    model_key = dump_cfg.get("model_key") or cfg.model.get("name", "model")
    display_name = dump_cfg.get("display_name") or model_key
    threshold = float(dump_cfg.get("threshold", 0.5))
    overwrite = bool(dump_cfg.get("overwrite", False))

    explicit = (dump_cfg.get("sample_indices") or {}).get(dataset_name)
    if explicit is None:
        # Global --dump-indices override; per-dataset dump.sample_indices takes precedence.
        explicit = dump_cfg.get("indices")
    if explicit is not None:
        indices = list(explicit)
    else:
        n_samples = int(dump_cfg.get("n_samples", 8))
        indices = seeded_sample_indices(len(dataset), n_samples, cfg.viz_seed)

    if not indices:
        logger.warning(f"[qualitative_dump] no samples selected for dataset={dataset_name!r}; skipping.")
        return

    dataset_dir = dump_root / _sanitize(dataset_name)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    _dump_canonical_scene_frames(dataset, indices, dataset_name, cfg, dataset_dir, overwrite)

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=max(1, max_forward_batch),
        shuffle=False,
        num_workers=getattr(cfg, "num_workers", 0),
        pin_memory=True,
        collate_fn=cd_collate_fn,
    )

    logger.info(
        f"[qualitative_dump] dataset={dataset_name!r} model={model_key!r} "
        f"n_scenes={len(indices)} -> {dataset_dir}"
    )

    cursor = 0
    for batch in loader:
        images = batch["images"].to(device)
        batch_d = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        preds = _run_inference_for_viz(model, batch_d, images, device, amp_dtype)

        if "change_prob" in preds:
            change_prob = preds["change_prob"].float().cpu()
        else:
            change_prob = torch.sigmoid(preds["change_logits"]).float().cpu()
        pred_valid = preds.get("change_pred_valid")
        if pred_valid is not None:
            pred_valid = pred_valid.cpu()

        images_cpu = batch_d["images"].float().cpu()
        frame_paths_batch = batch_d.get("frame_paths")

        B, N = images_cpu.shape[0], images_cpu.shape[1]
        for b in range(B):
            dataset_index = indices[cursor]
            cursor += 1

            frame_paths = _extract_frame_paths(frame_paths_batch, b, N)
            scene_dir = scene_dir_for(dataset_dir, dataset_index, frame_paths)
            if not (scene_dir / "meta.json").exists():
                logger.warning(
                    f"[qualitative_dump] no canonical scene frames found for "
                    f"{scene_dir.name!r} (expected _dump_canonical_scene_frames to have "
                    "written them already) — this model's prediction will be written "
                    "without RGB/GT/valid to compare against."
                )

            H, W = images_cpu.shape[-2], images_cpu.shape[-1]
            sig = preproc_signature(cfg, dataset, H, W)

            pred_dir = scene_dir / "pred" / _sanitize(model_key)
            pred_meta_path = pred_dir / "meta.json"
            if pred_meta_path.exists() and not overwrite:
                continue
            pred_dir.mkdir(parents=True, exist_ok=True)
            for n in range(N):
                mask = (change_prob[b, n].numpy() > threshold)
                _write_mask_png(mask, pred_dir / f"frame_{n:03d}.png")
            model_meta = {
                "model_key": model_key,
                "display_name": display_name,
                "model_name": cfg.model.get("name"),
                "checkpoint": cfg.model.get("pretrained_checkpoint")
                or cfg.model.get("baseline_checkpoint")
                or cfg.model.get("checkpoint"),
                "image_resolution": getattr(cfg, "image_resolution", None),
                "eval_resolution": getattr(cfg, "eval_resolution", None),
                "threshold": threshold,
                "height": change_prob.shape[-2],
                "width": change_prob.shape[-1],
                "preproc_signature": sig,
                "pred_valid": (
                    [bool(x) for x in pred_valid[b].tolist()]
                    if pred_valid is not None
                    else [True] * N
                ),
            }
            with open(pred_meta_path, "w") as f:
                json.dump(model_meta, f, indent=2)

    logger.info(f"[qualitative_dump] wrote {len(indices)} scene(s) for model={model_key!r}.")
