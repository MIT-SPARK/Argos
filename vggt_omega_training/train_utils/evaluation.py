"""Validation loop and cross-dataset metric aggregation.

Owns ``val_epoch`` (correct metric accumulation, optional DDP reduction) and
``aggregate_eval_metrics`` (image-count-weighted mean across datasets).
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from vggt_omega.models.argos import Argos
from vggt_omega_training.loss import MultitaskLoss
from vggt_omega_training.train_utils.dist_utils import is_main_process
from vggt_omega_training.train_utils.general import (
    model_accepts_frame_paths,
    model_accepts_match_index,
    model_accepts_num_session_a,
)

logger = logging.getLogger(__name__)


def aggregate_eval_metrics(per_dataset_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Image-count-weighted mean of each metric key across datasets.

    Weight for each dataset is its own ``val_num_images``. A dataset only
    contributes to a given metric's weighted average if that metric is finite
    (non-NaN) for it. Returns a dict with the same keys as ``val_epoch``'s
    output; ``val_num_images`` in the result is the sum across datasets.
    """
    import math

    all_keys = set()
    for m in per_dataset_metrics.values():
        all_keys.update(m.keys())
    all_keys.discard("val_num_images")

    total_images = sum(m.get("val_num_images", 0) for m in per_dataset_metrics.values())

    # Peaks aggregate with max across datasets; a weighted mean of a high-water
    # mark is meaningless. Everything else is an image-count-weighted mean.
    _MAX_AGG_KEYS = {"val_peak_vram_gb", "val_peak_rss_gb"}

    out: Dict[str, float] = {"val_num_images": total_images}
    for key in all_keys:
        if key in _MAX_AGG_KEYS:
            vals = [
                m[key]
                for m in per_dataset_metrics.values()
                if key in m and not math.isnan(m[key])
            ]
            out[key] = max(vals) if vals else math.nan
            continue
        weighted_sum = 0.0
        weight_sum = 0.0
        for m in per_dataset_metrics.values():
            val = m.get(key, math.nan)
            weight = m.get("val_num_images", 0)
            if math.isnan(val) or weight <= 0:
                continue
            weighted_sum += val * weight
            weight_sum += weight
        out[key] = (weighted_sum / weight_sum) if weight_sum > 0 else math.nan
    return out


# ===========================================================================
# Validation loop (with correct metric accumulation)
# ===========================================================================


@torch.no_grad()
def val_epoch(
    # Any nn.Module returning {"change_prob": (B,N,H,W)} — Argos,
    # PairedVideoAdapter-wrapped trainable baselines, or an eval-only wrapper.
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: MultitaskLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    on_batch: Optional[Callable] = None,
    eval_resolution: Optional[int] = None,
    distributed: bool = False,
) -> Dict[str, float]:
    """Run one validation pass and return scalar metrics.

    Global (pooled over all pixels): ``val_change_iou``, ``val_static_iou``,
    ``val_change_static_miou``, ``val_pred_positive_rate``. Per image, then averaged (the
    RSCD/C-3PO convention): ``val_per_image_f1_macro``, ``val_precision_macro``,
    ``val_recall_macro``; ``val_per_image_f1_macro_emptyok`` scores frames with no predicted
    or GT change as 1. Also ``val_bce``, ``val_num_images`` and runtime/memory stats.

    Args:
        distributed: Reduce the per-rank shard results to rank 0. Every rank must then call
            this (it runs collectives); non-zero ranks get ``{}``. Off by default.
    """
    model.eval()
    total_bce = total_samples = 0

    # Accumulators for global (micro) IoU/F1 computation
    tp_change = fp_change = fn_change = 0
    tp_static = fp_static = fn_static = 0

    # Accumulators for val_pred_positive_rate (diagnostic; see docstring)
    total_pred_positive = total_valid_pixels = 0

    # Accumulators for per-image macro-F1 (matches baseline evaluation convention)
    per_image_f1: list = []
    per_image_precision: list = []
    per_image_recall: list = []
    # Empty-GT-tolerant variant (see val_per_image_f1_macro_emptyok docstring)
    per_image_f1_emptyok: list = []

    # ---- Runtime / memory harness ----
    # Forward wall time (samples reused from a prediction cache are excluded) and peak VRAM/RSS.
    import resource as _resource
    import time as _time

    _cuda = device.type == "cuda"
    total_fwd_time = 0.0
    total_frames_timed = 0
    total_samples_timed = 0
    peak_vram_bytes = 0
    _peak_rss_bytes = None  # set by the DDP reduce block, else derived at the end
    if _cuda:
        torch.cuda.reset_peak_memory_stats(device)

    pbar = tqdm(
        loader,
        desc="Val",
        leave=False,
        unit="batch",
        disable=distributed and not is_main_process(),
    )
    for batch_idx, batch in enumerate(pbar):
        images = batch["images"].to(device)
        batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        with torch.autocast(device_type=device.type, dtype=amp_dtype):
            # Pass num_session_a only to models whose forward accepts it.
            fwd_kwargs = {}
            if model_accepts_num_session_a(model):
                fwd_kwargs["num_session_a"] = batch.get("num_session_a")
            # match_index: per-slot cross-session pairing (SceneDiff/Argos-CD-real
            # with use_view_match=True), only consumed by paired-image
            # baselines through PairedVideoAdapter.
            if model_accepts_match_index(model) and batch.get("match_index") is not None:
                fwd_kwargs["match_index"] = batch["match_index"]
            # frame_paths: original on-disk image paths, needed by models that
            # re-read the source images themselves (SceneDiffZeroShotModel).
            if model_accepts_frame_paths(model) and batch.get("frame_paths") is not None:
                fwd_kwargs["frame_paths"] = batch["frame_paths"]

            if _cuda:
                torch.cuda.synchronize(device)
            _t0 = _time.perf_counter()
            preds = model(images, **fwd_kwargs)
            if _cuda:
                torch.cuda.synchronize(device)
            _dt = _time.perf_counter() - _t0

        # Accumulate forward wall-time unless the model reports this forward was
        # served entirely from a prediction cache (no real compute happened).
        if not getattr(model, "last_forward_reused", False):
            B_timed = images.shape[0]
            total_fwd_time += _dt
            total_samples_timed += B_timed
            total_frames_timed += B_timed * images.shape[1]
        if _cuda:
            peak_vram_bytes = max(peak_vram_bytes, torch.cuda.max_memory_reserved(device))

        loss_dict = loss_fn(preds, batch)
        B = images.shape[0]
        # BCE is only meaningful for models that output change_logits; baselines
        # that output a binarised change_prob skip loss computation gracefully.
        if "loss_change" in loss_dict:
            total_bce += loss_dict["loss_change"].item() * B
        total_samples += B
        pbar.set_postfix(bce=f"{total_bce / max(total_samples, 1):.4f}")

        # Optional per-batch callback (e.g. eval_cd saving viz to disk).
        if on_batch is not None:
            on_batch(batch_idx, batch, preds)

        # Per-frame evaluation: accumulate over all N slots, masking invalid ones.
        # change_prob = torch.sigmoid(preds["change_logits"])  # (B, N, H, W)
        change_prob = preds["change_prob"]  # (B, N, H, W) valid when model.eval()

        valid_mask = batch["change_valid_mask"]  # (B, N, H, W) bool
        gt = batch["change_target"]  # (B, N, H, W) float32 {0,1}

        # Optionally downsample to a common metric resolution for fair comparison
        # between models that run at different native resolutions (e.g. VSCD@1024
        # vs Argos@512).  This is a no-op when eval_resolution is None.
        if eval_resolution is not None:
            import torch.nn.functional as _F

            B_cur, N_cur, H_cur, W_cur = change_prob.shape
            if H_cur != eval_resolution or W_cur != eval_resolution:
                change_prob = _F.interpolate(
                    change_prob.view(B_cur * N_cur, 1, H_cur, W_cur).float(),
                    size=(eval_resolution, eval_resolution),
                    mode="bilinear",
                    align_corners=False,
                ).view(B_cur, N_cur, eval_resolution, eval_resolution)
                gt = _F.interpolate(
                    gt.view(B_cur * N_cur, 1, H_cur, W_cur).float(),
                    size=(eval_resolution, eval_resolution),
                    mode="nearest",
                ).view(B_cur, N_cur, eval_resolution, eval_resolution)
                valid_mask = (
                    _F.interpolate(
                        valid_mask.view(B_cur * N_cur, 1, H_cur, W_cur).float(),
                        size=(eval_resolution, eval_resolution),
                        mode="nearest",
                    ).view(B_cur, N_cur, eval_resolution, eval_resolution)
                    > 0.5
                )

        pred_bin = (change_prob[valid_mask] > 0.5).float()
        gt_bin = gt[valid_mask]

        total_pred_positive += pred_bin.sum().item()
        total_valid_pixels += pred_bin.numel()

        # Change class
        tp_change += (pred_bin * gt_bin).sum().item()
        fp_change += (pred_bin * (1.0 - gt_bin)).sum().item()
        fn_change += ((1.0 - pred_bin) * gt_bin).sum().item()

        # Static class (complement)
        static_pred = 1.0 - pred_bin
        static_gt = 1.0 - gt_bin
        tp_static += (static_pred * static_gt).sum().item()
        fp_static += (static_pred * (1.0 - static_gt)).sum().item()
        fn_static += ((1.0 - static_pred) * static_gt).sum().item()

        # Per-image macro-F1: iterate over every (batch, frame-slot) with valid pixels.
        # Formula matches baselines: precision=TP/(TP+FP+1e-8), recall=TP/(TP+FN+1e-8),
        # f1=2*P*R/(P+R+1e-8), then np.mean over images → macro-F1.
        B_cur, N_cur = valid_mask.shape[:2]
        for b in range(B_cur):
            for n in range(N_cur):
                slot_mask = valid_mask[b, n]  # (H, W) bool
                if not slot_mask.any():
                    continue
                p_slot = (change_prob[b, n][slot_mask] > 0.5).float()
                g_slot = gt[b, n][slot_mask]
                tp_s = (p_slot * g_slot).sum().item()
                fp_s = (p_slot * (1.0 - g_slot)).sum().item()
                fn_s = ((1.0 - p_slot) * g_slot).sum().item()
                prec = tp_s / (tp_s + fp_s + 1e-8)
                rec = tp_s / (tp_s + fn_s + 1e-8)
                f1 = 2 * prec * rec / (prec + rec + 1e-8)
                per_image_precision.append(prec)
                per_image_recall.append(rec)
                per_image_f1.append(f1)
                # Both prediction and GT empty of change -> correct behavior,
                # score 1.0 instead of the 1e-8-epsilon-driven 0.0 above.
                per_image_f1_emptyok.append(1.0 if (tp_s == 0 and fp_s == 0 and fn_s == 0) else f1)

    if distributed:
        import torch.distributed as dist

        # One reduce for the 8 scalar accumulators; every rank must reach both collectives.
        scalars = torch.tensor(
            [
                total_bce,
                total_samples,
                tp_change,
                fp_change,
                fn_change,
                tp_static,
                fp_static,
                fn_static,
                total_pred_positive,
                total_valid_pixels,
                total_fwd_time,
                total_samples_timed,
                total_frames_timed,
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.reduce(scalars, dst=0, op=dist.ReduceOp.SUM)

        # Peaks (VRAM, RSS) reduce with MAX, not SUM — a summed high-water mark
        # is meaningless. RSS is read here so every rank contributes its own.
        _peak_rss_bytes_local = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss * 1024
        peaks = torch.tensor(
            [peak_vram_bytes, _peak_rss_bytes_local], dtype=torch.float64, device=device
        )
        dist.reduce(peaks, dst=0, op=dist.ReduceOp.MAX)

        # object_gather_list must be a world_size-length list on the dst
        # rank, and None on every other rank.
        world_size = dist.get_world_size()
        gathered_f1 = [None] * world_size if is_main_process() else None
        gathered_precision = [None] * world_size if is_main_process() else None
        gathered_recall = [None] * world_size if is_main_process() else None
        gathered_f1_emptyok = [None] * world_size if is_main_process() else None
        dist.gather_object(per_image_f1, gathered_f1, dst=0)
        dist.gather_object(per_image_precision, gathered_precision, dst=0)
        dist.gather_object(per_image_recall, gathered_recall, dst=0)
        dist.gather_object(per_image_f1_emptyok, gathered_f1_emptyok, dst=0)

        if not is_main_process():
            return {}

        (
            total_bce,
            total_samples,
            tp_change,
            fp_change,
            fn_change,
            tp_static,
            fp_static,
            fn_static,
            total_pred_positive,
            total_valid_pixels,
            total_fwd_time,
            total_samples_timed,
            total_frames_timed,
        ) = scalars.tolist()
        peak_vram_bytes, _peak_rss_bytes = peaks.tolist()
        per_image_f1 = [x for sub in gathered_f1 for x in sub]
        per_image_precision = [x for sub in gathered_precision for x in sub]
        per_image_recall = [x for sub in gathered_recall for x in sub]
        per_image_f1_emptyok = [x for sub in gathered_f1_emptyok for x in sub]

    import math

    import numpy as _np

    # In the non-distributed path `_peak_rss_bytes` isn't set by the reduce block.
    if _peak_rss_bytes is None:
        _peak_rss_bytes = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss * 1024

    n = max(total_samples, 1)
    val_bce = (total_bce / n) if total_bce > 0 else math.nan
    change_iou = tp_change / max(tp_change + fp_change + fn_change, 1)
    static_iou = tp_static / max(tp_static + fp_static + fn_static, 1)
    miou = 0.5 * (change_iou + static_iou)

    change_f1 = 2 * tp_change / max(2 * tp_change + fp_change + fn_change, 1)
    static_f1 = 2 * tp_static / max(2 * tp_static + fp_static + fn_static, 1)
    macro_f1 = 0.5 * (change_f1 + static_f1)

    # Per-image macro-F1 (matches baseline evaluation convention)
    val_per_image_macro_f1 = float(_np.mean(per_image_f1)) if per_image_f1 else math.nan
    val_precision_macro = (
        float(_np.mean(per_image_precision)) if per_image_precision else math.nan
    )
    val_recall_macro = (
        float(_np.mean(per_image_recall)) if per_image_recall else math.nan
    )
    val_per_image_f1_macro_emptyok = (
        float(_np.mean(per_image_f1_emptyok)) if per_image_f1_emptyok else math.nan
    )
    val_pred_positive_rate = (
        total_pred_positive / total_valid_pixels if total_valid_pixels > 0 else math.nan
    )

    val_sec_per_sample = (
        total_fwd_time / total_samples_timed if total_samples_timed > 0 else math.nan
    )
    val_sec_per_frame = (
        total_fwd_time / total_frames_timed if total_frames_timed > 0 else math.nan
    )
    val_peak_vram_gb = peak_vram_bytes / 1e9 if peak_vram_bytes > 0 else math.nan
    val_peak_rss_gb = _peak_rss_bytes / 1e9 if _peak_rss_bytes else math.nan

    return {
        "val_bce": val_bce,
        "val_change_iou": change_iou,
        "val_static_iou": static_iou,
        "val_change_static_miou": miou,
        "val_sec_per_sample": val_sec_per_sample,
        "val_sec_per_frame": val_sec_per_frame,
        "val_peak_vram_gb": val_peak_vram_gb,
        "val_peak_rss_gb": val_peak_rss_gb,
        # Per-image macro-F1 (the RSCD/C-3PO convention)
        "val_per_image_f1_macro": val_per_image_macro_f1,
        "val_per_image_f1_macro_emptyok": val_per_image_f1_macro_emptyok,
        "val_precision_macro": val_precision_macro,
        "val_recall_macro": val_recall_macro,
        "val_pred_positive_rate": val_pred_positive_rate,
        "val_num_images": len(per_image_f1),
    }



