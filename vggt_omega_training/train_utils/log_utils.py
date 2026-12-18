"""W&B run initialisation and prediction-figure logging.

Owns ``init_wandb``, ``log_val_figure``, and ``sample_and_log_val_figure``
(shared by ``train_cd.py`` / ``eval_cd.py``).
"""

from __future__ import annotations

import dataclasses
import logging
import random
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset

from vggt_omega_training.data.dynamic_dataloader import cd_collate_fn
from vggt_omega_training.train_utils.general import (
    model_accepts_frame_paths,
    model_accepts_match_index,
    model_accepts_num_session_a,
)
from vggt_omega_training.train_utils.viz import make_change_figure

logger = logging.getLogger(__name__)

# ===========================================================================
# W&B helpers
# ===========================================================================


def init_wandb(cfg, extra_config: Dict[str, Any] | None = None):
    """Initialise a W&B run from *cfg*.

    Returns the run object, or ``None`` if W&B is disabled or not installed.
    """
    if not getattr(cfg, "use_wandb", False):
        return None
    try:
        import wandb as _wandb

        parts = cfg.wandb_project.split("/", 1)
        entity = parts[0] if len(parts) == 2 else None
        project = parts[1] if len(parts) == 2 else parts[0]
        run_cfg = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else {}
        if extra_config:
            run_cfg.update(extra_config)
        run = _wandb.init(
            entity=entity,
            project=project,
            name=getattr(cfg, "wandb_run_name", None),
            config=run_cfg,
            resume="allow",
        )
        logger.info(f"W&B run: {run.url}")
        return run
    except ImportError:
        logger.warning("wandb not installed — skipping W&B logging.")
        return None


def seeded_sample_indices(dataset_len: int, n: int, seed: int) -> list:
    """Seeded shuffle of ``range(dataset_len)`` truncated to ``n`` (smaller n gives a prefix).

    Every model run on the same dataset and seed picks the same samples, which keeps
    qualitative figures aligned across models. Uses a local RNG.
    """
    n = min(n, dataset_len)
    order = list(range(dataset_len))
    random.Random(seed).shuffle(order)
    return order[:n]


def _run_inference_for_viz(
    # Any nn.Module returning {"change_prob": (B,N,H,W)} — Argos or a
    # PairedVideoAdapter-wrapped trainable baseline.
    model: torch.nn.Module,
    viz_batch: Dict,
    viz_images: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """Run one forward pass on *viz_batch* and return CPU-float predictions."""
    model.eval()
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=amp_dtype):
            # See evaluation.py::val_epoch for why this is duck-typed rather
            # than an isinstance(model, Argos) check.
            fwd_kwargs = {}
            if model_accepts_num_session_a(model):
                fwd_kwargs["num_session_a"] = viz_batch.get("num_session_a")
            # match_index: per-slot cross-session pairing (SceneDiff/Argos-CD-real
            # with use_view_match=True), only consumed by paired-image
            # baselines through PairedVideoAdapter.
            if model_accepts_match_index(model) and viz_batch.get("match_index") is not None:
                fwd_kwargs["match_index"] = viz_batch["match_index"]
            # frame_paths: raw on-disk image paths for models that re-read the
            # source images (SceneDiffZeroShotModel).
            if model_accepts_frame_paths(model) and viz_batch.get("frame_paths") is not None:
                fwd_kwargs["frame_paths"] = viz_batch["frame_paths"]
            preds = model(viz_images, **fwd_kwargs)
    return preds


def log_val_figure(
    model: torch.nn.Module,
    viz_batch: Dict,
    viz_images: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    wandb_run,
    global_step: int,
    log_key: str = "val/predictions",
) -> None:
    """Run inference on one collated batch and log a prediction grid to W&B under ``log_key``."""
    import wandb as _wandb
    

    preds = _run_inference_for_viz(model, viz_batch, viz_images, device, amp_dtype)
    fig = make_change_figure(
        images=viz_images.float().cpu(),
        change_prob=preds["change_prob"].float().cpu(),
        change_target=viz_batch["change_target"].float().cpu(),
        valid_mask=viz_batch["change_valid_mask"].float().cpu(),
    )
    wandb_run.log({log_key: _wandb.Image(fig)}, step=global_step)
    plt.close(fig)


def sample_and_log_val_figure(
    model: torch.nn.Module,
    val_dataset,
    device: torch.device,
    amp_dtype: torch.dtype,
    wandb_run,
    global_step: int,
    num_workers: int,
    n_samples: int = 8,
    max_forward_batch: int = 1,
    seed: int = 42,
    log_key: str = "val/predictions",
) -> None:
    """Log a W&B prediction grid for a fixed, seeded set of ``n_samples`` items at native aspect ratio.

    Args:
        max_forward_batch: Samples per forward pass (the dataset's collate/memory-safe eval
            batch size); bounds each pass, not the number of samples shown.
    """
    if n_samples <= 0:
        logger.warning("n_samples <= 0, skipping W&B figure logging.")
        return
    idx = seeded_sample_indices(len(val_dataset), n_samples, seed)

    loader = DataLoader(
        Subset(val_dataset, idx),
        batch_size=max(1, max_forward_batch),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=cd_collate_fn,
    )

    all_images, all_probs, all_targets, all_valid = [], [], [], []
    for batch in tqdm(loader, desc=f"Sampling {len(idx)} val items for W&B figure", unit="batch"):
        images = batch["images"].to(device)
        batch_d = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        preds = _run_inference_for_viz(model, batch_d, images, device, amp_dtype)
        all_images.extend(images.float().cpu())
        all_probs.extend(preds["change_prob"].float().cpu())
        all_targets.extend(batch_d["change_target"].float().cpu())
        all_valid.extend(batch_d["change_valid_mask"].float().cpu())

    import wandb as _wandb

    # `idx` (the Subset's original val_dataset indices, in the same order
    # samples were accumulated above — Subset/DataLoader(shuffle=False)
    # preserves it) labels each figure row with where it came from.
    fig = make_change_figure(
        images=all_images,
        change_prob=all_probs,
        change_target=all_targets,
        valid_mask=all_valid,
        sample_indices=idx,
    )
    wandb_run.log({log_key: _wandb.Image(fig)}, step=global_step)
    plt.close(fig)