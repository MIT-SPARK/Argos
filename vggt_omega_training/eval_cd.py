"""Evaluate a change-detection model (Argos or a baseline) on every dataset in a YAML config.

    python vggt_omega_training/eval_cd.py --config config/argos_foundation_eval.yaml [--no-wandb]
    torchrun --standalone --nproc_per_node=2 vggt_omega_training/eval_cd.py --config <yaml>

The ``model:`` block selects the model; each dataset is evaluated separately (crop-free) and
reported per dataset plus an image-weighted total. Under DDP, datasets are sharded without
padding, so metrics match a single-process run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# Make sure vggt-omega root is on the path when running directly
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vggt_omega_training.loss import MultitaskLoss
from vggt_omega_training.train_utils.dataloader_construction import build_eval_loaders
from vggt_omega_training.train_utils.dist_utils import (
    barrier,
    broadcast_object,
    cleanup_distributed,
    get_rank,
    is_main_process,
    setup_distributed,
)
from vggt_omega_training.train_utils.evaluation import (
    aggregate_eval_metrics,
    val_epoch,
)
from vggt_omega_training.train_utils.general import load_config
from vggt_omega_training.train_utils.log_utils import (
    init_wandb,
    sample_and_log_val_figure,
)
from vggt_omega_training.train_utils.model_construction import build_model
from vggt_omega_training.train_utils.viz import make_change_figure

logger = logging.getLogger(__name__)


# ===========================================================================
# Configuration
# ===========================================================================


@dataclass
class EvalConfig:
    # model — mirrors the YAML ``model:`` block.
    # For argos: {name, checkpoint, pretrained_checkpoint, unfreeze_all}
    # For rscd:          {name, baseline_checkpoint, baseline_dataset}
    model: Dict = field(default_factory=dict)

    # paths
    output_dir: str = "runs"  # for any output artefacts

    # data resolution
    image_resolution: int = 512

    # data — val-only block (same format as TrainConfig.val_data).
    # dataset_specs: [{name, kwargs: {data_root, ...}}, ...]
    # common_config: {split, color_jitter, horizontal_flip, ...}
    val_data: Dict = field(default_factory=dict)

    # data loading
    batch_size: int = 4
    num_workers: int = 4
    # Host-memory-pressure levers; see TrainConfig's matching fields
    # (train_cd.py) for the failure mode they guard against (large per-batch
    # N, e.g. vscd_trainable's video sessions, can OOM-kill the host).
    pin_memory: bool = True
    prefetch_factor: int = 2
    # Autocast dtype; "auto" picks bf16 if supported (vscd_trainable uses float16).
    amp_dtype: str = "auto"  # "auto" | "bfloat16" | "float16"

    # loss (needed to reproduce the same BCE metric as training)
    pos_weight: float = 5.0

    # W&B
    use_wandb: bool = True
    wandb_project: str = "vggt-omega/changesim-eval"
    wandb_run_name: Optional[str] = None

    # viz — see sample_and_log_val_figure (train_utils/log_utils.py). viz_seed
    # fixes which val images are sampled, for cross-run comparability.
    viz_samples: int = (
        8  # number of val images to include in the W&B predictions figure
    )
    viz_seed: int = 42

    # metric resolution: when set, predictions + GT are resized to this square
    # resolution before computing metrics.  Use e.g. 512 when evaluating VSCD@1024
    # for an apples-to-apples comparison with Argos@512.  None = no resize.
    eval_resolution: Optional[int] = None

    # disk viz
    save_all_viz: bool = False  # save composite figure for every evaluated sample
    result_viz_dir: str = "result_viz"  # subfolder under output_dir

    # Qualitative dump settings (dir, model_key, display_name, n_samples, sample_indices,
    # threshold, overwrite); see train_utils/qualitative_dump.py.
    dump: Dict = field(default_factory=dict)

    # for file name
    exp_name: Optional[str] = None

    # DDP process-group settings (torchrun only; eval uses no DDP wrapper).
    ddp_backend: str = "nccl"
    ddp_timeout_mins: int = 30


# ===========================================================================
# Evaluation entry point
# ===========================================================================


def evaluate(cfg: EvalConfig) -> Dict[str, float]:
    # --- Distributed setup -------------------------------------------------------
    # No-op single-process fallback when not launched via torchrun (no RANK env).
    device, rank, local_rank, world_size = setup_distributed(
        backend=cfg.ddp_backend, timeout_mins=cfg.ddp_timeout_mins
    )
    logging.basicConfig(
        level=logging.INFO if is_main_process() else logging.WARNING,
        format=f"%(asctime)s [%(levelname)s][rank {rank}] %(message)s",
    )
    if world_size > 1:
        logger.info(f"DDP eval: world_size={world_size} rank={rank} local_rank={local_rank}")

    if cfg.amp_dtype == "auto":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif cfg.amp_dtype == "bfloat16":
        amp_dtype = torch.bfloat16
    elif cfg.amp_dtype == "float16":
        amp_dtype = torch.float16
    else:
        raise ValueError(f"cfg.amp_dtype must be 'auto', 'bfloat16', or 'float16', got {cfg.amp_dtype!r}")
    logger.info(f"Device: {device}, AMP dtype: {amp_dtype} (cfg.amp_dtype={cfg.amp_dtype})")

    # --- W&B (rank 0 only) ------------------------------------------------------
    wandb_run = init_wandb(cfg) if is_main_process() else None

    # --- Output directory --------------------------------------------------------
    if cfg.output_dir is None:
        raise ValueError("Output directly not set, don't know where to save weights!")

    if is_main_process():
        if wandb_run is not None:
            cfg.output_dir = os.path.join(cfg.output_dir, "eval", wandb_run.dir.split("/")[-2] + "_" + wandb_run.name)
            wandb_run.config.update({"output_dir": cfg.output_dir}, allow_val_change=True)
        else:
            from datetime import datetime

            local_name = cfg.exp_name if cfg.exp_name else "local_eval"
            now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            cfg.output_dir = os.path.join(cfg.output_dir, f"eval/{now_str}_{local_name}")

    # Rank 0 derives output_dir from its own wandb run name; broadcast so
    # every rank agrees (other ranks never touch wandb / the timestamp branch).
    cfg.output_dir = broadcast_object(cfg.output_dir, src=0)

    if is_main_process():
        logger.info(f"Output directory: {cfg.output_dir}")
        os.makedirs(cfg.output_dir, exist_ok=True)
        # save the config to the output dir for reproducibility
        config_path = os.path.join(cfg.output_dir, "eval_config.yaml")
        with open(config_path, "w") as f:
            import yaml

            yaml.dump(cfg.__dict__, f)
    barrier()

    # --- Data ------------------------------------------------------------------
    # One crop-free loader per dataset, reported separately; sharded without padding under DDP.
    per_dataset_loaders = build_eval_loaders(cfg, rank=rank, world_size=world_size)

    # SceneDiff zero-shot re-reads the original JPGs, so augmentation or cropping would
    # misalign its predictions with the GT.
    if cfg.model.get("name") == "scenediff":
        from vggt_omega_training.train_utils.qualitative_dump import _assert_no_augmentation

        for name, loader in per_dataset_loaders:
            _assert_no_augmentation(loader.dataset, name)
            for d in getattr(loader.dataset, "datasets", [loader.dataset]):
                # A global resize (stretch) keeps the full frame and stays aligned with
                # SceneDiff's prediction; only cropping (only_center_crop, or
                # force_aspect_ratio without stretch) misaligns it.
                only_crop = bool(getattr(d, "only_center_crop", False))
                force_ar = getattr(d, "force_aspect_ratio", None)
                stretch = bool(getattr(d, "stretch", False))
                bad = []
                if only_crop:
                    bad.append("only_center_crop")
                if force_ar is not None and not stretch:
                    bad.append("force_aspect_ratio (without stretch)")
                if bad:
                    raise ValueError(
                        f"[eval_cd] model 'scenediff' requires crop-free GT (stretch-only "
                        f"resize is fine), but dataset {name!r} ({type(d).__name__}) sets "
                        f"{bad}. Remove these, or add stretch: true, in "
                        f"val_data.common_config / the dataset kwargs."
                    )

    # --- Model ---------------------------------------------------------------
    model = build_model(cfg, device)

    # --- Loss -----------------------------------------------------------------
    # Use the model's native loss if it provides build_loss() (as in train_cd.py), so
    # val_bce is comparable and defined for models without eval-time change_logits.
    if hasattr(model, "build_loss"):
        loss_fn = model.build_loss()
    else:
        loss_fn = MultitaskLoss(
            change={"weight": 1.0, "pos_weight": cfg.pos_weight},
        )

    def _make_on_batch(viz_dir: str):
        """Build a per-dataset disk-viz callback (mirrors the original inline logic)."""
        os.makedirs(viz_dir, exist_ok=True)
        logger.info(f"Saving prediction figures for all eval samples to: {viz_dir}")
        _viz_global_idx = [0]  # mutable counter shared across batches
        # Prefix filenames with the rank under DDP so ranks writing to one viz_dir don't collide.
        _rank_prefix = f"rank{get_rank()}_" if world_size > 1 else ""

        def on_batch(batch_idx: int, batch: dict, preds: dict) -> None:
            # Use change_prob directly when available; fall back to sigmoid(logits).
            if "change_prob" in preds:
                change_prob = preds["change_prob"].cpu()
            else:
                change_prob = torch.sigmoid(preds["change_logits"]).cpu()
            images = batch["images"].cpu()
            change_target = batch["change_target"].cpu()
            valid_mask = batch["change_valid_mask"].cpu()
            frame_paths = batch.get("frame_paths", None)

            B = images.shape[0]
            for b in range(B):
                # Derive a stable filename from the first frame's path when available.
                stem = None
                if frame_paths is not None:
                    try:
                        # With batch_size=1, collation produces a list of len-N tuples.
                        # With batch_size>1, it's a list[list[str]] of shape [N][B].
                        path_entry = frame_paths[0]  # frame 0
                        if isinstance(path_entry, (list, tuple)):
                            path_entry = path_entry[b]  # index into batch dim
                        stem = Path(str(path_entry)).stem
                        stem = f"{_rank_prefix}{stem}_idx{_viz_global_idx[0]:05d}"
                    except Exception:
                        stem = None
                if not stem:
                    stem = f"{_rank_prefix}sample_{_viz_global_idx[0]:05d}"

                fig = make_change_figure(
                    images=images[b : b + 1].float(),
                    change_prob=change_prob[b : b + 1].float(),
                    change_target=change_target[b : b + 1].float(),
                    valid_mask=valid_mask[b : b + 1].float(),
                )
                fig.savefig(
                    os.path.join(viz_dir, f"{stem}.png"), bbox_inches="tight", dpi=100
                )
                plt.close(fig)
                _viz_global_idx[0] += 1

        return on_batch

    # --- Qualitative dump (stage 1) --------------------------------------------
    # Rank 0 only (small, unsharded); the barrier keeps other ranks waiting.
    if cfg.dump.get("enabled") and is_main_process():
        from vggt_omega_training.train_utils.qualitative_dump import (
            dump_dataset_predictions,
        )

        for name, loader in per_dataset_loaders:
            dump_dataset_predictions(
                model,
                loader.dataset,
                name,
                cfg,
                device,
                amp_dtype,
                max_forward_batch=loader.batch_size,
            )
    barrier()
    if cfg.dump.get("dump_only"):
        cleanup_distributed()
        return {}

    # --- Eval loop: one independent val_epoch pass per dataset -----------------
    # Every rank runs the same loop in the same order (val_epoch uses collectives).
    per_dataset_metrics: Dict[str, Dict[str, float]] = {}
    for name, loader in per_dataset_loaders:
        logger.info(f"=== Evaluating dataset: {name} ===")
        on_batch = None
        if cfg.save_all_viz:
            viz_dir = os.path.join(cfg.output_dir, cfg.result_viz_dir, name)
            on_batch = _make_on_batch(viz_dir)

        metrics = val_epoch(
            model,
            loader,
            loss_fn,
            device,
            amp_dtype,
            on_batch=on_batch,
            eval_resolution=cfg.eval_resolution,
            distributed=(world_size > 1),
        )
        # Non-rank-0 processes get {} back from a distributed val_epoch call
        # (only rank 0 holds the combined-across-ranks metrics).
        if not is_main_process():
            continue
        per_dataset_metrics[name] = metrics

        logger.info(f"Eval results [{name}] — ")
        for key, val in metrics.items():
            logger.info(f"  {key}: {val:<10.4f}")

    # --- Reporting (rank 0 only) --------------------------------------------------
    result = {}
    if is_main_process():
        total_metrics = aggregate_eval_metrics(per_dataset_metrics)
        logger.info("Eval results [total] — ")
        for key, val in total_metrics.items():
            logger.info(f"  {key}: {val:<10.4f}")

        # --- Log locally --------------------------------------------------------
        local_metrics_path = os.path.join(cfg.output_dir, "eval_metrics.json")
        with open(local_metrics_path, "w") as f:
            json.dump({**per_dataset_metrics, "total": total_metrics}, f, indent=4)
        logger.info(f"Saved eval metrics to: {local_metrics_path}")

        # --- Log to W&B -----------------------------------------------------------
        if wandb_run is not None:
            for name, metrics in per_dataset_metrics.items():
                for key, val in metrics.items():
                    wandb_run.log({f"eval_{name}/{key}": val}, step=0)
            for key, val in total_metrics.items():
                wandb_run.log({f"eval_total/{key}": val}, step=0)

            # Seeded sample of cfg.viz_samples val images per dataset (fixed,
            # deterministic set across runs), chunked through forward passes
            # sized by each dataset's own collate/memory-safe eval batch_size.
            for name, loader in per_dataset_loaders:
                logger.info(f"Sampling and logging predictions figure for dataset: {name}")
                sample_and_log_val_figure(
                    model,
                    loader.dataset,
                    device,
                    amp_dtype,
                    wandb_run,
                    global_step=0,
                    num_workers=cfg.num_workers,
                    n_samples=cfg.viz_samples,
                    max_forward_batch=loader.batch_size,
                    seed=cfg.viz_seed,
                    log_key=f"eval_{name}/predictions",
                )
            wandb_run.finish()

        result = {**per_dataset_metrics, "total": total_metrics}

    barrier()
    cleanup_distributed()
    return result


# ===========================================================================
# CLI
# ===========================================================================


def _parse_args() -> EvalConfig:
    p = argparse.ArgumentParser(
        description="Evaluate a CD model (Argos or baseline) on a test dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",
        default="config/argos_foundation_eval.yaml",
        metavar="YAML",
        help="Path to a YAML eval config.  The ``model:`` block and ``val_data:`` "
        "block must be set in the YAML; scalar fields below may override YAML values.",
    )

    p.add_argument("--output-dir", default=None)
    p.add_argument(
        "--pretrained-checkpoint",
        default=None,
        metavar="PATH",
        help="Trained CD checkpoint to load on top of the base backbone "
        "(overrides model.pretrained_checkpoint in the YAML). Accepts either "
        "a training-checkpoint dict or a bare state_dict file.",
    )
    p.add_argument(
        "--baseline-checkpoint",
        default=None,
        metavar="PATH",
        help="Upstream released baseline checkpoint to warm-start from "
        "(overrides model.baseline_checkpoint in the YAML) -- rscd_trainable/"
        "c3po_trainable only. Distinct from --pretrained-checkpoint, which "
        "loads a checkpoint from our own training pipeline instead.",
    )
    p.add_argument("--image-resolution", type=int, default=None)
    p.add_argument(
        "--amp-dtype",
        choices=["auto", "bfloat16", "float16"],
        default=None,
        help="AMP autocast dtype. 'auto' (default) picks bf16 if supported, "
        "else fp16 -- match a specific model's native recipe otherwise "
        "(e.g. vscd_trainable's upstream recipe is float16).",
    )
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--pos-weight", type=float, default=None)
    p.add_argument("--viz-samples", type=int, default=None)
    p.add_argument("--viz-seed", type=int, default=None)

    _viz_grp = p.add_mutually_exclusive_group()
    _viz_grp.add_argument(
        "--save-all-viz",
        dest="save_all_viz",
        action="store_true",
        help="Save a composite figure for every evaluated sample to output_dir/result_viz/.",
    )
    _viz_grp.add_argument(
        "--no-save-all-viz",
        dest="save_all_viz",
        action="store_false",
        help="Do not save per-sample figures to disk (default).",
    )
    p.set_defaults(save_all_viz=None)
    p.add_argument(
        "--result-viz-dir",
        default=None,
        help="Subfolder under output_dir for saved viz figures (default: result_viz).",
    )

    _wandb_grp = p.add_mutually_exclusive_group()
    _wandb_grp.add_argument(
        "--no-wandb",
        dest="use_wandb",
        action="store_false",
        help="Disable W&B logging.",
    )
    _wandb_grp.add_argument(
        "--use-wandb",
        dest="use_wandb",
        action="store_true",
        help="Enable W&B logging (default).",
    )
    p.set_defaults(use_wandb=None)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument(
        "--exp-name", default=None, help="Optional experiment name for output dir."
    )

    p.add_argument(
        "--dump-only",
        action="store_true",
        default=False,
        help="Run the qualitative dump (stage 1 -- see "
        "train_utils/qualitative_dump.py) then exit before the metrics loop. "
        "Implies dump.enabled=true; forces --no-wandb unless --use-wandb is "
        "also passed explicitly.",
    )
    p.add_argument(
        "--dump-dir",
        default=None,
        metavar="DIR",
        help="Overrides dump.dir -- root folder for the qualitative dump tree.",
    )
    p.add_argument(
        "--dump-model-key",
        default=None,
        metavar="KEY",
        help="Overrides dump.model_key -- subfolder name under each scene's pred/.",
    )
    p.add_argument(
        "--dump-indices",
        default=None,
        metavar="I,J,K",
        help="Comma-separated dataset indices to dump instead of the "
        "deterministic seeded pick. Applies to every dataset_specs entry in "
        "this config (the common case -- these configs are single-dataset); "
        "for multi-dataset configs, set dump.sample_indices per dataset "
        "display_name in the YAML instead.",
    )

    args = p.parse_args()

    # --dump-only implies no metrics/W&B logging is wanted -- default to
    # --no-wandb unless the user explicitly passed --use-wandb.
    if args.dump_only and args.use_wandb is None:
        args.use_wandb = False

    overrides: Dict[str, Any] = {}
    mapping = {
        "output_dir": args.output_dir,
        "image_resolution": args.image_resolution,
        "amp_dtype": args.amp_dtype,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pos_weight": args.pos_weight,
        "viz_samples": args.viz_samples,
        "viz_seed": args.viz_seed,
        "save_all_viz": args.save_all_viz,
        "result_viz_dir": args.result_viz_dir,
        "use_wandb": args.use_wandb,
        "wandb_project": args.wandb_project,
        "wandb_run_name": args.wandb_run_name,
        "exp_name": args.exp_name,
    }
    for key, val in mapping.items():
        if val is not None:
            overrides[key] = val

    cfg = load_config(
        args.config, overrides, EvalConfig
    )
    if args.pretrained_checkpoint is not None:
        cfg.model["pretrained_checkpoint"] = args.pretrained_checkpoint
    if args.baseline_checkpoint is not None:
        cfg.model["baseline_checkpoint"] = args.baseline_checkpoint

    if args.dump_only:
        cfg.dump["enabled"] = True
        cfg.dump["dump_only"] = True
    if args.dump_dir is not None:
        cfg.dump["dir"] = args.dump_dir
    if args.dump_model_key is not None:
        cfg.dump["model_key"] = args.dump_model_key
    if args.dump_indices is not None:
        cfg.dump["indices"] = [int(x) for x in args.dump_indices.split(",") if x.strip()]
    return cfg


if __name__ == "__main__":
    evaluate(_parse_args())
