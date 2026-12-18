"""Train a change-detection model (Argos or a registered baseline) from a YAML config.

    python vggt_omega_training/train_cd.py --config config/argos_foundation_train.yaml [--lr 1e-4 --no-wandb]
    torchrun --standalone --nproc_per_node=2 vggt_omega_training/train_cd.py --config <yaml>

Scalar CLI flags override the YAML (CLI > YAML > default); dataset blocks are set in the YAML.
The backbone is frozen unless ``model.unfreeze_all`` is set. Runs single-GPU or DDP unchanged.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

# Make sure vggt-omega root is on the path when running directly
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vggt_omega_training.loss import MultitaskLoss
from vggt_omega_training.train_utils.dataloader_construction import (
    build_eval_loaders,
    build_train_loaders,
)
from vggt_omega_training.train_utils.interleave import interleave_by_sample_count
from vggt_omega_training.train_utils.dist_utils import (
    barrier,
    broadcast_object,
    cleanup_distributed,
    is_main_process,
    setup_distributed,
)
from vggt_omega_training.train_utils.evaluation import (
    aggregate_eval_metrics,
    val_epoch,
)
from vggt_omega_training.train_utils.general import (
    EarlyStopper,
    build_optimizer,
    clip_gradients,
    cosine_schedule_with_warmup,
    load_checkpoint,
    load_config,
    model_accepts_match_index,
    save_checkpoint,
    set_seed,
)
from vggt_omega_training.train_utils.log_utils import (
    init_wandb,
    sample_and_log_val_figure,
)
from vggt_omega_training.train_utils.model_construction import build_model

logger = logging.getLogger(__name__)


# ===========================================================================
# Configuration
# ===========================================================================


@dataclass
class TrainConfig:
    # model — mirrors the YAML ``model:`` block.
    # For argos: {name, checkpoint, unfreeze_all}
    model: Dict = field(default_factory=dict)

    # paths
    output_dir: str = "runs"

    # data resolution
    image_resolution: int = 512
    # Resolution at which val metrics are computed (predictions are resized before
    # scoring); None means image_resolution.
    eval_resolution: Optional[int] = None

    # Train/val dataset blocks: {dataset_specs: [{name, kwargs}], common_config, weights,
    # inside_random}, the ComposedDataset arguments.
    train_data: Dict = field(default_factory=dict)
    val_data: Dict = field(default_factory=dict)

    # data loading
    batch_size: int = 4
    num_workers: int = 4
    # Host-memory levers for the loaders: large-N video batches with pinned memory and
    # prefetching can exhaust host RAM; use pin_memory: false / prefetch_factor: 1 there.
    pin_memory: bool = True
    prefetch_factor: int = 2
    # Autocast dtype for train and val; "auto" picks bf16 if supported, else fp16.
    # vscd_trainable uses float16 to match its upstream recipe.
    amp_dtype: str = "auto"  # "auto" | "bfloat16" | "float16"
    # Max frames per GPU per training batch; the dynamic sampler sets batch size =
    # floor(max_img_per_gpu / N). Required for training (batch_size only sizes eval).
    max_img_per_gpu: Optional[int] = None
    # Candidate frame counts for the video (non-paired) training loader, e.g. [8, 16, 32].
    # Required when train_data has video datasets; the paired loader always uses N=2.
    image_nums: Optional[List[int]] = None
    # Draw video-bucket samples randomly with replacement (ComposedDataset inside_random).
    video_inside_random: bool = False

    # loss
    pos_weight: float = 5.0  # weight for positive (changed) pixels

    # optimiser
    lr: float = 5e-5
    weight_decay: float = 0.05
    grad_clip: float = 1.0

    # schedule
    epochs: int = 20
    warmup_frac: float = 0.05  # fraction of total steps for LR warm-up

    # Seeds random/numpy/torch at the start of train().
    seed: int = 42

    # logging / checkpointing
    log_every: int = 50  # steps
    save_every: Optional[int] = None  # epochs; None disables periodic epoch saves
    save_top_k: int = None  # number of best checkpoints (by val f1) to keep
    val_every: int = 1  # epochs
    resume: Optional[str] = None

    # Early stopping: stop when none of early_stop_monitor (names from EARLY_STOP_METRICS:
    # "loss", "f1") improves for `patience` validation rounds; patience <= 0 disables it.
    patience: int = 10
    early_stop_min_delta: float = 0.0
    early_stop_monitor: List[str] = field(default_factory=lambda: ["f1"])

    # W&B
    use_wandb: bool = True
    wandb_project: str = "vggt-omega/changesim"
    wandb_run_name: Optional[str] = None

    # W&B prediction figure: a fixed, seeded set of val images, the same across epochs.
    viz_samples: int = 8  # number of val images to include in the W&B predictions figure
    viz_seed: int = 42  # fixes which val images are sampled, for cross-run/epoch comparability

    # After training, re-evaluate the best checkpoint (or ckpt_final.pt) on every val
    # dataset and log to a separate "<wandb_project>-eval" W&B project.
    final_eval: bool = True

    # for file name
    exp_name: Optional[str] = None

    # distributed (DDP) — only relevant when launched via torchrun; see
    # vggt_omega_training/train_utils/dist_utils.py. Single-process runs ignore these.
    ddp_backend: str = "nccl"
    # Must stay True: proj_conf (change_conf) never gets a gradient, so DDP would hang
    # waiting for it with find_unused_parameters=False.
    ddp_find_unused_parameters: bool = True
    ddp_broadcast_buffers: bool = False
    ddp_timeout_mins: int = 30


# ===========================================================================
# Main training loop
# ===========================================================================


def train(cfg: TrainConfig) -> None:
    # eval_resolution defaults to image_resolution (no resize) when unset.
    if cfg.eval_resolution is None:
        cfg.eval_resolution = cfg.image_resolution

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
        logger.info(f"DDP: world_size={world_size} rank={rank} local_rank={local_rank}")

    # --- Reproducibility ----------------------------------------------------------
    # Offset the global seed by rank so augmentation differs per rank; the dynamic sampler
    # keeps cfg.seed so all ranks draw the same batch shapes (otherwise DDP desyncs).
    set_seed(cfg.seed + rank)

    # --- W&B run (rank 0 only) --------------------------------------------------
    wandb_run = init_wandb(cfg) if is_main_process() else None
    # --- Output directory --------------------------------------------------------
    if cfg.output_dir is None:
        raise ValueError("Output directly not set, don't know where to save weights!")

    if is_main_process():
        if wandb_run is not None:
            cfg.output_dir = os.path.join(cfg.output_dir, "train", wandb_run.dir.split("/")[-2] + "_" + wandb_run.name)
            wandb_run.config.update({"output_dir": cfg.output_dir}, allow_val_change=True)
        else:
            from datetime import datetime

            local_name = cfg.exp_name if cfg.exp_name else "local_train"
            now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            cfg.output_dir = os.path.join(cfg.output_dir, f"train/{now_str}_{local_name}")

    # Rank 0 derives output_dir from its own wandb run name; broadcast so every
    # rank agrees (other ranks never touch wandb / the timestamp branch above).
    cfg.output_dir = broadcast_object(cfg.output_dir, src=0)

    if is_main_process():
        logger.info(f"Output directory: {cfg.output_dir}")
        os.makedirs(cfg.output_dir, exist_ok=True)
        # save the config to the output dir for reproducibility
        config_path = os.path.join(cfg.output_dir, "train_config.yaml")
        with open(config_path, "w") as f:
            yaml.dump(cfg.__dict__, f)
    barrier()

    if cfg.amp_dtype == "auto":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif cfg.amp_dtype == "bfloat16":
        amp_dtype = torch.bfloat16
    elif cfg.amp_dtype == "float16":
        amp_dtype = torch.float16
    else:
        raise ValueError(f"cfg.amp_dtype must be 'auto', 'bfloat16', or 'float16', got {cfg.amp_dtype!r}")
    logger.info(f"Device: {device}, AMP dtype: {amp_dtype} (cfg.amp_dtype={cfg.amp_dtype})")

    # Resolve unfreeze_all once from the model block for use throughout training.
    unfreeze_all = bool(cfg.model.get("unfreeze_all", False))

    # --- Data and model construction ---------------------------------------------
    # Separate paired (N=2) and video (variable N) loaders; either may be None. Their
    # per-epoch streams are combined with interleave_by_sample_count.
    paired_dl, video_dl = build_train_loaders(cfg)
    # One crop-free val loader per val_data dataset, sharded across ranks under DDP.
    per_dataset_loaders = build_eval_loaders(cfg, rank=rank, world_size=world_size)
    # `module` is the unwrapped model (submodule access, checkpointing, val);
    # `model` is what forward/backward runs through (the DDP wrapper if distributed).
    module = build_model(cfg, device)
    model = module
    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            module,
            device_ids=[local_rank],
            find_unused_parameters=cfg.ddp_find_unused_parameters,
            broadcast_buffers=cfg.ddp_broadcast_buffers,
        )
        logger.info(
            f"Wrapped model in DDP (find_unused_parameters={cfg.ddp_find_unused_parameters}, "
            f"broadcast_buffers={cfg.ddp_broadcast_buffers})."
        )
    logger.info(
        f"max_img_per_gpu={cfg.max_img_per_gpu} (per-GPU) across {world_size} GPU(s). "
        f"Actual per-GPU batch size is chosen by DynamicBatchSampler at "
        f"floor(max_img_per_gpu / N) — see build_train_loaders' log lines for the "
        f"resolved paired/video values."
    )

    # --- Loss, optimizer, scheduler ---------------------------------------------
    # Models may provide build_loss/build_optimizer/build_scheduler to use their native
    # recipe (e.g. RSCD's CE + Adam); otherwise the Argos defaults apply.
    if hasattr(module, "build_loss"):
        loss_fn = module.build_loss()
    else:
        loss_fn = MultitaskLoss(
            change={"weight": 1.0, "pos_weight": cfg.pos_weight},
            # camera / depth / point: None → dormant (add when GT keys available)
        )

    if hasattr(module, "build_optimizer"):
        optimizer = module.build_optimizer(cfg)
    else:
        optimizer = build_optimizer(
            module, lr=cfg.lr, weight_decay=cfg.weight_decay, trainable_only=not unfreeze_all
        )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    # Estimated steps per epoch (sum of both loaders) for the LR schedule; the actual
    # count from interleave_by_sample_count can differ slightly.
    steps_per_epoch = (
        len(paired_dl.batch_sampler) if paired_dl is not None else 0
    ) + (len(video_dl.batch_sampler) if video_dl is not None else 0)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_frac)
    if hasattr(module, "build_scheduler"):
        scheduler = module.build_scheduler(optimizer, total_steps, warmup_steps)
    else:
        scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # --- Resume from checkpoint ------------------------------------------------
    start_epoch = 0
    global_step = 0
    if cfg.resume:
        ckpt = load_checkpoint(
            cfg.resume,
            module,
            optimizer,
            strict=False,
            scheduler=scheduler,
            scaler=scaler,
        )
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("step", 0)
        if "scheduler" not in ckpt:
            # Older checkpoint without saved scheduler state — fast-forward the
            # freshly-built scheduler so the LR still lands on the correct point
            # of the warmup/cosine curve instead of restarting from step 0.
            logger.warning(
                "Checkpoint has no scheduler state; fast-forwarding scheduler "
                f"by {global_step} steps instead."
            )
            for _ in range(global_step):
                scheduler.step()
        logger.info(
            f"Resumed from {cfg.resume} at epoch {start_epoch}, step {global_step}."
        )

    # --- Main training loop ------------------------------------------------------
    # Each entry: (f1, epoch, metrics, path) — kept sorted ascending by f1.
    # `path` is the checkpoint's current on-disk path (renamed as ranks shift).
    best_ckpts: list = []
    stopper = EarlyStopper(cfg.patience, cfg.early_stop_min_delta, cfg.early_stop_monitor)
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        # Keep frozen submodules in eval mode even during a train() call.
        # Access via `module` (the unwrapped model) — these submodule names
        # don't exist on a DistributedDataParallel wrapper.
        if not unfreeze_all:
            for name in (
                "aggregator",
                "camera_head",
                "dense_head",
                "text_alignment_head",
            ):
                m = getattr(module, name, None)
                if m is not None:
                    m.eval()

        paired_loader = paired_dl.get_loader(epoch) if paired_dl is not None else None
        video_loader = video_dl.get_loader(epoch) if video_dl is not None else None
        # Per-rank sample totals for the interleave schedule and the progress bars.
        total_paired = len(paired_dl.sampler) if paired_dl is not None else 0
        total_video = len(video_dl.sampler) if video_dl is not None else 0
        total_local_samples = total_paired + total_video

        epoch_loss = 0.0
        epoch_steps = 0
        # One progress bar per bucket that is present this epoch.
        pbars = {}
        if total_paired > 0:
            pbars["paired"] = tqdm(
                total=total_paired,
                desc=f"Ep {epoch:02d} paired",
                unit="sample",
                position=0,
                disable=not is_main_process(),
            )
        if total_video > 0:
            pbars["video"] = tqdm(
                total=total_video,
                desc=f"Ep {epoch:02d} video",
                unit="sample",
                position=1,
                disable=not is_main_process(),
            )
        batch_iter = interleave_by_sample_count(
            paired_loader, total_paired, video_loader, total_video,
            label_a="paired", label_b="video",
        )
        for source, batch in batch_iter:
            epoch_steps += 1
            images = batch["images"].to(device, non_blocking=True)
            batch = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                # Session-A frame count for the cross-session split (from session_boundaries).
                fwd_kwargs = {"num_session_a": batch.get("num_session_a")}
                # Cross-session pairing for paired-image baselines. Check `module`, not the DDP
                # wrapper, whose forward accepts any kwargs.
                if model_accepts_match_index(module) and batch.get("match_index") is not None:
                    fwd_kwargs["match_index"] = batch["match_index"]
                preds = model(images, **fwd_kwargs)
                loss_dict = loss_fn(preds, batch)
                loss = loss_dict["objective"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Gradients are already all-reduced here. clip_target() lets a model choose what to
            # clip (default: Argos's change_head).
            clip_target = (
                module.clip_target() if hasattr(module, "clip_target")
                else module.change_head
            )
            grad_norm = clip_gradients(clip_target, max_norm=cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_val = loss_dict["loss_change"].item()
            epoch_loss += loss_val
            global_step += 1

            lr_now = optimizer.param_groups[0]["lr"]
            batch_size, num_images = images.shape[0], images.shape[1]
            pbars[source].set_postfix(
                loss=f"{loss_val:.4f}",
                lr=f"{lr_now:.1e}",
                B=batch_size,
                N=num_images,
            )
            pbars[source].update(batch_size)

            if global_step % cfg.log_every == 0:
                if is_main_process():
                    tqdm.write(
                        f"[ep {epoch:02d} step {global_step:06d}] "
                        f"loss_change={loss_val:.4f}  "
                        f"lr={lr_now:.2e}  grad_norm={grad_norm:.3f}"
                    )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/loss_change": loss_val,
                            "train/lr": lr_now,
                            "train/grad_norm": grad_norm,
                        },
                        step=global_step,
                    )

        for p in pbars.values():
            p.close()
        avg_loss = epoch_loss / max(epoch_steps, 1)
        logger.info(f"Epoch {epoch:02d} — avg loss_change={avg_loss:.4f}")
        if wandb_run is not None:
            wandb_run.log(
                {"train/epoch_loss": avg_loss, "epoch": epoch}, step=global_step
            )

        # --- Validation (distributed across all ranks) --------------------------------
        # Every rank must call val_epoch (it runs collectives); only rank 0 gets metrics.
        # Pass the unwrapped `module`, not the DDP wrapper.
        if (epoch + 1) % cfg.val_every == 0:
            # One independent val_epoch pass per dataset (no mixing) — mirrors
            # eval_cd.py so both scripts report identical per-dataset + aggregate
            # metrics.
            per_dataset_metrics: Dict[str, Dict[str, float]] = {}
            for name, loader in per_dataset_loaders:
                if is_main_process():
                    logger.info(f"Running val_epoch on dataset [{name}]...")
                ds_metrics = val_epoch(
                    module,
                    loader,
                    loss_fn,
                    device,
                    amp_dtype,
                    eval_resolution=cfg.eval_resolution,
                    distributed=(world_size > 1),
                )
                if is_main_process():
                    per_dataset_metrics[name] = ds_metrics
                    logger.info(f"Eval results [{name}] — ")
                    for key, val in ds_metrics.items():
                        logger.info(f"  {key}: {val:<10.4f}")

            if is_main_process():
                metrics = aggregate_eval_metrics(per_dataset_metrics)
                logger.info(f"Eval results [total] — ")
                for key, val in metrics.items():
                    logger.info(f"  {key}: {val:<10.4f}")

                # --- Log locally ----------------------------------------------------------
                local_metrics_path = os.path.join(cfg.output_dir, "eval_metrics.json")
                with open(local_metrics_path, "w") as f:
                    json.dump({**per_dataset_metrics, "total": metrics}, f, indent=4)
                logger.info(f"Saved eval metrics to: {local_metrics_path}")

                # --- Log to W&B -----------------------------------------------------------
                if wandb_run is not None:
                    for name, ds_metrics in per_dataset_metrics.items():
                        for key, val in ds_metrics.items():
                            wandb_run.log({f"eval_{name}/{key}": val}, step=global_step)
                    for key, val in metrics.items():
                        wandb_run.log({f"eval_total/{key}": val}, step=global_step)

                    # Seeded, fixed set of viz_samples images per dataset.
                    for name, loader in per_dataset_loaders:
                        sample_and_log_val_figure(
                            module,
                            loader.dataset,
                            device,
                            amp_dtype,
                            wandb_run,
                            global_step=global_step,
                            num_workers=cfg.num_workers,
                            n_samples=cfg.viz_samples,
                            max_forward_batch=loader.batch_size,
                            seed=cfg.viz_seed,
                            log_key=f"eval_{name}/predictions",
                        )

            # val_epoch switched every rank to eval(); restore train mode and re-freeze.
            model.train()
            if not unfreeze_all:
                for name in (
                    "aggregator",
                    "camera_head",
                    "dense_head",
                    "text_alignment_head",
                ):
                    m = getattr(module, name, None)
                    if m is not None:
                        m.eval()

        # Keeps rank-0 checkpointing in step with the other ranks.
        barrier()

        # --- Checkpointing (rank 0 only) ---------------------------------------------
        # should_stop defaults to False so every rank has a value to broadcast.
        should_stop = False
        if is_main_process():
            ckpt_path = os.path.join(cfg.output_dir, f"ckpt_latest.pt")
            save_checkpoint(
                ckpt_path,
                module,
                optimizer,
                global_step,
                epoch,
                scheduler=scheduler,
                scaler=scaler,
            )

            if (epoch + 1) % cfg.val_every == 0:
                f1 = metrics["val_per_image_f1_macro"]

                should_stop = stopper.update(metrics)
                if should_stop:
                    logger.info(
                        f"Early stopping: no improvement in monitored metrics "
                        f"{stopper.monitor} for {stopper.num_bad_rounds} "
                        f"validation rounds (patience={cfg.patience}, "
                        f"best={stopper.best})."
                    )

                if cfg.save_top_k and cfg.save_top_k > 0 and (
                    len(best_ckpts) < cfg.save_top_k or f1 > best_ckpts[0][0]
                ):
                    # Save the newly-admitted checkpoint under a temporary epoch-only
                    # name; it gets renamed to its rank-based name below.
                    tmp_path = os.path.join(cfg.output_dir, f"ckpt_best_ep{epoch:04d}.pt")
                    save_checkpoint(
                        tmp_path,
                        module,
                        optimizer,
                        global_step,
                        epoch,
                        scheduler=scheduler,
                        scaler=scaler,
                    )
                    best_ckpts.append((f1, epoch, metrics, tmp_path))
                    best_ckpts.sort(key=lambda x: x[0])
                    while len(best_ckpts) > cfg.save_top_k:
                        _, _, _, stale_path = best_ckpts.pop(0)
                        if os.path.exists(stale_path):
                            os.remove(stale_path)

                    # Re-rank survivors best-first and rename via temp names so one rename
                    # cannot overwrite another survivor's file.
                    ranked = sorted(best_ckpts, key=lambda x: x[0], reverse=True)
                    interim = []
                    for i, (rf1, rep, rmetrics, rpath) in enumerate(ranked):
                        tmp_final = rpath + f".tmp{i}"
                        os.rename(rpath, tmp_final)
                        interim.append((rf1, rep, rmetrics, tmp_final))

                    topk_metrics = {}
                    best_ckpts = []
                    for ckpt_rank, (rf1, rep, rmetrics, rpath) in enumerate(interim, start=1):
                        final_path = os.path.join(
                            cfg.output_dir, f"ckpt_best_top{ckpt_rank}_ep{rep:04d}.pt"
                        )
                        os.rename(rpath, final_path)
                        best_ckpts.append((rf1, rep, rmetrics, final_path))
                        key = f"top{ckpt_rank}_ep{rep:04d}"
                        topk_metrics[key] = rmetrics

                    topk_metrics_path = os.path.join(
                        cfg.output_dir, "eval_metrics_topk.json"
                    )
                    with open(topk_metrics_path, "w") as f:
                        json.dump(topk_metrics, f, indent=4)

            if cfg.save_every is not None and (epoch + 1) % cfg.save_every == 0:
                ckpt_path = os.path.join(cfg.output_dir, f"ckpt_ep{epoch:04d}.pt")
                save_checkpoint(
                    ckpt_path,
                    module,
                    optimizer,
                    global_step,
                    epoch,
                    scheduler=scheduler,
                    scaler=scaler,
                )
        barrier()

        # Broadcast the early-stop decision (computed on rank 0 only, above) so
        # every rank exits the loop together -- diverging here would desync the
        # DDP-wrapped model's next forward/backward or the final-eval collectives.
        should_stop = broadcast_object(should_stop, src=0)
        if should_stop:
            break

    # Final checkpoint (rank 0 only)
    if is_main_process():
        save_checkpoint(
            os.path.join(cfg.output_dir, "ckpt_final.pt"),
            module,
            optimizer,
            global_step,
            cfg.epochs - 1,
            scheduler=scheduler,
            scaler=scaler,
        )
        logger.info("Training complete.")
        if wandb_run is not None:
            wandb_run.finish()
    barrier()

    # --- Final evaluation (best checkpoint, separate W&B project) ----------------
    # Runs on every rank (val_epoch uses collectives). Uses the in-loop val recipe rather
    # than evaluate(), which would re-initialize the process group.
    if cfg.final_eval:
        best_path = None
        if is_main_process():
            if best_ckpts:
                # best_ckpts is sorted ascending by f1; top-1 is the last entry.
                best_path = sorted(best_ckpts, key=lambda x: x[0])[-1][3]
                logger.info(f"Final eval: loading best checkpoint {best_path}")
            else:
                best_path = os.path.join(cfg.output_dir, "ckpt_final.pt")
                logger.warning(
                    "Final eval: no validated checkpoints in best_ckpts "
                    f"(save_top_k unset/0 or val never ran) -- falling back to "
                    f"{best_path}."
                )
        # Broadcast so every rank loads the identical checkpoint file.
        best_path = broadcast_object(best_path, src=0)

        ckpt = load_checkpoint(best_path, module, strict=False)
        logger.info(
            f"Final eval: loaded checkpoint from epoch {ckpt.get('epoch')}, "
            f"step {ckpt.get('step')}."
        )

        eval_run = None
        if is_main_process() and cfg.use_wandb:
            cfg_eval = copy.copy(cfg)
            cfg_eval.wandb_project = f"{cfg.wandb_project}-eval"
            cfg_eval.wandb_run_name = (
                f"{wandb_run.name}-eval" if wandb_run is not None else cfg.wandb_run_name
            )
            eval_run = init_wandb(cfg_eval)

        per_dataset_metrics: Dict[str, Dict[str, float]] = {}
        for name, loader in per_dataset_loaders:
            if is_main_process():
                logger.info(f"Final eval: running val_epoch on dataset [{name}]...")
            ds_metrics = val_epoch(
                module,
                loader,
                loss_fn,
                device,
                amp_dtype,
                eval_resolution=cfg.eval_resolution,
                distributed=(world_size > 1),
            )
            if is_main_process():
                per_dataset_metrics[name] = ds_metrics
                logger.info(f"Final eval results [{name}] — ")
                for key, val in ds_metrics.items():
                    logger.info(f"  {key}: {val:<10.4f}")

        if is_main_process():
            total_metrics = aggregate_eval_metrics(per_dataset_metrics)
            logger.info("Final eval results [total] — ")
            for key, val in total_metrics.items():
                logger.info(f"  {key}: {val:<10.4f}")

            final_metrics_path = os.path.join(cfg.output_dir, "final_eval_metrics.json")
            with open(final_metrics_path, "w") as f:
                json.dump({**per_dataset_metrics, "total": total_metrics}, f, indent=4)
            logger.info(f"Saved final eval metrics to: {final_metrics_path}")

            if eval_run is not None:
                for name, ds_metrics in per_dataset_metrics.items():
                    for key, val in ds_metrics.items():
                        eval_run.log({f"eval_{name}/{key}": val}, step=0)
                for key, val in total_metrics.items():
                    eval_run.log({f"eval_total/{key}": val}, step=0)

                for name, loader in per_dataset_loaders:
                    sample_and_log_val_figure(
                        module,
                        loader.dataset,
                        device,
                        amp_dtype,
                        eval_run,
                        global_step=0,
                        num_workers=cfg.num_workers,
                        n_samples=cfg.viz_samples,
                        max_forward_batch=loader.batch_size,
                        seed=cfg.viz_seed,
                        log_key=f"eval_{name}/predictions",
                    )
                eval_run.finish()
        barrier()

    cleanup_distributed()


# ===========================================================================
# CLI
# ===========================================================================


def _parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(
        description="Train Argos on one or more CD datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",
        default="config/argos_foundation_train.yaml",
        metavar="YAML",
        help="Path to a YAML config file.  CLI scalar flags below override YAML values. "
        "Dataset specs (train_data / val_data) must be set in the YAML.",
    )

    # Scalar overrides — all optional (None = "not set by user").
    # Dataset blocks and model block are not overridable via CLI; edit the YAML instead.
    p.add_argument("--output-dir", default=None)
    p.add_argument("--image-resolution", type=int, default=None)
    p.add_argument(
        "--eval-resolution",
        type=int,
        default=None,
        help="Resize metrics to this resolution in val_epoch. Defaults to image_resolution.",
    )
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
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--warmup-frac", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--save-top-k", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Stop after this many validation rounds with no improvement in "
        "any --early-stop-monitor metric. -1 disables early stopping.",
    )
    p.add_argument(
        "--early-stop-monitor",
        nargs="+",
        default=None,
        metavar="METRIC",
        help="Metric names to monitor for early stopping, from "
        "EARLY_STOP_METRICS (train_utils/general.py) -- e.g. "
        "--early-stop-monitor f1, or --early-stop-monitor loss f1.",
    )
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--pretrained-checkpoint",
        default=None,
        metavar="PATH",
        help="Trained CD checkpoint to initialize from (overrides "
        "model.pretrained_checkpoint in the YAML) -- weights only, with a "
        "fresh optimizer/LR schedule/epoch 0, for fine-tuning. Accepts "
        "either a training-checkpoint dict or a bare state_dict file. "
        "Unlike --resume, which also restores optimizer/scheduler/scaler/"
        "epoch to continue an interrupted run.",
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
    p.add_argument(
        "--exp-name", default=None, help="Optional experiment name for output dir."
    )

    # W&B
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
    p.set_defaults(use_wandb=None)  # None = "not set by user"
    p.add_argument(
        "--wandb-project", default=None, help="W&B project in 'entity/project' form."
    )
    p.add_argument(
        "--wandb-run-name", default=None, help="Optional W&B run display name."
    )

    # Final eval
    _final_eval_grp = p.add_mutually_exclusive_group()
    _final_eval_grp.add_argument(
        "--final-eval",
        dest="final_eval",
        action="store_true",
        help="After training, eval the best checkpoint and log to "
        "'<wandb_project>-eval' (default).",
    )
    _final_eval_grp.add_argument(
        "--no-final-eval",
        dest="final_eval",
        action="store_false",
        help="Skip the end-of-training final evaluation pass.",
    )
    p.set_defaults(final_eval=None)  # None = "not set by user"

    args = p.parse_args()

    # Collect only flags the user explicitly set (not-None)
    overrides: Dict[str, Any] = {}
    mapping = {
        "output_dir": args.output_dir,
        "image_resolution": args.image_resolution,
        "eval_resolution": args.eval_resolution,
        "amp_dtype": args.amp_dtype,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pos_weight": args.pos_weight,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "epochs": args.epochs,
        "warmup_frac": args.warmup_frac,
        "seed": args.seed,
        "log_every": args.log_every,
        "save_every": args.save_every,
        "save_top_k": args.save_top_k,
        "val_every": args.val_every,
        "patience": args.patience,
        "early_stop_monitor": args.early_stop_monitor,
        "resume": args.resume,
        "use_wandb": args.use_wandb,
        "wandb_project": args.wandb_project,
        "wandb_run_name": args.wandb_run_name,
        "exp_name": args.exp_name,
        "final_eval": args.final_eval,
    }
    for key, val in mapping.items():
        if val is not None:
            overrides[key] = val

    cfg = load_config(
        args.config, overrides, TrainConfig
    )
    if args.pretrained_checkpoint is not None:
        cfg.model["pretrained_checkpoint"] = args.pretrained_checkpoint
    if args.baseline_checkpoint is not None:
        cfg.model["baseline_checkpoint"] = args.baseline_checkpoint
    return cfg


if __name__ == "__main__":
    train(_parse_args())
