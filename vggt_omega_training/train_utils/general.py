# Some code adapted from VGGT

"""Numerical-stability helpers, YAML config loading, optimizer/scheduler
construction, gradient clipping, and checkpoint save/load."""

from __future__ import annotations

import inspect
import logging
import math
import random
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, Type

import numpy as np
import torch
import torch.nn as nn
import yaml

from vggt_omega.models.cd_state import (
    load_trained_state_dict,
    pretrained_modules_trainable,
    trained_state_dict,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model-dispatch helpers
# ---------------------------------------------------------------------------

# Per-class cache: forward()'s signature is static for a given class, so this
# is computed once per model type, not once per call.
_NUM_SESSION_A_CACHE: Dict[type, bool] = {}


def model_accepts_num_session_a(model: nn.Module) -> bool:
    """Whether ``model.forward`` accepts ``num_session_a`` (or ``**kwargs``), cached per type.

    Older eval-only baseline wrappers take ``images`` only, so callers check before passing it.
    """
    cls = type(model)
    cached = _NUM_SESSION_A_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(model.forward)
        accepts = "num_session_a" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts = False
    _NUM_SESSION_A_CACHE[cls] = accepts
    return accepts


# Separate cache from _NUM_SESSION_A_CACHE — a model could in principle accept
# one kwarg but not the other (duck-typed independently).
_MATCH_INDEX_CACHE: Dict[type, bool] = {}


def model_accepts_match_index(model: nn.Module) -> bool:
    """Whether ``model.forward`` accepts ``match_index`` (or ``**kwargs``), cached per type.

    Only paired-image baselines (``PairedVideoAdapter``) consume the view-match index.
    """
    cls = type(model)
    cached = _MATCH_INDEX_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(model.forward)
        accepts = "match_index" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts = False
    _MATCH_INDEX_CACHE[cls] = accepts
    return accepts


# Separate cache again — same rationale as _MATCH_INDEX_CACHE.
_FRAME_PATHS_CACHE: Dict[type, bool] = {}


def model_accepts_frame_paths(model: nn.Module) -> bool:
    """Whether ``model.forward`` accepts ``frame_paths`` (or ``**kwargs``), cached per type.

    Used by models that re-read the original images (the SceneDiff zero-shot baseline).
    """
    cls = type(model)
    cached = _FRAME_PATHS_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(model.forward)
        accepts = "frame_paths" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts = False
    _FRAME_PATHS_CACHE[cls] = accepts
    return accepts

# ---------------------------------------------------------------------------
# Numerical stability
# ---------------------------------------------------------------------------


def check_and_fix_inf_nan(
    tensor: torch.Tensor,
    name: str = "tensor",
    hard_max: float | None = 1e4,
) -> torch.Tensor:
    """Replace NaN/Inf with zeros (and optionally clamp)."""
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        logger.warning(f"NaN/Inf detected in {name}, replacing with 0.")
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if hard_max is not None:
        tensor = tensor.clamp(min=-hard_max, max=hard_max)
    return tensor

# ===========================================================================
# YAML config loading (config-class-agnostic)
# ===========================================================================


def load_config(
    config_path: str | Path,
    overrides: Dict[str, Any],
    config_cls: Type,
) -> Any:
    """Load a YAML config into ``config_cls``, applying CLI overrides (CLI > YAML > default).

    Args:
        config_path: YAML file whose keys must be fields of ``config_cls``.
        overrides: ``{field: value}`` for CLI flags that were set.
        config_cls: Dataclass to instantiate.
    """
    valid_keys = {f.name for f in fields(config_cls)}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as fh:
        loaded = yaml.safe_load(fh) or {}
    unknown = set(loaded) - valid_keys
    if unknown:
        raise ValueError(
            f"Unknown keys in {path}: {sorted(unknown)}.\n"
            f"Valid keys: {sorted(valid_keys)}"
        )
    yaml_values = {k: v for k, v in loaded.items() if v is not None}

    merged: Dict[str, Any] = {}
    for f in fields(config_cls):
        if f.name in overrides:
            merged[f.name] = overrides[f.name]
        elif f.name in yaml_values:
            merged[f.name] = yaml_values[f.name]

    cfg = config_cls(**merged)

    # Validate dataset blocks when they exist on the config class.
    # train_data is optional (eval-only configs omit it).
    # val_data is always required when present on the config class.
    if hasattr(cfg, "val_data") and not (cfg.val_data or {}).get("dataset_specs"):
        raise ValueError(
            "val_data.dataset_specs is required.  "
            "Set it in the YAML config under the 'val_data:' block."
        )
    return cfg

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Seed random, numpy and torch (CPU and CUDA).

    cuDNN determinism is not forced: some ChangeHead backward kernels have no deterministic version.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Optimizer + cosine-with-warmup scheduler
# ---------------------------------------------------------------------------


def build_optimizer(
    model: nn.Module,
    lr: float = 5e-5,
    weight_decay: float = 0.05,
    trainable_only: bool = True,
) -> torch.optim.AdamW:
    """AdamW over trainable parameters, with optional weight-decay exclusion
    for 1-D parameters (biases, LayerNorm, etc.)."""
    if trainable_only:
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = list(model.parameters())

    # Split into decay / no-decay groups (standard practice)
    decay, no_decay = [], []
    for p in params:
        if p.ndim == 1:
            no_decay.append(p)
        else:
            decay.append(p)

    param_groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 1e-3,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup + cosine decay, returning a LambdaLR scheduler."""
    base_lr = optimizer.param_groups[0]["lr"]
    min_lr = base_lr * min_lr_ratio

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            # Linear warm-up: 0 → 1.0 multiplier
            return float(current_step) / max(1, num_warmup_steps)
        # Cosine decay
        progress = float(current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        # Scale so lr goes from base_lr down to min_lr
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------


def clip_gradients(
    model: nn.Module,
    max_norm: float = 1.0,
    module_prefix: str = "",
) -> float:
    """Clip gradients of ``model`` parameters; return the pre-clip global norm."""
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    return float(total_norm)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    extra: dict | None = None,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> None:
    """Save model + optimizer (+ optional scheduler/scaler) state to *path*."""
    # Save the unwrapped module so keys have no "module." prefix (loads on single GPU).
    model_to_save = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    if hasattr(model_to_save, "PRETRAINED_MODULES"):
        # CD models: only the weights trained on top of the frozen backbone (see cd_state.py).
        state = trained_state_dict(
            model_to_save, include_pretrained=pretrained_modules_trainable(model_to_save)
        )
    else:
        state = model_to_save.state_dict()
    ckpt = {
        "model": state,
        "optimizer": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
    }
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)
    logger.info(f"Checkpoint saved to {path} (step={step}, epoch={epoch})")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    strict: bool = True,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> dict:
    """Load a training checkpoint (or a bare state_dict) and restore optimizer/scheduler/scaler.

    Returns the checkpoint dict (a bare state_dict is wrapped as ``{"model": ...}``) so callers
    can read ``epoch``/``step``.
    """
    raw = torch.load(path, map_location="cpu")
    model_key = "model" if isinstance(raw, dict) and isinstance(raw.get("model"), dict) else (
        "state_dict" if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict) else None
    )
    if model_key is not None:
        logger.info(f"Loading training checkpoint from {path} (key='{model_key}').")
        ckpt = dict(raw)
        ckpt["model"] = raw[model_key]
    else:
        logger.info(f"Loading bare state_dict from {path} (no 'model'/'state_dict' wrapper key).")
        ckpt = {"model": raw}
    if hasattr(model, "PRETRAINED_MODULES"):
        # CD models: always the strict CD-checkpoint check, regardless of `strict`.
        load_trained_state_dict(model, ckpt["model"])
        missing, unexpected = [], []
    else:
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=strict)
    if missing:
        logger.warning(f"Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
    if not strict:
        # Zero overlapping keys means the wrong checkpoint format, not a partial load;
        # raise instead of silently using a randomly initialized model.
        n_model_keys = len(model.state_dict())
        n_loaded = n_model_keys - len(missing)
        if n_model_keys > 0 and n_loaded == 0:
            raise ValueError(
                f"load_checkpoint({path!r}): 0 of {n_model_keys} model keys "
                f"matched the checkpoint (all missing). This checkpoint is "
                f"almost certainly the wrong format/prefix for this model -- "
                f"see model_construction.py's checkpoint-sniffing helpers "
                f"for the expected shapes."
            )
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


# Metrics EarlyStopper can monitor: short name -> (metrics key, "min" | "max").
EARLY_STOP_METRICS: Dict[str, tuple] = {
    "loss": ("val_bce", "min"),
    "f1": ("val_per_image_f1_macro", "max"),
}


class EarlyStopper:
    """Stop training when none of the monitored metrics improves for ``patience`` rounds.

    Args:
        monitor: Names from ``EARLY_STOP_METRICS`` (default ``["loss", "f1"]``); any one
            improving by more than ``min_delta`` resets the counter.
        patience: Rounds without improvement before stopping; ``<= 0`` disables it.

    Missing or NaN metric values are ignored; a round with no usable metric counts as no improvement.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        monitor: list = None,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = list(monitor) if monitor is not None else ["loss", "f1"]
        unknown = [m for m in self.monitor if m not in EARLY_STOP_METRICS]
        if unknown:
            raise ValueError(
                f"Unknown early-stop monitor metric(s) {unknown}; "
                f"available: {sorted(EARLY_STOP_METRICS)}"
            )
        self.best = {
            m: (math.inf if EARLY_STOP_METRICS[m][1] == "min" else -math.inf)
            for m in self.monitor
        }
        self.num_bad_rounds = 0

    @staticmethod
    def _usable(x) -> bool:
        return x is not None and not (isinstance(x, float) and math.isnan(x))

    def update(self, metrics: Dict[str, float]) -> bool:
        if self.patience is None or self.patience <= 0:
            return False

        improved = False
        for name in self.monitor:
            key, direction = EARLY_STOP_METRICS[name]
            value = metrics.get(key)
            if not self._usable(value):
                continue
            if direction == "min" and value < self.best[name] - self.min_delta:
                self.best[name] = value
                improved = True
            elif direction == "max" and value > self.best[name] + self.min_delta:
                self.best[name] = value
                improved = True

        if improved:
            self.num_bad_rounds = 0
        else:
            self.num_bad_rounds += 1

        return self.num_bad_rounds >= self.patience
