"""RSCDPairedModel: trainable RSCD (DINOv2 + cross-attention head) behind the ``predict_pair`` interface.

Keeps RSCD's native preprocessing and training recipe (CE, Adam, warmup + cosine) as hooks.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _ensure_user_env() -> None:
    """RSCD's DINOv2 backbone module reads ``os.environ["USER"]`` at import
    time (``backbone_dinov2.py:23``) to build its local torch.hub cache path,
    and raises a bare ``KeyError`` if unset (e.g. some containers/launchers).
    Set a harmless fallback before importing/constructing anything from that
    module so training doesn't crash on machines where ``$USER`` isn't set.
    """
    os.environ.setdefault("USER", "unknown")


_RELEASE_RESOLUTION = {"VL-CMU-CD": {"resnet": 512, "dinov2": 504}, "PSCD": 224}


class RSCDReleaseModel(nn.Module):
    """Frozen upstream RSCD release on a 2-frame batch, for the eval-only ``rscd`` model.

    ``forward(images (B,2,3,H,W) in [0,1])`` returns ``{"change_prob": (B,2,H,W)}``: the argmax
    prediction in the target slot (slot 0 when ``t0_target``) and zeros in the other.
    """

    def __init__(self, model: nn.Module, t0_target: bool = True) -> None:
        super().__init__()
        self.model = model
        self.t0_target = t0_target

    def forward(self, images: torch.Tensor) -> dict:
        assert images.shape[1] == 2, "Expected 2 images in the input tensor"
        predict = self.model(images[:, 0], images[:, 1])  # (B, H, W, 2)
        predict = torch.argmax(predict, dim=-1)
        zeros = torch.zeros_like(predict)
        pair = [predict, zeros] if self.t0_target else [zeros, predict]
        return {"change_prob": torch.stack(pair, dim=1)}


def load_rscd_release(
    path: str, dataset: str = "VL-CMU-CD", device: torch.device = torch.device("cpu")
) -> RSCDReleaseModel:
    """Build a released RSCD checkpoint at its benchmark resolution and freeze it.

    ``dataset`` ("VL-CMU-CD" or "PSCD") picks the input size: 504 (DINOv2) or 512 (ResNet)
    for VL-CMU-CD, 224 for PSCD.
    """
    _ensure_user_env()
    from py_utils import utils_torch
    from robust_scene_change_detect.models import get_model

    # RSCD checkpoints are saved with pickle protocol; weights_only=True fails.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    (key,) = [k for k in checkpoint["args"] if "model" in k]
    opts = checkpoint["args"][key]
    if dataset not in _RELEASE_RESOLUTION:
        raise ValueError(f"dataset {dataset} not supported")
    size = _RELEASE_RESOLUTION[dataset]
    if isinstance(size, dict):
        size = size["resnet" if "resnet" in checkpoint["args"]["model"]["name"] else "dinov2"]
    opts["target-shp-row"] = opts["target-shp-col"] = size

    # The release was saved from nn.DataParallel, so keep that wrapper for its key names.
    model = nn.DataParallel(get_model(**opts).to(device))
    model = utils_torch.load_grad_required_state(model, checkpoint["model"])
    utils_torch.freeze_model(model)
    model.eval()
    return RSCDReleaseModel(model)


class RSCDPairedModel(nn.Module):
    """Trainable RSCD ``CrossAttention`` model with ``predict_pair(frame_a, frame_b) -> (P, H, W)``.

    Args:
        resolution: Square input/output size, a multiple of 14 (e.g. 252).
        num_blocks, layer1, facet1, facet2, num_heads, dropout_rate, dino_model: RSCD
            architecture. The released "2CrossAttn" checkpoints use ``num_blocks=1``.
        baseline_checkpoint: Upstream RSCD checkpoint; only the head is loaded (None = random head).
        class_weight: (2,) CE class weights (None = unweighted); set per dataset.

    Optimizer settings come from the training config (RSCD: ``lr 1e-4``, ``weight_decay 0``).
    """

    def __init__(
        self,
        resolution: int = 252,
        num_blocks: int = 1,
        layer1: int = 11,
        facet1: str = "query",
        facet2: str = "query",
        num_heads: int = 1,
        dropout_rate: float = 0.1,
        dino_model: str = "dinov2_vits14",
        baseline_checkpoint: Optional[str] = None,
        class_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if resolution % 14 != 0:
            raise ValueError(
                f"RSCD/DINOv2 requires a resolution that's a multiple of 14 "
                f"(patch size); got {resolution}. Use e.g. 252, not 256."
            )
        _ensure_user_env()

        from robust_scene_change_detect.models import get_model

        opts = {
            "name": "dino2 + cross_attention",
            "layer1": layer1,
            "facet1": facet1,
            "facet2": facet2,
            "num-heads": num_heads,
            "dropout-rate": dropout_rate,
            "target-shp-row": resolution,
            "target-shp-col": resolution,
            "num-blocks": num_blocks,
            "dino-model": dino_model,
            "freeze-dino": True,
            "unfreeze-dino-last-n-layer": 0,
        }
        # get_model() returns a raw, trainable nn.Module (CrossAttention) --
        # unlike load_rscd_release(), it does NOT freeze/eval/DataParallel-wrap.
        self.model = get_model(**opts)
        self.resolution = resolution
        self.register_buffer(
            "_class_weight",
            class_weight if class_weight is not None else torch.ones(2),
            persistent=False,
        )
        self._has_class_weight = class_weight is not None

        if baseline_checkpoint:
            self._load_baseline_head(baseline_checkpoint)

    def _load_baseline_head(self, checkpoint_path: str) -> None:
        from py_utils import utils_torch

        logger.info(f"RSCD: loading pretrained head from {checkpoint_path}")
        # RSCD checkpoints are saved with pickle protocol; weights_only=True fails.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        # Our own pipeline checkpoints go through model.pretrained_checkpoint; fail clearly here.
        if any(k.startswith("paired_model.") for k in state.keys()):
            raise ValueError(
                f"model.baseline_checkpoint={checkpoint_path!r} looks like "
                f"a checkpoint from our own training pipeline (has "
                f"'paired_model.' prefixed keys), not an upstream RSCD "
                f"checkpoint. Put it under model.pretrained_checkpoint "
                f"instead."
            )
        # The release was saved from nn.DataParallel; strip the "module." prefix.
        state = {
            (k[len("module.") :] if k.startswith("module.") else k): v
            for k, v in state.items()
        }
        # Loads matching keys only; the release holds just the trainable head, so DINOv2 is untouched.
        utils_torch.load_grad_required_state(self.model, state, verbose=True)

    # -- PairedImageModel interface ---------------------------------------
    def predict_pair(self, frame_a: torch.Tensor, frame_b: torch.Tensor) -> torch.Tensor:
        """frame_a, frame_b: (P,3,H,W) in [0,1], RSCD's native un-normalized
        preprocessing (no ImageNet mean/std) -- see design doc's
        "RSCD-specific landmines" section. Returns (P,H,W) logits: positive
        = frame_b changed relative to frame_a."""
        out = self.model(frame_a, frame_b)  # (P, target_shp_row, target_shp_col, 2)
        # channel-last, un-softmaxed 2-class logits -> single-channel logit
        # (change class minus no-change class), the adapter's convention.
        return out[..., 1] - out[..., 0]

    # -- optional native-recipe hooks (picked up via hasattr by train_cd.py) --
    def build_loss(self):
        weight = self._class_weight if self._has_class_weight else None

        def _loss_fn(preds: dict, batch: dict) -> dict:
            logits = preds["change_logits"]  # (B,N,H,W), single-channel diff
            target = batch["change_target"].to(logits.device)  # (B,N,H,W) {0,1}
            valid = batch["change_valid_mask"].to(logits.device)  # (B,N,H,W) bool
            # RSCD trains a 2-class CE; [-d, d] logits give the same decision boundary.
            logits_2ch = torch.stack([-logits, logits], dim=-1)  # (...,2)
            ce = nn.functional.cross_entropy(
                logits_2ch.reshape(-1, 2),
                target.reshape(-1).long(),
                weight=weight.to(logits.device) if weight is not None else None,
                reduction="none",
            ).reshape(target.shape)
            valid_f = valid.float()
            denom = valid_f.sum().clamp_min(1.0)
            loss_change = (ce * valid_f).sum() / denom
            return {"objective": loss_change, "loss_change": loss_change}

        return _loss_fn

    def build_optimizer(self, cfg):
        # RSCD's native recipe: plain Adam over trainable params; lr/weight_decay come from the config.
        return torch.optim.Adam(
            [p for p in self.parameters() if p.requires_grad],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

    def build_scheduler(self, optimizer, total_steps: int, warmup_steps: int):
        # warmup_steps is computed by train_cd.py from cfg.warmup_frac (the
        # same field driving Argos's scheduler) and passed in, so the
        # warmup fraction is config-driven here too.
        from vggt_omega_training.train_utils.general import cosine_schedule_with_warmup

        return cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    def clip_target(self):
        # Frozen DINOv2 has no grad to clip; only the CrossAttention head
        # (ca0s/conv1/conv2) is trainable.
        return self.model
