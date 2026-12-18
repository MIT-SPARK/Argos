"""C3POPairedModel: trainable C-3PO-family models behind the ``predict_pair`` interface.

Keeps C-3PO's native preprocessing (ImageNet normalization, 6-channel concat input) and recipe
(CE, Adam, cosine). Besides ``resnet18_mtf_msf_deeplabv3`` it covers ``fc_ef``/``fc_siam_*``
(from scratch; use ``freeze_batchnorm=False``), the TANet family (H, W divisible by 32) and
``cscdnet``/``cdresnet`` (divisible by 64; cscdnet needs the ``correlation_cuda`` extension).
"""

from __future__ import annotations

import logging
import types
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# Per-model input-size constraints, checked in predict_pair (resolution
# isn't known at construction time). Models absent from this map are
# resolution-agnostic (the DeepLabV3 / FC_* families).
_MODEL_SIZE_DIVISOR = {
    # TANet's fixed x2/x2 upsample chain (TANet.py's decoder).
    "dr_tanet_resnet18": 32,
    "dr_tanet_refine_resnet18": 32,
    "tanet_resnet18": 32,
    "tanet_refine_resnet18": 32,
    # CSCDNet/CDResNet encoders reach stride 64; other sizes break the decoder skip concat.
    "cscdnet": 64,
    "cdresnet": 64,
}

# model_dict keys whose forward must run in fp32 -- cscdnet's FlowNet2
# correlation_cuda extension implements no bfloat16/half kernel. predict_pair
# wraps their forward in autocast(enabled=False).
_FP32_ONLY_MODEL_NAMES = {"cscdnet"}


class C3POPairedModel(nn.Module):
    """Trainable C-3PO model with ``predict_pair(frame_a, frame_b) -> (P, H, W)``.

    Args:
        model_name, mtf, msf, num_classes: C-3PO ``model_dict`` architecture.
        baseline_checkpoint: Upstream C-3PO checkpoint, loaded strictly (None = ImageNet
            backbone with a random head).
        class_weight: (2,) CE class weights (None = unweighted).
        freeze_batchnorm: Keep BatchNorm statistics frozen in train() (default True); set
            False for the from-scratch U-Nets.
        query_slot: Where the frame whose mask is predicted goes in the 6-channel input.
            "last" (default) concatenates ``[frame_a, frame_b]``. "first" concatenates
            ``[frame_b, frame_a]``, for weights from C-3PO's own trainer on datasets labeled on
            the first frame (PSCD, VL-CMU-CD), which always fed ``[t0, t1]`` with the t0 mask.

    Optimizer settings come from the training config.
    """

    def __init__(
        self,
        model_name: str = "resnet18_mtf_msf_deeplabv3",
        mtf: str = "iade",
        msf: int = 4,
        num_classes: int = 2,
        baseline_checkpoint: Optional[str] = None,
        class_weight: Optional[torch.Tensor] = None,
        freeze_batchnorm: bool = True,
        query_slot: str = "last",
    ) -> None:
        super().__init__()
        from c3po.model import model_dict

        if model_name not in model_dict:
            raise ValueError(
                f"Unknown C-3PO model_name={model_name!r}. "
                f"Available: {sorted(model_dict.keys())}"
            )
        factory = model_dict[model_name]
        if factory is None:
            # C-3PO registers optional models as None when their import fails (cscdnet without
            # correlation_cuda); raise a clear error instead.
            raise ImportError(
                f"C-3PO registered model_name={model_name!r} as None -- its "
                f"import failed in c3po/model/__init__.py (for cscdnet/cdresnet "
                f"this means the correlation_cuda extension isn't installed). "
                f"Install it with:\n"
                f"  pip install -e cd_baselines/C-3PO/c3po/model/correlation_package "
                f"--no-deps --no-build-isolation\n"
                f"See that directory's README.md."
            )
        args = types.SimpleNamespace(
            model=model_name, mtf=mtf, msf=msf, num_classes=num_classes
        )
        # The factory returns a fully trainable module (nothing frozen).
        self.model = factory(args)
        self.model_name = model_name
        self.freeze_batchnorm = freeze_batchnorm
        if query_slot not in ("last", "first"):
            raise ValueError(f"query_slot must be 'last' or 'first', got {query_slot!r}")
        self.query_slot = query_slot

        self.register_buffer(
            "_imagenet_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_imagenet_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_class_weight",
            class_weight if class_weight is not None else torch.ones(2),
            persistent=False,
        )
        self._has_class_weight = class_weight is not None

        if baseline_checkpoint:
            self._load_baseline(baseline_checkpoint)

    def _load_baseline(self, checkpoint_path: str) -> None:
        logger.info(f"C-3PO: loading pretrained weights from {checkpoint_path}")
        # C-3PO checkpoints store a pickled Namespace inside 'args'; weights_only=True fails.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        # Our own pipeline checkpoints go through model.pretrained_checkpoint; fail clearly here.
        if any(k.startswith("paired_model.") for k in state.keys()):
            raise ValueError(
                f"model.baseline_checkpoint={checkpoint_path!r} looks like "
                f"a checkpoint from our own training pipeline (has "
                f"'paired_model.' prefixed keys), not an upstream C-3PO "
                f"checkpoint. Put it under model.pretrained_checkpoint "
                f"instead."
            )
        # No "module." prefix; strict load, since the architecture must match the checkpoint.
        self.model.load_state_dict(state, strict=True)

    def _normalize(self, frame: torch.Tensor) -> torch.Tensor:
        return (frame - self._imagenet_mean) / self._imagenet_std

    # -- BatchNorm freezing (C-3PO's native `freeze_BN_stat`, train.py:52-65) --
    def train(self, mode: bool = True):
        """Train mode, but keep BatchNorm statistics frozen when ``freeze_batchnorm`` (C-3PO's recipe)."""
        super().train(mode)
        if mode and self.freeze_batchnorm:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    # -- PairedImageModel interface ---------------------------------------
    def predict_pair(self, frame_a: torch.Tensor, frame_b: torch.Tensor) -> torch.Tensor:
        """frame_a, frame_b: (P,3,H,W) in [0,1]. Applies C-3PO's native
        ImageNet normalization before channel-concatenation (unlike RSCD,
        which skips normalization). Returns (P,H,W) logits: positive =
        frame_b changed relative to frame_a."""
        divisor = _MODEL_SIZE_DIVISOR.get(self.model_name)
        if divisor is not None:
            H, W = frame_a.shape[-2:]
            if H % divisor != 0 or W % divisor != 0:
                raise ValueError(
                    f"{self.model_name}'s fixed upsample/skip chain requires "
                    f"H,W divisible by {divisor}; got H={H}, W={W}."
                )
        first, second = (frame_a, frame_b) if self.query_slot == "last" else (frame_b, frame_a)
        x = torch.cat([self._normalize(first), self._normalize(second)], dim=1)  # (P,6,H,W)
        if self.model_name in _FP32_ONLY_MODEL_NAMES:
            # correlation_cuda has no bf16 kernel, so run cscdnet in fp32.
            with torch.autocast(device_type=x.device.type, enabled=False):
                out = self.model(x.float())
        else:
            out = self.model(x)
        # DeepLabV3 variants return {"out": tensor}; the others return a tensor.
        if isinstance(out, dict):
            out = out["out"]
        # 2-class logits -> single change logit (change minus no-change).
        return out[:, 1] - out[:, 0]

    # -- optional native-recipe hooks (picked up via hasattr by train_cd.py) --
    def build_loss(self):
        weight = self._class_weight if self._has_class_weight else None

        def _loss_fn(preds: dict, batch: dict) -> dict:
            logits = preds["change_logits"]  # (B,N,H,W), single-channel diff
            target = batch["change_target"].to(logits.device)  # (B,N,H,W) {0,1}
            valid = batch["change_valid_mask"].to(logits.device)  # (B,N,H,W) bool
            # C-3PO trains a 2-class CE; [-d, d] logits are equivalent.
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
        # C-3PO's recipe: backbone/classifier param groups for the DeepLabV3 variant, else one
        # group; Adam with beta1 = momentum (0.9).
        if hasattr(self.model, "backbone") and hasattr(self.model, "classifier"):
            param_groups = [
                {"params": [p for p in self.model.backbone.parameters() if p.requires_grad]},
                {"params": [p for p in self.model.classifier.parameters() if p.requires_grad]},
            ]
        else:
            param_groups = [
                {"params": [p for p in self.model.parameters() if p.requires_grad]},
            ]
        return torch.optim.Adam(
            param_groups, lr=cfg.lr, betas=(0.9, 0.999), weight_decay=cfg.weight_decay
        )

    def build_scheduler(self, optimizer, total_steps: int, warmup_steps: int):
        # C-3PO's cosine floor is 0.2 * lr.
        from vggt_omega_training.train_utils.general import cosine_schedule_with_warmup

        return cosine_schedule_with_warmup(
            optimizer, warmup_steps, total_steps, min_lr_ratio=0.2
        )

    def clip_target(self):
        # Unlike RSCD's frozen-DINOv2 case, C-3PO has no frozen submodule --
        # every parameter is trainable, so clip the whole model.
        return self.model
