"""TERDNetPairedModel: trainable TERDNet (frozen SAM ViT + correlation fusion + recurrent decoder)
behind the ``predict_pair`` interface.

Keeps TERDNet's native preprocessing and its deep-supervised sequence CE over all decoder
iterations. The input concat order (``query_slot``) is checkpoint-specific, and the SAM
checkpoint must exist on disk to build the model. Input H, W must be multiples of 16.
"""

from __future__ import annotations

import argparse
import logging
import os
import types
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# Native Seq_Bicriterion decay (cd_baselines/TERDNet/src/terdnet/loss.py:47).
_DEEP_SUPERVISION_GAMMA = 0.8

# TERDNet checkpoints pickle an argparse Namespace; allow it for torch.load(weights_only=True).
torch.serialization.add_safe_globals([argparse.Namespace])

_SAM_VIT_B_HINT = "third_party/segment-anything/checkpoints/sam_vit_b_01ec64.pth"


def _resolve_sam_checkpoint(sam_checkpoint: Optional[str]) -> str:
    """Resolve the SAM ViT-B checkpoint path: explicit arg → ``$SAM_CKPT_VIT_B``
    → TERDNet's cwd-relative default. Raise a clear ``FileNotFoundError`` if the
    resolved path doesn't exist (SAM's own registry would otherwise fail with a
    less obvious error deep inside construction)."""
    path = (
        sam_checkpoint
        or os.getenv("SAM_CKPT_VIT_B")
        or "checkpoints/sam_vit_b_01ec64.pth"
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"TERDNet's SAM ViT-B encoder checkpoint was not found at {path!r}. "
            f"Set model.sam_checkpoint in the config (or the $SAM_CKPT_VIT_B env "
            f"var) to an absolute path — on this machine it lives at "
            f"{_SAM_VIT_B_HINT!r}. The file is required to *construct* the model "
            f"even when an upstream TERDNet checkpoint overwrites the encoder."
        )
    return path


class TERDNetPairedModel(nn.Module):
    """Trainable TERDNet ``vit_b_terdnet`` with ``predict_pair(frame_a, frame_b)``.

    Args:
        fusion_type: "ours" (default), "feature", "local_corr" or "global_corr".
        pyramid_levels: Must be 4.
        decoder_iters: Recurrent decoder iterations, all supervised (default 5).
        num_classes: Output channels (default 2).
        sam_checkpoint: SAM ViT-B weights (arg, then $SAM_CKPT_VIT_B, then the default path).
        query_slot: Input slot of the predicted frame: "last" (default, cat[frame_a, frame_b],
            as C-3PO) or "first" (needed by terdnet_pscd.pth). The wrong order collapses IoU.
        deep_supervision: Return all K iterations while training (default True).
        baseline_checkpoint: Upstream TERDNet checkpoint, loaded strictly (None = random head).
        class_weight: (2,) CE class weights (None = unweighted).

    Optimizer settings come from the training config.
    """

    def __init__(
        self,
        fusion_type: str = "ours",
        pyramid_levels: int = 4,
        decoder_iters: int = 5,
        num_classes: int = 2,
        sam_checkpoint: Optional[str] = None,
        query_slot: str = "last",
        deep_supervision: bool = True,
        baseline_checkpoint: Optional[str] = None,
        class_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        from terdnet.model import model_dict

        if query_slot not in ("first", "last"):
            raise ValueError(
                f"query_slot must be 'first' or 'last', got {query_slot!r}"
            )
        self.query_slot = query_slot
        sam_ckpt = _resolve_sam_checkpoint(sam_checkpoint)
        args = types.SimpleNamespace(
            model="vit_b_terdnet",
            mtf=fusion_type,
            msf=int(pyramid_levels),
            iter=int(decoder_iters),
            num_classes=int(num_classes),
            sam_checkpoint=sam_ckpt,
        )
        # model_dict["vit_b_terdnet"](args) returns a raw, trainable
        # TERDNetModel (.backbone = TERDCore, .classifier = CombinedUpsampler);
        # TERDCore freezes + .eval()s the SAM encoder itself at construction.
        self.model = model_dict["vit_b_terdnet"](args)
        self.decoder_iters = int(decoder_iters)
        self.deep_supervision = bool(deep_supervision)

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

        # LazyConv2d params stay uninitialized until the first forward; run a tiny dummy
        # forward so parameter counting and the optimizer see real tensors.
        self._materialize_lazy_params()

        if baseline_checkpoint:
            self._load_baseline(baseline_checkpoint)

    @torch.no_grad()
    def _materialize_lazy_params(self) -> None:
        """Run a single 64x64 dummy forward so every ``nn.LazyConv2d`` in the
        fusion reduce / recurrent decoder swaps its ``UninitializedParameter``
        for a real, shaped ``nn.Parameter``. Idempotent (a materialized lazy
        module is a plain module). Cheap: one SAM ViT-B forward on a 4x4 token
        grid. Kept in ``__init__`` so the model is fully-formed before the
        builder's ``.to(device)`` / param count and before ``train_cd.py``
        builds the optimizer."""
        was_training = self.model.training
        self.model.eval()
        dev = self._imagenet_mean.device
        dummy = torch.zeros(1, 6, 64, 64, device=dev)
        self.model(dummy)
        self.model.train(was_training)

    def _load_baseline(self, checkpoint_path: str) -> None:
        logger.info(f"TERDNet: loading pretrained weights from {checkpoint_path}")
        # TERDNet checkpoints store a pickled Namespace under 'args';
        # weights_only=True fails.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        # Our own pipeline checkpoints go through model.pretrained_checkpoint; fail clearly here.
        if any(k.startswith("paired_model.") for k in state.keys()):
            raise ValueError(
                f"model.baseline_checkpoint={checkpoint_path!r} looks like "
                f"a checkpoint from our own training pipeline (has "
                f"'paired_model.' prefixed keys), not an upstream TERDNet "
                f"checkpoint. Put it under model.pretrained_checkpoint instead."
            )
        # Saved by train.py's save_on_master(model_without_ddp.state_dict())
        # -- no "module." prefix. strict=True since fusion_type/decoder_iters/
        # num_classes are expected to match the checkpoint's own stored args.
        self.model.load_state_dict(state, strict=True)

    def _normalize(self, frame: torch.Tensor) -> torch.Tensor:
        return (frame - self._imagenet_mean) / self._imagenet_std

    # -- keep the frozen SAM encoder in eval mode -----------------------------
    def train(self, mode: bool = True):
        """Keep the model trainable overall, but force the frozen SAM ViT
        encoder back to eval whenever ``train_cd.py`` calls ``model.train()``
        at each epoch's start (``nn.Module.train()`` recurses into children;
        ``PairedVideoAdapter`` doesn't override ``train()``). SAM ViT is
        LayerNorm-only so there are no running stats at risk, but this keeps
        the module-state honest and mirrors ``C3POPairedModel``'s BatchNorm
        freeze. ``TERDCore.__init__`` only ``.eval()``s the encoder once at
        construction, so without this it would silently flip to train mode."""
        super().train(mode)
        if mode:
            enc = getattr(getattr(self.model, "backbone", None), "encoder", None)
            if enc is not None:
                enc.eval()
        return self

    # -- PairedImageModel interface -----------------------------------------
    def predict_pair(self, frame_a: torch.Tensor, frame_b: torch.Tensor) -> torch.Tensor:
        """Predict change for (P, 3, H, W) pairs in [0, 1]; frame_b is the query.

        Returns:
            (P, K, H, W) logits while training with deep supervision, else (P, H, W) from the
            last iteration. Logits are 0.5 * (ch1 - ch0), so ``build_loss``'s [-d, d]
            reconstruction equals TERDNet's softmax exactly.
        """
        H, W = frame_a.shape[-2:]
        if H % 16 != 0 or W % 16 != 0:
            raise ValueError(
                f"TERDNet's SAM ViT encoder uses patch size 16; H, W must be "
                f"multiples of 16. Got H={H}, W={W}."
            )
        # Order the cat so the query (frame_b) lands in the slot this
        # checkpoint predicts for -- see the query_slot docstring.
        if self.query_slot == "first":
            x = torch.cat([self._normalize(frame_b), self._normalize(frame_a)], dim=1)  # (P,6,H,W)
        else:  # "last"
            x = torch.cat([self._normalize(frame_a), self._normalize(frame_b)], dim=1)  # (P,6,H,W)
        seq = self.model(x)["out"]  # list of (P, num_classes, H, W), len K
        diffs = [0.5 * (o[:, 1] - o[:, 0]) for o in seq]  # each (P, H, W)
        if self.training and self.deep_supervision:
            return torch.stack(diffs, dim=1)  # (P, K, H, W)
        return diffs[-1]  # (P, H, W)

    # -- optional native-recipe hooks (picked up via hasattr by train_cd.py) --
    def _masked_ce(self, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor):
        """Masked 2-class CE from a single-channel diff, identical recipe to
        ``RSCDPairedModel`` / ``C3POPairedModel``. ``logits`` = ``0.5*(ch1-ch0)``
        so ``stack([-logits, logits])`` reconstructs ``softmax([ch0, ch1])``."""
        weight = self._class_weight if self._has_class_weight else None
        logits_2ch = torch.stack([-logits, logits], dim=-1)  # (...,2)
        ce = nn.functional.cross_entropy(
            logits_2ch.reshape(-1, 2),
            target.reshape(-1).long(),
            weight=weight.to(logits.device) if weight is not None else None,
            reduction="none",
        ).reshape(target.shape)
        valid_f = valid.float()
        return (ce * valid_f).sum() / valid_f.sum().clamp_min(1.0)

    def build_loss(self):
        def _loss_fn(preds: dict, batch: dict) -> dict:
            target = batch["change_target"]  # (B,N,H,W) {0,1}
            valid = batch["change_valid_mask"]  # (B,N,H,W) bool
            seq = preds.get("change_logits_seq")  # (B,N,K,H,W) while deep-supervised
            if seq is None:
                # eval, or deep_supervision=False: single last-iteration map.
                seq = preds["change_logits"].unsqueeze(2)  # (B,N,1,H,W)
            target = target.to(seq.device)
            valid = valid.to(seq.device)
            K = seq.shape[2]

            # Native Seq_Bicriterion: sum_i gamma**(K-i-1) * CE(iter_i),
            # unnormalized (matches upstream's un-divided weight sum, so the
            # loss-to-LR scale stays comparable to a real TERDNet run).
            deep_sup = seq.new_zeros(())
            for i in range(K):
                w = _DEEP_SUPERVISION_GAMMA ** (K - i - 1)
                deep_sup = deep_sup + w * self._masked_ce(seq[:, :, i], target, valid)

            # loss_change: the plain last-iteration masked CE -- kept as the
            # logged/accumulated train loss & val_bce so it stays comparable
            # to the other baselines and to early_stop_monitor: [loss].
            last_ce = self._masked_ce(seq[:, :, -1], target, valid)

            return {
                "objective": deep_sup,
                "loss_change": last_ce,
                "loss_deep_sup": deep_sup,
            }

        return _loss_fn

    def build_optimizer(self, cfg):
        # TERDNet's recipe: backbone/classifier param groups at the same lr, Adam (0.9, 0.999).
        # lr/weight_decay come from the config.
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
        # Cosine floor of 0.2 * lr: the evident intent of upstream's final_lr (whose code
        # applies it in multiplier space by mistake).
        from vggt_omega_training.train_utils.general import cosine_schedule_with_warmup

        return cosine_schedule_with_warmup(
            optimizer, warmup_steps, total_steps, min_lr_ratio=0.2
        )

    def clip_target(self):
        # The SAM encoder is frozen (no grad to clip); clipping the whole
        # model is harmless and covers the trainable fusion/decoder/upsampler.
        return self.model
