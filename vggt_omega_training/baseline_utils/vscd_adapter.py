"""VSCDVideoModel: trainable VSCD with the same ``forward(images, num_session_a)`` contract as Argos.

VSCD is natively a video model (it matches frames across sessions itself), so it needs no
``PairedVideoAdapter``. Native recipe: BCE + soft Dice, flat AdamW.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class VSCDVideoModel(nn.Module):
    """Run a ``VSCDSystem`` on (B, N, 3, H, W) session batches.

    Args:
        vscd_system: The wrapped model, kept under attribute ``vscd`` (checkpoints rely on that prefix).
        img_size: Square input size the SAM backbone was built for; frames must match it
            (``force_aspect_ratio: 1`` + ``stretch: true``).
        train_both_directions: Train with both sessions as query, for datasets labeling both.
            Single-direction mode treats the second session as query and needs
            ``random_order_swap: false``.
        two_way_eval: Same, at eval time.
        bce_weight, dice_weight: Loss weights (as ``VSCDCriterion``).
        lr_schedule: "constant" (default, VSCD's recipe) or "cosine".
    """

    def __init__(
        self,
        vscd_system: nn.Module,
        img_size: int,
        train_both_directions: bool = False,
        two_way_eval: bool = False,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        lr_schedule: str = "constant",
    ) -> None:
        super().__init__()
        if lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {lr_schedule!r}")
        self.vscd = vscd_system
        self.img_size = int(img_size)
        self.train_both_directions = bool(train_both_directions)
        self.two_way_eval = bool(two_way_eval)
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.lr_schedule = lr_schedule

    # -- internals ----------------------------------------------------------
    def _directions(self):
        """Which ``query_order`` values ("last" = second session is query,
        "first" = first session is query) to run this forward pass."""
        both = self.train_both_directions if self.training else self.two_way_eval
        return ("last", "first") if both else ("last",)

    def _run_direction(self, images: torch.Tensor, query_order: str):
        """Run VSCDSystem for one direction; returns ``(Mfuse_logits (B,Tq,1,H,W), qry_idx)``."""
        from vscd.vscd_pipeline_adapter import our_batch_to_vscd_inputs

        B, N, C, H, W = images.shape
        # Placeholder targets: our_batch_to_vscd_inputs needs them, but this forward ignores them.
        dummy_batch = {
            "images": images,
            "change_target": images.new_zeros(B, N, H, W),
            "change_valid_mask": torch.zeros(B, N, H, W, dtype=torch.bool, device=images.device),
        }
        vscd_in = our_batch_to_vscd_inputs(dummy_batch, query_order=query_order, img_size=self.img_size)
        outputs = self.vscd(
            vscd_in["ref_frames"],
            vscd_in["qry_frames"],
            ref_valid=vscd_in["ref_valid"],
            qry_valid=vscd_in["qry_valid"],
        )
        return outputs["Mfuse_logits"], vscd_in["qry_idx"]  # (B, Tq, 1, H, W), list[list[int]]

    # -- PairedImageModel-style interface (Argos contract) -----------
    def forward(self, images: torch.Tensor, num_session_a: Optional[int] = None, **_ignored) -> dict:
        """
        Args:
            images: (B, N, 3, H, W) with H == W == img_size.
            num_session_a: Session-A frame count (required).

        Returns:
            Training: ``change_logits`` (B, N, H, W); eval: ``change_prob`` (B, N, H, W), without
            full-res logits to save VRAM. Both include ``change_pred_valid`` (B, N), marking slots
            this forward predicted; the others get logit 0 and are excluded from the loss.
        """
        if num_session_a is None:
            raise ValueError(
                "VSCDVideoModel.forward requires num_session_a (identity "
                "session-pairing mode; VSCDSystem has no match_index concept)."
            )
        B, N, C, H, W = images.shape
        M = int(num_session_a)
        if N != 2 * M:
            raise ValueError(
                f"VSCDVideoModel requires N == 2*num_session_a (got N={N}, "
                f"num_session_a={M}); VSCDSystem's ref/qry split is a "
                f"positional N//2 split."
            )
        if H != self.img_size or W != self.img_size:
            raise ValueError(
                f"VSCDVideoModel was built for img_size={self.img_size}, got "
                f"input {H}x{W}. Check image_resolution / force_aspect_ratio "
                f"in the dataset config."
            )

        change_logits = images.new_zeros(B, N, H, W)
        pred_valid = torch.zeros(B, N, dtype=torch.bool, device=images.device)

        for query_order in self._directions():
            Mfuse, qry_idx = self._run_direction(images, query_order)
            Mfuse = Mfuse.squeeze(2)  # (B, Tq, H, W)
            for b in range(B):
                idx = torch.as_tensor(qry_idx[b], device=images.device, dtype=torch.long)
                change_logits[b, idx] = Mfuse[b].to(change_logits.dtype)
                pred_valid[b, idx] = True

        if self.training:
            return {"change_logits": change_logits, "change_pred_valid": pred_valid}
        return {"change_prob": torch.sigmoid(change_logits), "change_pred_valid": pred_valid}

    # -- optional native-recipe hooks (picked up via hasattr by train_cd.py) --
    def build_loss(self):
        """VSCD's loss (BCE + soft Dice), summed over the predicted directions as in its native recipe.

        Each session half's mean loss is computed separately and the halves are summed (not
        pooled). At eval it works on ``change_prob``, so ``val_bce`` stays defined.
        """
        bce_weight, dice_weight = self.bce_weight, self.dice_weight
        eps = 1e-6

        def _loss_fn(preds: dict, batch: dict) -> dict:
            gt = batch["change_target"].to(preds.get("change_logits", preds.get("change_prob")).dtype)
            gt_valid = batch["change_valid_mask"]  # (B,N,H,W) bool
            pred_valid = preds["change_pred_valid"]  # (B,N) bool
            B, N = pred_valid.shape

            num_session_a = batch.get("num_session_a")
            if num_session_a is None:
                M = N // 2
            elif torch.is_tensor(num_session_a):
                M = int(num_session_a.reshape(-1)[0])
            else:
                M = int(num_session_a)

            # Supervise slots this forward predicted that also carry labels.
            slot_supervised = pred_valid & gt_valid.any(dim=(-1, -2))  # (B,N)

            if not slot_supervised.any():
                zero = gt.sum() * 0.0
                return {"objective": zero, "loss_change": zero, "loss_bce": zero, "loss_dice": zero}

            if "change_logits" in preds:
                logits = preds["change_logits"]
                prob = torch.sigmoid(logits)
                bce_per_pixel = lambda p, g: F.binary_cross_entropy_with_logits(p, g, reduction="none")
                bce_input = logits
            else:
                prob = preds["change_prob"]
                # fp32: binary_cross_entropy is not autocast-safe.
                bce_per_pixel = lambda p, g: F.binary_cross_entropy(
                    p.clamp(eps, 1.0 - eps).float(), g.float(), reduction="none"
                )
                bce_input = prob

            def _half_mean_bce_dice(lo: int, hi: int):
                """Mean BCE and mean Dice over supervised slots in [lo, hi)
                -- one "direction"'s worth -- or None if none are supervised."""
                bce_terms, dice_terms = [], []
                for b in range(B):
                    for n in range(lo, hi):
                        if not slot_supervised[b, n]:
                            continue
                        valid_px = gt_valid[b, n]
                        p_bce = bce_input[b, n][valid_px]
                        g_bce = gt[b, n][valid_px]
                        bce_terms.append(bce_per_pixel(p_bce, g_bce).mean())

                        p_dice = prob[b, n][valid_px]
                        g_dice = gt[b, n][valid_px]
                        intersection = (p_dice * g_dice).sum()
                        denom = p_dice.sum() + g_dice.sum()
                        dice_terms.append(1.0 - (2.0 * intersection + eps) / (denom + eps))
                if not bce_terms:
                    return None
                return torch.stack(bce_terms).mean(), torch.stack(dice_terms).mean()

            halves = [
                h for h in (_half_mean_bce_dice(0, M), _half_mean_bce_dice(M, N)) if h is not None
            ]
            loss_bce, loss_dice = halves[0]
            for h in halves[1:]:
                loss_bce = loss_bce + h[0]
                loss_dice = loss_dice + h[1]
            loss_change = bce_weight * loss_bce + dice_weight * loss_dice
            return {
                "objective": loss_change,
                "loss_change": loss_change,
                "loss_bce": loss_bce,
                "loss_dice": loss_dice,
            }

        return _loss_fn

    def build_optimizer(self, cfg):
        # VSCD's recipe: flat AdamW over trainable params; lr/weight_decay come from the config.
        params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def build_scheduler(self, optimizer, total_steps: int, warmup_steps: int):
        if self.lr_schedule == "constant":
            # VSCD's native recipe uses no scheduler (constant LR).
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
        from vggt_omega_training.train_utils.general import cosine_schedule_with_warmup

        return cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    def clip_target(self):
        return self.vscd
