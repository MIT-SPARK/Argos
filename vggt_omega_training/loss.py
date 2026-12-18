# Some code adapted from VGGT

"""Multi-task loss adapted from VGGT's training code.

Only the change branch (BCE on ``change_logits``) is active. The camera, depth and point
branches are kept from VGGT and run only when the batch carries their ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, floor
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding
from vggt_omega_training.train_utils.general import check_and_fix_inf_nan


# ===========================================================================
# Top-level loss module
# ===========================================================================

@dataclass(eq=False)
class MultitaskLoss(torch.nn.Module):
    """Weighted sum of the change loss and the (dormant) VGGT camera/depth/point losses.

    Args:
        camera, depth, point: kwargs for each ``compute_*_loss``; ``None`` disables the branch.
        change: kwargs for ``compute_change_loss``, e.g. ``{"weight": 1.0, "pos_weight": 5.0}``.
    """

    camera: Optional[Dict] = None
    depth:  Optional[Dict] = None
    point:  Optional[Dict] = None
    change: Dict = field(default_factory=lambda: {"weight": 1.0})

    def __post_init__(self):
        super().__init__()

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Dict[str, object],
    ) -> Dict[str, torch.Tensor]:
        total_loss = torch.tensor(0.0, device=_pred_device(predictions))
        loss_dict: Dict[str, torch.Tensor] = {}

        # ── camera ─────────────────────────────────────────────────────────
        if self.camera is not None and "pose_enc_list" in predictions:
            cam_dict = compute_camera_loss(predictions, batch, **self.camera)
            camera_loss = cam_dict["loss_camera"] * self.camera.get("weight", 1.0)
            total_loss = total_loss + camera_loss
            loss_dict.update(cam_dict)

        # ── depth ──────────────────────────────────────────────────────────
        if self.depth is not None and "depth" in predictions:
            depth_dict = compute_depth_loss(predictions, batch, **self.depth)
            depth_loss = (
                depth_dict["loss_conf_depth"]
                + depth_dict["loss_reg_depth"]
                + depth_dict["loss_grad_depth"]
            ) * self.depth.get("weight", 1.0)
            total_loss = total_loss + depth_loss
            loss_dict.update(depth_dict)

        # ── 3-D points ─────────────────────────────────────────────────────
        if self.point is not None and "world_points" in predictions:
            pt_dict = compute_point_loss(predictions, batch, **self.point)
            pt_loss = (
                pt_dict["loss_conf_point"]
                + pt_dict["loss_reg_point"]
                + pt_dict["loss_grad_point"]
            ) * self.point.get("weight", 1.0)
            total_loss = total_loss + pt_loss
            loss_dict.update(pt_dict)

        # TODO: a VGGT-Omega feature-matching loss is not implemented.

        # ── change detection ───────────────────────────────────────────────
        if "change_logits" in predictions:
            chg_dict = compute_change_loss(predictions, batch, **self.change)
            change_loss = chg_dict["loss_change"] * self.change.get("weight", 1.0)
            total_loss = total_loss + change_loss
            loss_dict.update(chg_dict)

        loss_dict["objective"] = total_loss
        return loss_dict


def _pred_device(predictions: Dict[str, torch.Tensor]) -> torch.device:
    for v in predictions.values():
        if isinstance(v, torch.Tensor):
            return v.device
    return torch.device("cpu")


# ===========================================================================
# Change-detection loss
# ===========================================================================

def compute_change_loss(
    predictions: Dict[str, torch.Tensor],
    batch: Dict[str, object],
    pos_weight: float = 5.0,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    """BCE-with-logits change loss over all frame slots, ignoring invalid pixels.

    Frames without labels have an all-False valid mask and drop out automatically.

    Args:
        predictions: Contains ``change_logits`` (B, N, H, W).
        batch: Contains ``change_target`` (B, N, H, W) in {0, 1} and ``change_valid_mask`` (B, N, H, W).
        pos_weight: Weight on changed pixels to offset class imbalance.
    """
    logits_all = predictions["change_logits"]  # (B, N, H, W)

    change_target = batch["change_target"].to(
        device=logits_all.device, dtype=torch.float32
    )  # (B, N, H, W)
    valid_mask = batch["change_valid_mask"].to(device=logits_all.device)  # (B, N, H, W) bool

    if valid_mask.sum() < 1:
        # Guard: no valid pixels in this batch (shouldn't happen normally)
        dummy = (logits_all * 0.0).mean()
        return {"loss_change": dummy}

    # Flatten for masked BCE
    logits_flat = logits_all[valid_mask]      # (M,)
    target_flat = change_target[valid_mask]   # (M,) float32

    pw = torch.tensor(pos_weight, device=logits_all.device, dtype=torch.float32)
    loss = F.binary_cross_entropy_with_logits(
        logits_flat,
        target_flat,
        pos_weight=pw,
        reduction="mean",
    )
    loss = check_and_fix_inf_nan(loss, "loss_change")
    return {"loss_change": loss}


# ===========================================================================
# Camera loss  (ported from VGGT, dormant until GT keys are populated)
# ===========================================================================

def compute_camera_loss(
    pred_dict: Dict,
    batch_data: Dict,
    loss_type: str = "l1",
    gamma: float = 0.6,
    pose_encoding_type: str = "absT_quaR_FoV",
    weight_trans: float = 1.0,
    weight_rot: float = 1.0,
    weight_focal: float = 0.5,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    pred_pose_encodings = pred_dict["pose_enc_list"]
    point_masks   = batch_data["point_masks"]
    valid_frame_mask = point_masks[:, 0].sum(dim=[-1, -2]) > 100
    n_stages = len(pred_pose_encodings)

    gt_extrinsics = batch_data["extrinsics"]
    gt_intrinsics = batch_data["intrinsics"]
    image_hw      = batch_data["images"].shape[-2:]
    gt_pose_enc   = extri_intri_to_pose_encoding(gt_extrinsics, gt_intrinsics, image_hw)

    total_T = total_R = total_FL = torch.tensor(0.0, device=gt_pose_enc.device)
    for stage_idx in range(n_stages):
        w = gamma ** (n_stages - stage_idx - 1)
        pred_stage = pred_pose_encodings[stage_idx]
        if valid_frame_mask.sum() == 0:
            loss_T = loss_R = loss_FL = (pred_stage * 0).mean()
        else:
            loss_T, loss_R, loss_FL = camera_loss_single(
                pred_stage[valid_frame_mask],
                gt_pose_enc[valid_frame_mask],
                loss_type=loss_type,
            )
        total_T  = total_T  + loss_T  * w
        total_R  = total_R  + loss_R  * w
        total_FL = total_FL + loss_FL * w

    avg_T, avg_R, avg_FL = total_T / n_stages, total_R / n_stages, total_FL / n_stages
    camera_loss = avg_T * weight_trans + avg_R * weight_rot + avg_FL * weight_focal
    return {"loss_camera": camera_loss, "loss_T": avg_T, "loss_R": avg_R, "loss_FL": avg_FL}


def camera_loss_single(
    pred_pose_enc: torch.Tensor,
    gt_pose_enc: torch.Tensor,
    loss_type: str = "l1",
):
    if loss_type == "l1":
        loss_T  = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).abs()
        loss_R  = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).abs()
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).abs()
    elif loss_type == "l2":
        loss_T  = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).norm(dim=-1, keepdim=True)
        loss_R  = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).norm(dim=-1)
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).norm(dim=-1)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type!r}")

    loss_T  = check_and_fix_inf_nan(loss_T,  "loss_T")
    loss_R  = check_and_fix_inf_nan(loss_R,  "loss_R")
    loss_FL = check_and_fix_inf_nan(loss_FL, "loss_FL")
    return loss_T.clamp(max=100).mean(), loss_R.mean(), loss_FL.mean()


# ===========================================================================
# Depth loss  (ported from VGGT, dormant until GT keys are populated)
# ===========================================================================

def compute_depth_loss(
    predictions: Dict,
    batch: Dict,
    gamma: float = 1.0,
    alpha: float = 0.2,
    gradient_loss_fn: str = "",
    valid_range: float = -1,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    pred_depth      = predictions["depth"]
    pred_depth_conf = predictions["depth_conf"]
    gt_depth        = check_and_fix_inf_nan(batch["depths"], "gt_depth")[..., None]
    gt_mask         = batch["point_masks"].clone()

    dummy = (pred_depth * 0).mean()
    if gt_mask.sum() < 100:
        return {"loss_conf_depth": dummy, "loss_reg_depth": dummy, "loss_grad_depth": dummy}

    loss_conf, loss_grad, loss_reg = regression_loss(
        pred_depth, gt_depth, gt_mask, conf=pred_depth_conf,
        gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha,
        valid_range=valid_range,
    )
    return {"loss_conf_depth": loss_conf, "loss_reg_depth": loss_reg, "loss_grad_depth": loss_grad}


# ===========================================================================
# Point loss  (ported from VGGT, dormant until GT keys are populated)
# ===========================================================================

def compute_point_loss(
    predictions: Dict,
    batch: Dict,
    gamma: float = 1.0,
    alpha: float = 0.2,
    gradient_loss_fn: str = "",
    valid_range: float = -1,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    pred_pts      = predictions["world_points"]
    pred_pts_conf = predictions["world_points_conf"]
    gt_pts        = check_and_fix_inf_nan(batch["world_points"], "gt_points")
    gt_mask       = batch["point_masks"]

    dummy = (pred_pts * 0).mean()
    if gt_mask.sum() < 100:
        return {"loss_conf_point": dummy, "loss_reg_point": dummy, "loss_grad_point": dummy}

    loss_conf, loss_grad, loss_reg = regression_loss(
        pred_pts, gt_pts, gt_mask, conf=pred_pts_conf,
        gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha,
        valid_range=valid_range,
    )
    return {"loss_conf_point": loss_conf, "loss_reg_point": loss_reg, "loss_grad_point": loss_grad}


# ===========================================================================
# Shared regression loss helpers  (ported from VGGT)
# ===========================================================================

def regression_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    conf: Optional[torch.Tensor] = None,
    gradient_loss_fn: str = "",
    gamma: float = 1.0,
    alpha: float = 0.2,
    valid_range: float = -1,
):
    bb, ss, hh, ww, nc = pred.shape
    loss_reg  = torch.norm(gt[mask] - pred[mask], dim=-1)
    loss_reg  = check_and_fix_inf_nan(loss_reg, "loss_reg")
    loss_conf = gamma * loss_reg * conf[mask] - alpha * torch.log(conf[mask])
    loss_conf = check_and_fix_inf_nan(loss_conf, "loss_conf")

    loss_grad = torch.tensor(0.0, device=pred.device)
    if gradient_loss_fn:
        to_feed_conf = conf.reshape(bb * ss, hh, ww) if "conf" in gradient_loss_fn else None
        if "normal" in gradient_loss_fn:
            loss_grad = gradient_loss_multi_scale_wrapper(
                pred.reshape(bb * ss, hh, ww, nc),
                gt.reshape(bb * ss, hh, ww, nc),
                mask.reshape(bb * ss, hh, ww),
                gradient_loss_fn=normal_loss, scales=3, conf=to_feed_conf,
            )
        elif "grad" in gradient_loss_fn:
            loss_grad = gradient_loss_multi_scale_wrapper(
                pred.reshape(bb * ss, hh, ww, nc),
                gt.reshape(bb * ss, hh, ww, nc),
                mask.reshape(bb * ss, hh, ww),
                gradient_loss_fn=gradient_loss, conf=to_feed_conf,
            )

    loss_conf = _reduce_loss(loss_conf, valid_range, "loss_conf")
    loss_reg  = _reduce_loss(loss_reg,  valid_range, "loss_reg")
    return loss_conf, loss_grad, loss_reg


def _reduce_loss(
    loss_tensor: torch.Tensor, valid_range: float, name: str
) -> torch.Tensor:
    if loss_tensor.numel() == 0:
        return torch.tensor(0.0, device=loss_tensor.device)
    if valid_range > 0:
        loss_tensor = filter_by_quantile(loss_tensor, valid_range)
    loss_tensor = check_and_fix_inf_nan(loss_tensor, name)
    return loss_tensor.mean()


def gradient_loss_multi_scale_wrapper(prediction, target, mask, scales=4,
                                       gradient_loss_fn=None, conf=None):
    total = torch.tensor(0.0, device=prediction.device)
    for scale in range(scales):
        step = 2 ** scale
        total = total + gradient_loss_fn(
            prediction[:, ::step, ::step],
            target[:, ::step, ::step],
            mask[:, ::step, ::step],
            conf=conf[:, ::step, ::step] if conf is not None else None,
        )
    return total / scales


def normal_loss(prediction, target, mask, cos_eps=1e-8, conf=None,
                gamma=1.0, alpha=0.2):
    pred_n, pred_v = point_map_to_normal(prediction, mask, eps=cos_eps)
    gt_n,   gt_v   = point_map_to_normal(target,     mask, eps=cos_eps)
    all_valid = pred_v & gt_v
    if all_valid.sum() < 10:
        return torch.tensor(0.0, device=prediction.device)

    dot = torch.clamp(
        (pred_n[all_valid] * gt_n[all_valid]).sum(dim=-1),
        -1 + cos_eps, 1 - cos_eps,
    )
    loss = 1 - dot
    if loss.numel() < 10:
        return torch.tensor(0.0, device=prediction.device)
    loss = check_and_fix_inf_nan(loss, "normal_loss")
    if conf is not None:
        conf_e = conf[None].expand(4, -1, -1, -1)[all_valid]
        loss = gamma * loss * conf_e - alpha * torch.log(conf_e)
    return loss.mean()


def gradient_loss(prediction, target, mask, conf=None, gamma=1.0, alpha=0.2):
    mask = mask[..., None].expand_as(prediction)
    diff = (prediction - target) * mask
    grad_x = (diff[:, :, 1:] - diff[:, :, :-1]).abs().clamp(max=100)
    grad_y = (diff[:, 1:, :] - diff[:, :-1, :]).abs().clamp(max=100)
    mx = mask[:, :, 1:] * mask[:, :, :-1]
    my = mask[:, 1:, :] * mask[:, :-1, :]
    grad_x = grad_x * mx;  grad_y = grad_y * my
    if conf is not None:
        c = conf[..., None].expand_as(prediction)
        cx = c[:, :, 1:];  cy = c[:, 1:, :]
        grad_x = gamma * grad_x * cx - alpha * torch.log(cx)
        grad_y = gamma * grad_y * cy - alpha * torch.log(cy)
    denom = mask.sum()
    if denom == 0:
        return torch.tensor(0.0, device=prediction.device)
    return (grad_x.sum() + grad_y.sum()) / denom


def point_map_to_normal(point_map: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6):
    with torch.cuda.amp.autocast(enabled=False):
        pm = F.pad(mask.float(), (1,1,1,1)).bool()
        pts = F.pad(point_map.permute(0,3,1,2), (1,1,1,1)).permute(0,2,3,1)
        c = pts[:, 1:-1, 1:-1]; u = pts[:, :-2, 1:-1]
        l = pts[:, 1:-1, :-2];  d = pts[:, 2:,  1:-1]; r = pts[:, 1:-1, 2:]
        n1 = torch.cross(u-c, l-c, dim=-1)
        n2 = torch.cross(l-c, d-c, dim=-1)
        n3 = torch.cross(d-c, r-c, dim=-1)
        n4 = torch.cross(r-c, u-c, dim=-1)
        v1 = pm[:,:-2,1:-1] & pm[:,1:-1,1:-1] & pm[:,1:-1,:-2]
        v2 = pm[:,1:-1,:-2] & pm[:,1:-1,1:-1] & pm[:,2:,1:-1]
        v3 = pm[:,2:,1:-1]  & pm[:,1:-1,1:-1] & pm[:,1:-1,2:]
        v4 = pm[:,1:-1,2:]  & pm[:,1:-1,1:-1] & pm[:,:-2,1:-1]
        normals = F.normalize(torch.stack([n1,n2,n3,n4]), p=2, dim=-1, eps=eps)
        valids  = torch.stack([v1,v2,v3,v4])
    return normals, valids


def filter_by_quantile(
    loss_tensor: torch.Tensor,
    valid_range: float,
    min_elements: int = 1000,
    hard_max: float = 100,
) -> torch.Tensor:
    if loss_tensor.numel() <= min_elements:
        return loss_tensor
    if loss_tensor.numel() > 100_000_000:
        idx = torch.randperm(loss_tensor.numel(), device=loss_tensor.device)[:1_000_000]
        loss_tensor = loss_tensor.view(-1)[idx]
    loss_tensor = loss_tensor.clamp(max=hard_max)
    k = max(1, round(valid_range * loss_tensor.numel()))
    thresh = loss_tensor.kthvalue(k)[0]
    mask = loss_tensor < min(thresh.item(), hard_max)
    return loss_tensor[mask] if mask.sum() > min_elements else loss_tensor
