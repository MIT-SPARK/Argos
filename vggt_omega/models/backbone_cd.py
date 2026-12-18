"""Backbone-swap ablation models: DINOv2 and Pi3 in place of the VGGT-Omega aggregator.

They reuse CameraReader, InterSessionCrossAttention and ChangeHead unchanged. Both
backbones use 14px patches: inputs are resized to a multiple of 14 inside the model, and the
logits are resized back, so data and metrics match the other ablation arms. The backbone
packages are imported lazily (install them with ``scripts/install_baselines.sh --with-backbones``).
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from vggt_omega.models.camera_reader import CameraReader
from vggt_omega.models.inter_session_attn import InterSessionCrossAttention
from vggt_omega.models.heads.change_head import ChangeHead

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]
_HEAD_NOMINAL_PATCH = 16


def _amp_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class FrameTokenProjector(nn.Module):
    """``LayerNorm + Linear`` mapping a backbone's per-frame token to ``CameraReader``'s dim."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, eps=1e-5)
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))


class BackboneCDBase(nn.Module):
    """Shared CD machinery on top of a frozen patch-14 backbone. Subclasses build
    ``self.backbone`` and implement :meth:`_extract`.
    """

    PRETRAINED_MODULES = ("backbone",)

    backbone_patch_size: int = 14

    def __init__(
        self,
        token_dim: int,
        frame_token_dim: int | None,
        num_backbone_layers: int,
        cd_intermediate_layer_idx: list[int],
        cd_out_channels: list[int] = [256, 512, 1024, 1024],
        cd_resize_scales: list[float] | None = None,
        enable_inter_session_attn: bool = True,
        inter_session_attn_block_type: str = "full",
        inter_session_attn_num_heads: int = 16,
        camera_reader_type: str | None = None,
        camera_reader_hidden_ratio: float = 0.5,
        camera_reader_use_residual: bool = True,
        project_frame_token: bool = True,
    ) -> None:
        super().__init__()
        if len(cd_out_channels) != len(cd_intermediate_layer_idx):
            raise ValueError(
                f"cd_out_channels (len={len(cd_out_channels)}) must match "
                f"cd_intermediate_layer_idx (len={len(cd_intermediate_layer_idx)})."
            )
        bad = [i for i in cd_intermediate_layer_idx if i < 0 or i >= num_backbone_layers]
        if bad:
            raise ValueError(
                f"cd_intermediate_layer_idx entries {bad} out of range for a "
                f"{num_backbone_layers}-layer backbone."
            )
        self.token_dim = token_dim
        self.num_backbone_layers = num_backbone_layers
        self.cd_intermediate_layer_idx = list(cd_intermediate_layer_idx)

        self.change_head = ChangeHead(
            dim_in=token_dim,
            patch_size=_HEAD_NOMINAL_PATCH,
            out_channels=cd_out_channels,
            intermediate_layer_idx=self.cd_intermediate_layer_idx,
            resize_scales=cd_resize_scales,
        )
        self.inter_session_attn = (
            InterSessionCrossAttention(
                dim=token_dim,
                num_heads=inter_session_attn_num_heads,
                cd_intermediate_layer_idx=self.cd_intermediate_layer_idx,
                block_type=inter_session_attn_block_type,
            )
            if enable_inter_session_attn
            else None
        )
        self.camera_reader_type = camera_reader_type
        if camera_reader_type:
            if frame_token_dim is None:
                raise ValueError(f"{type(self).__name__} cannot provide a frame token for CameraReader.")
            self.frame_token_proj = (
                FrameTokenProjector(frame_token_dim, token_dim) if project_frame_token else nn.Identity()
            )
            self.camera_reader = CameraReader(
                dim=token_dim,
                reader_type=camera_reader_type,
                cd_intermediate_layer_idx=self.cd_intermediate_layer_idx,
                hidden_ratio=camera_reader_hidden_ratio,
                use_residual=camera_reader_use_residual,
            )
        else:
            self.frame_token_proj = None
            self.camera_reader = None

    # -- subclass API ---------------------------------------------------------------

    def _extract(
        self, images: torch.Tensor, need_frame_token: bool
    ) -> tuple[list[torch.Tensor | None], int, torch.Tensor | None]:
        """Run the frozen backbone on (B, N, 3, h, w) images, h and w multiples of 14.

        Returns:
            ``(tokens_list, patch_token_start, frame_tokens)``: per-layer (B, N, tokens, dim)
            at the CD layers, and (B, N, dim) frame tokens or ``None`` if not requested.
        """
        raise NotImplementedError

    def _backbone_modules(self) -> list[nn.Module]:
        return [self.backbone]

    # -- forward --------------------------------------------------------------------

    def forward(self, images: torch.Tensor, num_session_a: int | None = None) -> dict[str, torch.Tensor]:
        if images.dim() == 4:
            images = images.unsqueeze(0)
        batch_size, num_frames, _, height, width = images.shape
        p = self.backbone_patch_size
        gh, gw = max(1, round(height / p)), max(1, round(width / p))

        x = images
        if (gh * p, gw * p) != (height, width):
            x = F.interpolate(
                images.reshape(batch_size * num_frames, 3, height, width).float(),
                size=(gh * p, gw * p),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).clamp_(0, 1).reshape(batch_size, num_frames, 3, gh * p, gw * p)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=_amp_dtype()):
            tokens_list, patch_token_start, frame_tokens = self._extract(
                x, need_frame_token=self.camera_reader is not None
            )

        amp_dtype = _amp_dtype()
        with torch.autocast(device_type="cuda", enabled=False):
            cd_tokens_list = tokens_list
            if self.camera_reader is not None:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    cam = self.frame_token_proj(frame_tokens)
                    cd_tokens_list = self.camera_reader(cd_tokens_list, cam, patch_token_start)
            if self.inter_session_attn is not None:
                m = num_session_a if num_session_a is not None else num_frames // 2
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    cd_tokens_list = self.inter_session_attn(cd_tokens_list, m)

            hp = _HEAD_NOMINAL_PATCH
            head_images = images.new_zeros((1, 1, 1, 1, 1)).expand(batch_size, num_frames, 3, gh * hp, gw * hp)
            change_logits, change_conf = self.change_head(
                cd_tokens_list, images=head_images, patch_token_start=patch_token_start
            )
            if change_logits.shape[-2:] != (height, width):
                change_logits = _resize_bn(change_logits, height, width)
                change_conf = _resize_bn(change_conf, height, width)

        predictions = {"change_logits": change_logits, "change_conf": change_conf}
        if not self.training:
            predictions["change_prob"] = torch.sigmoid(change_logits)
            predictions["images"] = images
        return predictions

    # -- training helpers -----------------------------------------------------------

    def warm_start_change_head_from_depth(self) -> None:
        raise NotImplementedError(
            f"{type(self).__name__}'s backbone has no DPT depth head compatible with ChangeHead; "
            "the change_head trains from scratch (documented asymmetry, same as SAMCD)."
        )

    def freeze_for_cd_training(self) -> None:
        for module in self._backbone_modules():
            for p in module.parameters():
                p.requires_grad = False
            module.eval()
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[freeze] {type(self).__name__}: backbone frozen; {n:,} trainable CD parameters.")

    def train(self, mode: bool = True) -> "BackboneCDBase":
        super().train(mode)
        for module in self._backbone_modules():
            module.eval()
        return self


def _resize_bn(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    b, n = x.shape[:2]
    out = F.interpolate(x.reshape(b * n, 1, *x.shape[-2:]), size=(height, width), mode="bilinear", align_corners=False)
    return out.reshape(b, n, height, width)


def _load_state_dict_file(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    return sd


# ======================================================================================
# DINOv2 (2D foundation model; per-frame only, no inter-frame attention)
# ======================================================================================

DINOV2_CONFIGS = {
    # name: (hub fn, embed_dim, depth, default ckpt filename)
    "vitl14_reg": ("dinov2_vitl14_reg", 1024, 24, "dinov2_vitl14_reg4_pretrain.pth"),
    "vitb14_reg": ("dinov2_vitb14_reg", 768, 12, "dinov2_vitb14_reg4_pretrain.pth"),
}


class DINOv2CD(BackboneCDBase):
    """DINOv2 ViT-L (with registers) backbone; normed block outputs at layers [4, 11, 17, 23].

    The CLS token stands in for the camera token. No inter-frame attention, so
    ``inter_session_attn`` is the only cross-session path; the CD head trains from scratch.
    """

    def __init__(
        self,
        variant: str = "vitl14_reg",
        checkpoint: str | None = None,
        cd_intermediate_layer_idx: list[int] | None = None,
        **kwargs,
    ) -> None:
        from dinov2.hub import backbones as dinov2_backbones

        if variant not in DINOV2_CONFIGS:
            raise ValueError(f"Unsupported DINOv2 variant {variant!r}; use one of {list(DINOV2_CONFIGS)}.")
        fn_name, embed_dim, depth, default_ckpt = DINOV2_CONFIGS[variant]
        if cd_intermediate_layer_idx is None:
            cd_intermediate_layer_idx = [4, 11, 17, 23] if depth == 24 else [2, 5, 8, 11]
        if not kwargs.get("enable_inter_session_attn", True):
            warnings.warn("DINOv2CD without inter_session_attn has no cross-session path at all.", stacklevel=2)
        super().__init__(
            token_dim=embed_dim,
            frame_token_dim=embed_dim,
            num_backbone_layers=depth,
            cd_intermediate_layer_idx=cd_intermediate_layer_idx,
            **kwargs,
        )
        self.backbone = getattr(dinov2_backbones, fn_name)(pretrained=False)
        ckpt = checkpoint or f"checkpoints/backbones/{default_ckpt}"
        missing, unexpected = self.backbone.load_state_dict(_load_state_dict_file(ckpt), strict=False)
        missing = [k for k in missing if k != "mask_token"]
        if missing or unexpected:
            raise RuntimeError(f"DINOv2 checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        self.register_buffer("_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.patch_token_start = 1 + self.backbone.num_register_tokens
        self.freeze_for_cd_training()

    def _extract(self, images, need_frame_token):
        b, n, _, h, w = images.shape
        flat = (images.reshape(b * n, 3, h, w) - self._mean) / self._std
        layers = sorted(set(self.cd_intermediate_layer_idx))
        outs = self.backbone._get_intermediate_layers_not_chunked(flat, layers)
        tokens_list: list[torch.Tensor | None] = [None] * self.num_backbone_layers
        for idx, out in zip(layers, outs):
            out = self.backbone.norm(out)
            tokens_list[idx] = out.reshape(b, n, out.shape[1], out.shape[2])
        frame_tokens = None
        if need_frame_token:
            frame_tokens = tokens_list[layers[-1]][:, :, 0]  # normed CLS of the deepest CD layer
        return tokens_list, self.patch_token_start, frame_tokens


# ======================================================================================
# Pi3 (geometric foundation model; DINOv2-L encoder + 36-block alternating decoder)
# ======================================================================================


class Pi3CD(BackboneCDBase):
    """Pi3 backbone; layer ``l`` concatenates decoder blocks (2l, 2l+1) (frame + global), 2048 channels.

    Default CD layers [3, 8, 13, 17] are the depth-proportional analogue of [4, 11, 17, 23].
    The camera token is Pi3's CameraHead feature before ``fc_t``/``fc_rot``, lifted to 2048.
    """

    def __init__(
        self,
        checkpoint: str | None = None,
        cd_intermediate_layer_idx: list[int] | None = None,
        **kwargs,
    ) -> None:
        from pi3.models.pi3 import Pi3

        if cd_intermediate_layer_idx is None:
            cd_intermediate_layer_idx = [3, 8, 13, 17]
        super().__init__(
            token_dim=2048,
            frame_token_dim=512,
            num_backbone_layers=18,
            cd_intermediate_layer_idx=cd_intermediate_layer_idx,
            **kwargs,
        )
        self.backbone = Pi3()
        ckpt = checkpoint or "checkpoints/backbones/pi3_model.safetensors"
        missing, unexpected = self.backbone.load_state_dict(_load_state_dict_file(ckpt), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Pi3 checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        # Drop the point/conf branches we never use (saves ~0.2B params of VRAM).
        self.backbone.point_decoder = None
        self.backbone.point_head = None
        self.backbone.conf_decoder = None
        self.backbone.conf_head = None
        assert len(self.backbone.decoder) == 2 * self.num_backbone_layers
        self.freeze_for_cd_training()

    def _extract(self, images, need_frame_token):
        m = self.backbone
        b, n, _, h, w = images.shape
        imgs = (images - m.image_mean) / m.image_std
        imgs = imgs.reshape(b * n, 3, h, w)
        hidden = m.encoder(imgs, is_training=True)
        if isinstance(hidden, dict):
            hidden = hidden["x_norm_patchtokens"]

        # --- mirrors Pi3.decode, but keeps per-layer (frame, global) outputs ---
        reg = m.register_token.repeat(b, n, 1, 1).reshape(b * n, *m.register_token.shape[-2:])
        hidden = torch.cat([reg.to(hidden.dtype), hidden], dim=1)
        hw = hidden.shape[1]
        pos = m.position_getter(b * n, h // m.patch_size, w // m.patch_size, hidden.device)
        pos = pos + 1
        pos_special = torch.zeros(b * n, m.patch_start_idx, 2, device=hidden.device, dtype=pos.dtype)
        pos = torch.cat([pos_special, pos], dim=1)

        needed = set(self.cd_intermediate_layer_idx)
        if need_frame_token:
            needed.add(self.num_backbone_layers - 1)
        tokens_list: list[torch.Tensor | None] = [None] * self.num_backbone_layers
        frame_out = None
        for i, blk in enumerate(m.decoder):
            if i % 2 == 0:
                pos = pos.reshape(b * n, hw, -1)
                hidden = hidden.reshape(b * n, hw, -1)
            else:
                pos = pos.reshape(b, n * hw, -1)
                hidden = hidden.reshape(b, n * hw, -1)
            hidden = blk(hidden, xpos=pos)
            layer = i // 2
            if layer in needed:
                if i % 2 == 0:
                    frame_out = hidden.reshape(b, n, hw, -1)
                else:
                    tokens_list[layer] = torch.cat([frame_out, hidden.reshape(b, n, hw, -1)], dim=-1)
            if i // 2 > max(needed):
                break

        frame_tokens = None
        if need_frame_token:
            final = tokens_list[self.num_backbone_layers - 1].reshape(b * n, hw, -1)
            cam_hidden = m.camera_decoder(final, xpos=pos.reshape(b * n, hw, -1))
            feat = cam_hidden[:, m.patch_start_idx :]
            for blk in m.camera_head.res_conv:
                feat = blk(feat)
            feat = feat.mean(dim=1)  # == AdaptiveAvgPool2d(1) over the patch grid
            feat = m.camera_head.more_mlps(feat)  # (B*N, 512): pose-supervised per-frame feature
            frame_tokens = feat.reshape(b, n, -1)
            if self.num_backbone_layers - 1 not in self.cd_intermediate_layer_idx:
                tokens_list[self.num_backbone_layers - 1] = None
        return tokens_list, m.patch_start_idx, frame_tokens


BACKBONE_CD_CLASSES = {"dinov2": DINOv2CD, "pi3": Pi3CD}
