# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SAMCD: backbone-swap ablation that replaces the VGGT aggregator with a frozen SAM ViT.

It reuses CameraReader, InterSessionCrossAttention and ChangeHead unchanged. Differences from
Argos: no camera token (a pooled frame token feeds CameraReader), no depth-head warm start,
and no inter-frame attention in the backbone, so ``inter_session_attn`` is the only
cross-session path.
"""

import warnings

import torch
import torch.nn as nn

from vggt_omega.models.camera_reader import CameraReader
from vggt_omega.models.inter_session_attn import InterSessionCrossAttention
from vggt_omega.models.heads.change_head import ChangeHead
from vggt_omega.models.sam_backbone import (
    SAM_DEFAULT_LAYER_INDICES,
    SAM_EMBED_DIM,
    build_sam_multi_layer_encoder,
)

# SAM's normalization equals ImageNet mean/std, the same as the Aggregator's, so inputs
# stay [0, 1] floats as for Argos.
_SAM_MEAN = [0.485, 0.456, 0.406]
_SAM_STD = [0.229, 0.224, 0.225]


class FrameTokenPooler(nn.Module):
    """Per-frame stand-in for the camera token: mean-pooled patch tokens -> LayerNorm -> Linear."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.proj = nn.Linear(dim, dim)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        # patch_tokens: (B, N, num_patches, dim) -> (B, N, dim)
        pooled = patch_tokens.mean(dim=2)
        return self.proj(self.norm(pooled))


class SAMCD(nn.Module):
    """SAM-backbone CD model with the same ``forward(images, num_session_a)`` contract as Argos.

    Returns ``change_logits``/``change_conf`` (plus ``change_prob``/``images`` in eval mode);
    there are no pose or depth outputs.
    """

    PRETRAINED_MODULES = ("sam",)

    def __init__(
        self,
        sam_variant: str = "vit_b",
        sam_checkpoint: str | None = None,
        freeze_sam: bool = True,
        sam_chunk_size: int | None = None,
        patch_size: int = 16,
        cd_intermediate_layer_idx: list[int] | None = None,
        cd_out_channels: list[int] = [256, 512, 1024, 1024],
        cd_resize_scales: list[float] | None = None,
        enable_inter_session_attn: bool = True,
        inter_session_attn_block_type: str = "full",
        inter_session_attn_num_heads: int = 12,
        camera_reader_type: str | None = None,
        camera_reader_hidden_ratio: float = 0.5,
        camera_reader_use_residual: bool = True,
    ) -> None:
        super().__init__()

        sam_variant = sam_variant.lower().strip()
        if sam_variant not in SAM_EMBED_DIM:
            raise ValueError(f"Unsupported sam_variant={sam_variant!r}. Use one of {list(SAM_EMBED_DIM)}.")

        if cd_intermediate_layer_idx is None:
            cd_intermediate_layer_idx = list(SAM_DEFAULT_LAYER_INDICES[sam_variant])
        if len(cd_out_channels) != len(cd_intermediate_layer_idx):
            raise ValueError(
                f"cd_out_channels (len={len(cd_out_channels)}) must match "
                f"cd_intermediate_layer_idx (len={len(cd_intermediate_layer_idx)})."
            )

        self.sam_variant = sam_variant
        self.patch_size = patch_size
        self.freeze_sam = freeze_sam
        self.sam_chunk_size = sam_chunk_size
        self.cd_intermediate_layer_idx = list(cd_intermediate_layer_idx)
        embed_dim = SAM_EMBED_DIM[sam_variant]
        self.embed_dim = embed_dim

        if not enable_inter_session_attn:
            warnings.warn(
                "SAMCD constructed with enable_inter_session_attn=False: SAM has no inter-frame "
                "attention of its own, so the change-detection head will see purely per-frame "
                "features with no mechanism to compare session A against session B. This is a "
                "valid 'no cross-session path' floor to measure, but is not a meaningful CD "
                "model on its own -- make sure that's the intended arm.",
                stacklevel=2,
            )

        self.sam = build_sam_multi_layer_encoder(sam_variant, sam_checkpoint)
        self.register_buffer("_sam_mean", torch.tensor(_SAM_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_sam_std", torch.tensor(_SAM_STD).view(1, 3, 1, 1), persistent=False)
        if freeze_sam:
            for p in self.sam.parameters():
                p.requires_grad = False
            self.sam.eval()

        self.change_head = ChangeHead(
            dim_in=embed_dim,
            patch_size=patch_size,
            out_channels=cd_out_channels,
            intermediate_layer_idx=self.cd_intermediate_layer_idx,
            resize_scales=cd_resize_scales,
        )

        self.inter_session_attn = (
            InterSessionCrossAttention(
                dim=embed_dim,
                num_heads=inter_session_attn_num_heads,
                cd_intermediate_layer_idx=self.cd_intermediate_layer_idx,
                block_type=inter_session_attn_block_type,
            )
            if enable_inter_session_attn
            else None
        )

        self.camera_reader_type = camera_reader_type
        if camera_reader_type:
            self.frame_token_pooler = FrameTokenPooler(dim=embed_dim)
            self.camera_reader = CameraReader(
                dim=embed_dim,
                reader_type=camera_reader_type,
                cd_intermediate_layer_idx=self.cd_intermediate_layer_idx,
                hidden_ratio=camera_reader_hidden_ratio,
                use_residual=camera_reader_use_residual,
            )
        else:
            self.frame_token_pooler = None
            self.camera_reader = None

    # ------------------------------------------------------------------
    # Backbone
    # ------------------------------------------------------------------

    def _run_sam(self, images: torch.Tensor) -> list[torch.Tensor | None]:
        """Run SAM on (B, N, 3, H, W) images in [0, 1].

        Returns:
            One entry per SAM block: (B, N, num_patches, embed_dim) at the CD layers, else None.
        """
        batch_size, num_frames, _, height, width = images.shape
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"SAMCD's SAM ViT encoder uses patch size {self.patch_size}; H, W must be "
                f"multiples of it. Got H={height}, W={width}."
            )

        flat = images.reshape(batch_size * num_frames, 3, height, width)
        flat = (flat - self._sam_mean) / self._sam_std

        needed = set(self.cd_intermediate_layer_idx)
        chunk_size = self.sam_chunk_size or flat.shape[0]

        collected: dict[int, list[torch.Tensor]] = {idx: [] for idx in needed}
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        grad_context = torch.no_grad() if self.freeze_sam else torch.enable_grad()
        with grad_context, torch.autocast(device_type="cuda", dtype=amp_dtype):
            for start in range(0, flat.shape[0], chunk_size):
                chunk = flat[start : start + chunk_size]
                _, intermediates = self.sam(chunk)  # neck output discarded (unused downstream)
                for idx in needed:
                    if idx < 0 or idx >= len(intermediates):
                        raise IndexError(
                            f"cd_intermediate_layer_idx entry {idx} out of range for SAM "
                            f"variant {self.sam_variant!r} ({len(intermediates)} blocks)."
                        )
                    collected[idx].append(intermediates[idx])

        num_blocks = len(self.sam.blocks)
        sam_tokens_list: list[torch.Tensor | None] = [None] * num_blocks
        for idx, chunks in collected.items():
            feat = torch.cat(chunks, dim=0)  # (B*N, gh, gw, C), BHWC
            gh, gw, c = feat.shape[1], feat.shape[2], feat.shape[3]
            feat = feat.reshape(batch_size, num_frames, gh * gw, c)
            sam_tokens_list[idx] = feat

        return sam_tokens_list

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, images: torch.Tensor, num_session_a: int | None = None) -> dict[str, torch.Tensor]:
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        sam_tokens_list = self._run_sam(images)
        patch_token_start = 0
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        # As in Argos: the change head runs in fp32; camera_reader and inter_session_attn
        # re-enable autocast for speed.
        with torch.autocast(device_type="cuda", enabled=False):
            cd_tokens_list = sam_tokens_list
            if self.camera_reader is not None:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    patch_tokens = sam_tokens_list[self.cd_intermediate_layer_idx[0]]
                    frame_tokens = self.frame_token_pooler(patch_tokens)
                    cd_tokens_list = self.camera_reader(cd_tokens_list, frame_tokens, patch_token_start)

            if self.inter_session_attn is not None:
                num_frames = images.shape[1]
                m = num_session_a if num_session_a is not None else num_frames // 2
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    cd_tokens_list = self.inter_session_attn(cd_tokens_list, m)

            change_logits, change_conf = self.change_head(
                cd_tokens_list,
                images=images,
                patch_token_start=patch_token_start,
            )

        predictions = {"change_logits": change_logits, "change_conf": change_conf}
        if not self.training:
            predictions["change_prob"] = torch.sigmoid(change_logits)
            predictions["images"] = images
        return predictions

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------

    def warm_start_change_head_from_depth(self) -> None:
        raise NotImplementedError(
            "SAMCD has no depth head to warm-start from (SAM provides no pretrained dense "
            "prediction head). Its change_head always trains from scratch -- this "
            "is a known, documented asymmetry vs. Argos's default cd_warm_start=True."
        )

    def freeze_for_cd_training(self) -> None:
        """Freeze the SAM encoder; all CD modules stay trainable."""
        for p in self.sam.parameters():
            p.requires_grad = False
        self.sam.eval()

    def train(self, mode: bool = True) -> "SAMCD":
        """Keep the frozen SAM encoder in eval mode after ``model.train()``."""
        super().train(mode)
        if self.freeze_sam:
            self.sam.eval()
        return self
