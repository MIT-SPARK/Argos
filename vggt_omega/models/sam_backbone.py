# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-layer SAM ViT image encoder, for the ``SAMCD`` backbone-ablation model.

Reference implementation: ``cd_baselines/TERDNet/src/terdnet/model/backbone.py``'s
``_ImageEncoderViTMultiLayer`` / ``build_sam_image_encoder``. Reimplemented here (not
imported) so ``vggt_omega/`` — the library — has no dependency on ``cd_baselines/`` —
external baseline integrations.
"""

import os
from typing import List, Tuple

import torch
import torch.nn.functional as F
from segment_anything import sam_model_registry
from segment_anything.modeling import ImageEncoderViT

# SAM's per-variant embedding dim and depth (from segment_anything.build_sam).
SAM_EMBED_DIM = {"vit_b": 768, "vit_l": 1024, "vit_h": 1280}
SAM_DEPTH = {"vit_b": 12, "vit_l": 24, "vit_h": 32}
# SAM's encoder_global_attn_indexes -- the blocks with full-image (non-windowed)
# receptive field. Used as the default CD-input layer set: these are the only
# blocks whose features aren't limited to a 14x14-token local window.
SAM_DEFAULT_LAYER_INDICES = {
    "vit_b": [2, 5, 8, 11],
    "vit_l": [5, 11, 17, 23],
    "vit_h": [7, 15, 23, 31],
}
_ENV_VAR = {"vit_b": "SAM_CKPT_VIT_B", "vit_l": "SAM_CKPT_VIT_L", "vit_h": "SAM_CKPT_VIT_H"}
_DEFAULT_CKPT_NAME = {
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_h": "sam_vit_h_4b8939.pth",
}


def resolve_sam_checkpoint(variant: str, checkpoint: str | None = None) -> str:
    """Resolve a SAM checkpoint path: explicit arg -> $SAM_CKPT_VIT_{B,L,H} ->
    ``third_party/segment-anything/checkpoints/<default name>`` (repo-root relative).
    """
    if checkpoint:
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")
        return checkpoint

    env_val = os.environ.get(_ENV_VAR[variant])
    if env_val:
        if not os.path.isfile(env_val):
            raise FileNotFoundError(f"SAM checkpoint from ${_ENV_VAR[variant]} not found: {env_val}")
        return env_val

    default_path = os.path.join(
        "third_party", "segment-anything", "checkpoints", _DEFAULT_CKPT_NAME[variant]
    )
    if not os.path.isfile(default_path):
        raise FileNotFoundError(
            f"No SAM checkpoint given, ${_ENV_VAR[variant]} is unset, and the default path "
            f"{default_path!r} does not exist. Pass sam_checkpoint explicitly, or place the "
            f"checkpoint at that path (relative to the current working directory)."
        )
    return default_path


class _ImageEncoderViTMultiLayer(ImageEncoderViT):
    """SAM ``ImageEncoderViT`` that also returns per-block features and accepts any resolution.

    Adds no parameters (attached by reassigning ``__class__``), so stock checkpoints load
    strictly; ``pos_embed`` is resized to the input token grid.
    """

    def _resized_pos_embed(self, grid_h: int, grid_w: int) -> torch.Tensor:
        pe = self.pos_embed  # (1, H, W, C)
        if pe.shape[1] == grid_h and pe.shape[2] == grid_w:
            return pe
        pe = pe.permute(0, 3, 1, 2)  # (1, C, H, W)
        pe = F.interpolate(pe, size=(grid_h, grid_w), mode="bicubic", align_corners=False)
        return pe.permute(0, 2, 3, 1).contiguous()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + self._resized_pos_embed(x.shape[1], x.shape[2])

        intermediates: List[torch.Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            intermediates.append(x)  # (B, grid_h, grid_w, embed_dim), BHWC

        out = self.neck(x.permute(0, 3, 1, 2))
        return out, intermediates


def build_sam_multi_layer_encoder(variant: str, checkpoint: str | None = None) -> _ImageEncoderViTMultiLayer:
    """Build the SAM ViT image encoder for *variant*, returning a
    :class:`_ImageEncoderViTMultiLayer` whose ``forward`` yields
    ``(neck_output, per_block_features)``. *checkpoint* resolved via
    :func:`resolve_sam_checkpoint` if not already a valid path.
    """
    variant = variant.lower().strip()
    if variant not in sam_model_registry:
        raise ValueError(f"Unsupported SAM variant {variant!r}. Use one of {list(sam_model_registry)}.")
    ckpt_path = resolve_sam_checkpoint(variant, checkpoint)
    sam = sam_model_registry[variant](checkpoint=ckpt_path)
    encoder = sam.image_encoder
    encoder.__class__ = _ImageEncoderViTMultiLayer
    return encoder
