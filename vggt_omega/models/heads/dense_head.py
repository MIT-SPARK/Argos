# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""DenseHead: DPT-style multi-scale decoder for depth and confidence."""

# Inspired by https://github.com/DepthAnything/Depth-Anything-V2

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import create_uv_grid, position_grid_to_embed


class DenseHead(nn.Module):
    """Dense prediction head used by the released VGGT-Omega checkpoints."""

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 16,
        features: int = 256,
        out_channels: list[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: list[int] = [4, 11, 17, 23],
        resize_scales: list[float] | None = None,
    ) -> None:
        super().__init__()

        if patch_size % 4 != 0:
            raise ValueError(
                "DenseHead expects patch_size divisible by 4 because the fused feature is decoded "
                f"from 1/4 scale. Got patch_size={patch_size}."
            )

        num_scales = len(intermediate_layer_idx)
        if num_scales < 1:
            raise ValueError("DenseHead requires at least one intermediate layer.")
        if len(out_channels) != num_scales:
            raise ValueError(
                f"out_channels (len={len(out_channels)}) must match intermediate_layer_idx "
                f"(len={num_scales})."
            )

        if resize_scales is None:
            # Power-of-two ladder starting at 4.0; [4.0, 2.0, 1.0, 0.5] for 4 scales.
            resize_scales = [2.0 ** (2 - i) for i in range(num_scales)]
        elif len(resize_scales) != num_scales:
            raise ValueError(
                f"resize_scales (len={len(resize_scales)}) must match intermediate_layer_idx "
                f"(len={num_scales})."
            )

        # Output resolution is H * resize_scales[0] / 4 (the final pixel_shuffle factor is
        # fixed), so only resize_scales[0] == 4.0 reproduces the input size.
        if not math.isclose(resize_scales[0], 4.0, rel_tol=1e-6):
            raise ValueError(
                f"resize_scales[0] must be 4.0, got {resize_scales[0]} (full ladder: "
                f"{resize_scales}). The finest pyramid level sets the fused feature's "
                "resolution, which pixel_shuffle(patch_size // 4) then upsamples to full "
                "image resolution: out = H * resize_scales[0] / 4. Any other leading value "
                f"silently yields {resize_scales[0] / 4:g}x image resolution."
            )

        self.patch_size = patch_size
        self.intermediate_layer_idx = intermediate_layer_idx
        self.resize_scales = resize_scales
        self.final_shuffle_factor = patch_size // 4
        self.norm = nn.LayerNorm(dim_in, eps=1e-5)

        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                _make_dense_resize_layer(channels=oc, resize_scale=scale)
                for oc, scale in zip(out_channels, resize_scales)
            ]
        )

        self.scratch = _make_scratch(out_channels, features)
        self.scratch.stem_transpose = None
        for i in range(num_scales):
            # Named layer{i+1}_rn / refinenet{i+1} to match the original 4-scale
            # module's state_dict keys exactly (kept as attrs, not a ModuleList,
            # so num_scales==4 reproduces the released checkpoint's keys byte-for-byte).
            setattr(self.scratch, f"refinenet{i + 1}", _make_fusion_block(features, has_residual=(i != num_scales - 1)))

        self.proj = _make_prediction_head(
            features,
            self.final_shuffle_factor**2,
        )
        self.proj_conf = _make_prediction_head(
            features,
            self.final_shuffle_factor**2,
        )
        _init_small_conf_prediction_head(self.proj_conf)

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_chunk_size: int | None = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if patch_token_start is None:
            raise ValueError("patch_token_start is required for DenseHead")

        _, num_frames, _, _, _ = images.shape

        if frames_chunk_size is None or frames_chunk_size >= num_frames:
            return self._forward_impl(aggregated_tokens_list, images, patch_token_start)

        assert frames_chunk_size > 0

        depth_chunks = []
        depth_conf_chunks = []
        for frames_start_idx in range(0, num_frames, frames_chunk_size):
            frames_end_idx = min(frames_start_idx + frames_chunk_size, num_frames)
            depth_chunk, depth_conf_chunk = self._forward_impl(
                aggregated_tokens_list,
                images,
                patch_token_start,
                frames_start_idx,
                frames_end_idx,
            )
            depth_chunks.append(depth_chunk)
            depth_conf_chunks.append(depth_conf_chunk)

        return torch.cat(depth_chunks, dim=1), torch.cat(depth_conf_chunks, dim=1)

    def _forward_impl(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_start_idx: int | None = None,
        frames_end_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        batch_size, num_frames, _, height, width = images.shape
        patch_h, patch_w = height // self.patch_size, width // self.patch_size

        multi_scale_features = []
        for feature_idx, layer_idx in enumerate(self.intermediate_layer_idx):
            x = aggregated_tokens_list[layer_idx]
            if x is None:
                raise ValueError(f"Aggregator did not cache layer {layer_idx}, which DenseHead needs.")
            x = x[:, :, patch_token_start:]
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]
            if x.dtype != torch.float32:
                x = x.float()

            x = x.reshape(batch_size * num_frames, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projects[feature_idx](x)
            x = self._apply_pos_embed(x, width, height)
            x = self.resize_layers[feature_idx](x)
            multi_scale_features.append(x)

        fused = self.scratch_forward(multi_scale_features)
        fused = self._apply_pos_embed(fused, width, height)

        depth_logits = self.proj(fused)
        depth_logits = F.pixel_shuffle(depth_logits, self.final_shuffle_factor)
        depth_logits = depth_logits.permute(0, 2, 3, 1)

        confidence_logits = self.proj_conf(fused)
        confidence_logits = F.pixel_shuffle(confidence_logits, self.final_shuffle_factor)
        confidence_logits = confidence_logits.permute(0, 2, 3, 1).squeeze(-1)

        depth = torch.exp(depth_logits)
        depth_conf = 1.0 + torch.exp(confidence_logits)

        depth = depth.view(batch_size, num_frames, *depth.shape[1:])
        depth_conf = depth_conf.view(batch_size, num_frames, *depth_conf.shape[1:])

        if depth.dtype != torch.float32 or depth_conf.dtype != torch.float32:
            raise TypeError(f"DenseHead outputs must be fp32, got depth={depth.dtype}, conf={depth_conf.dtype}")

        return depth, depth_conf

    def _apply_pos_embed(self, x: torch.Tensor, width: int, height: int, ratio: float = 0.1) -> torch.Tensor:
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=width / height, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def scratch_forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        num_scales = len(features)
        layer_rn = [getattr(self.scratch, f"layer{i + 1}_rn")(features[i]) for i in range(num_scales)]

        # Coarsest scale has no residual input; fuse fine-to-coarse the same way
        # the original 4-scale implementation does (refinenet4 -> refinenet1).
        coarsest = num_scales - 1
        out = getattr(self.scratch, f"refinenet{coarsest + 1}")(
            layer_rn[coarsest], size=layer_rn[max(coarsest - 1, 0)].shape[2:]
        )
        for i in range(coarsest - 1, -1, -1):
            next_size = layer_rn[max(i - 1, 0)].shape[2:]
            out = getattr(self.scratch, f"refinenet{i + 1}")(out, layer_rn[i], size=next_size)
        return out


def _make_dense_resize_layer(channels: int, resize_scale: float) -> nn.Module:
    if resize_scale == 1.0:
        return nn.Identity()

    if resize_scale > 1.0:
        upsample_scale = int(round(resize_scale))
        if upsample_scale != resize_scale:
            raise ValueError(f"Upsampling resize_scale must be an integer, got {resize_scale}.")
        return nn.ConvTranspose2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=upsample_scale,
            stride=upsample_scale,
            padding=0,
        )

    # Downsampling: resize_scale in (0, 1), must be a power of two (0.5, 0.25, ...).
    num_halvings = round(math.log2(1.0 / resize_scale))
    if not math.isclose(resize_scale, 0.5**num_halvings, rel_tol=1e-6):
        raise ValueError(f"Downsampling resize_scale must be a power of two (0.5, 0.25, ...), got {resize_scale}.")
    if num_halvings == 1:
        return nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, stride=2, padding=1)
    return nn.Sequential(
        *[
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, stride=2, padding=1)
            for _ in range(num_halvings)
        ]
    )


def _make_prediction_head(in_channels: int, out_channels: int) -> nn.Module:
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)


def _init_small_conf_prediction_head(proj: nn.Module) -> None:
    if not isinstance(proj, nn.Conv2d):
        raise TypeError(f"Unsupported confidence projection layer: {type(proj)}")

    nn.init.zeros_(proj.weight)
    if proj.bias is None:
        raise ValueError("Small confidence init requires a bias term for proj_conf")

    # With expp1 confidence activation this starts from conf ~= 1.05.
    nn.init.constant_(proj.bias, math.log(1.05 - 1.0))


def _make_fusion_block(features: int, has_residual: bool = True) -> nn.Module:
    return FeatureFusionBlock(
        features,
        nn.ReLU(inplace=False),
        has_residual=has_residual,
    )


def _make_scratch(in_shape: list[int], out_shape: int) -> nn.Module:
    scratch = nn.Module()
    for i, ic in enumerate(in_shape):
        # Named layer{i+1}_rn to match the original 4-scale module's state_dict
        # keys exactly (kept as attrs, not a ModuleList).
        setattr(scratch, f"layer{i + 1}_rn", nn.Conv2d(ic, out_shape, kernel_size=3, stride=1, padding=1, bias=False))
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, activation: nn.Module, has_residual: bool = True) -> None:
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, activation)
        self.resConfUnit2 = ResidualConvUnit(features, activation)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, size: Tuple[int, int] | None = None) -> torch.Tensor:
        output = x
        if self.has_residual:
            if residual is None:
                raise ValueError("FeatureFusionBlock requires a residual tensor when has_residual=True")
            output = output + self.resConfUnit1(residual)

        output = self.resConfUnit2(output)
        output = custom_interpolate(output, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(output)


def custom_interpolate(
    x: torch.Tensor,
    size: Tuple[int, int] | None = None,
    scale_factor: float | None = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    if size is None:
        if scale_factor is None:
            raise ValueError("custom_interpolate requires either size or scale_factor")
        size = (
            int(x.shape[-2] * scale_factor),
            int(x.shape[-1] * scale_factor),
        )

    if tuple(x.shape[-2:]) == tuple(size):
        return x

    int_max = 1610612736
    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]
    if input_elements <= int_max:
        return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)

    chunks = torch.chunk(x, chunks=(input_elements // int_max) + 1, dim=0)
    interpolated_chunks = [
        F.interpolate(
            chunk,
            size=size,
            mode=mode,
            align_corners=align_corners,
        )
        for chunk in chunks
    ]
    return torch.cat(interpolated_chunks, dim=0).contiguous()
