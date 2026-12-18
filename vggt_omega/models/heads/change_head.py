# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""ChangeHead: DPT decoder that outputs per-pixel change logits."""

import math

import torch
import torch.nn.functional as F

from .dense_head import DenseHead, _init_small_conf_prediction_head


class ChangeHead(DenseHead):
    """Per-pixel change head; same architecture as :class:`DenseHead`, so it can warm-start from it.

    Returns raw ``change_logits`` (no activation) and ``change_conf = 1 + exp(.)``, both (B, N, H, W).
    """

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 16,
        features: int = 256,
        out_channels: list[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: list[int] = [4, 11, 17, 23],
        resize_scales: list[float] | None = None,
    ) -> None:
        super().__init__(
            dim_in=dim_in,
            patch_size=patch_size,
            features=features,
            out_channels=out_channels,
            intermediate_layer_idx=intermediate_layer_idx,
            resize_scales=resize_scales,
        )
        # Re-init the output convs so warm-start does not carry over depth-specific bias.
        self._reinit_output_layers()

    def _reinit_output_layers(self) -> None:
        """Reset proj and proj_conf to neutral initialization."""
        # proj: standard Kaiming / default Conv2d init, no special bias.
        torch.nn.init.kaiming_uniform_(self.proj.weight, a=math.sqrt(5))
        if self.proj.bias is not None:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.proj.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.proj.bias, -bound, bound)

        # proj_conf: same small init as DenseHead (starts near conf ~1.05).
        _init_small_conf_prediction_head(self.proj_conf)

    # Only _forward_impl is overridden; forward() and chunking come from DenseHead.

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
                raise ValueError(f"Aggregator did not cache layer {layer_idx}, which ChangeHead needs.")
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

        # Raw change logits — no exp/sigmoid here.
        change_logits = self.proj(fused)
        change_logits = F.pixel_shuffle(change_logits, self.final_shuffle_factor)
        change_logits = change_logits.permute(0, 2, 3, 1).squeeze(-1)  # (B*N, H, W)

        # Confidence uses the same expp1 formulation as the depth head.
        confidence_logits = self.proj_conf(fused)
        confidence_logits = F.pixel_shuffle(confidence_logits, self.final_shuffle_factor)
        confidence_logits = confidence_logits.permute(0, 2, 3, 1).squeeze(-1)  # (B*N, H, W)
        change_conf = 1.0 + torch.exp(confidence_logits)

        change_logits = change_logits.view(batch_size, num_frames, *change_logits.shape[1:])
        change_conf = change_conf.view(batch_size, num_frames, *change_conf.shape[1:])

        if change_logits.dtype != torch.float32 or change_conf.dtype != torch.float32:
            raise TypeError(
                f"ChangeHead outputs must be fp32, got logits={change_logits.dtype}, conf={change_conf.dtype}"
            )

        return change_logits, change_conf
