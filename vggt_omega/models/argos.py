"""Argos: VGGT-Omega with a change-detection head (plus optional CameraReader and
inter-session cross-attention)."""

import warnings

import torch
import torch.nn as nn

from vggt_omega.models.aggregator import Aggregator
from vggt_omega.models.camera_reader import CameraReader
from vggt_omega.models.inter_session_attn import InterSessionCrossAttention
from vggt_omega.models.heads import CameraHead, ChangeHead, DenseHead, TextAlignmentHead


class Argos(nn.Module):
    """VGGT-Omega with a per-pixel change head; the base heads are kept for inference.

    Optional modules run on the CD path only: ``camera_reader`` fuses CameraHead's camera
    token into patch tokens, then ``inter_session_attn`` cross-attends the two sessions.

    Args:
        cd_intermediate_layer_idx: Aggregator layers read by the change head.
        cd_out_channels: Per-layer decoder widths (same length as above).
        cd_resize_scales: DPT pyramid scales; ``None`` gives the power-of-two default.
        camera_reader_type: ``"mlp"``, ``"film"`` or ``None``; requires ``enable_camera``.

    Returns (forward): ``change_logits`` and ``change_conf`` (B, N, H, W), ``change_prob``
    in eval mode, plus the base model's outputs.
    """

    PRETRAINED_MODULES = ("aggregator", "camera_head", "dense_head", "text_alignment_head")

    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        enable_camera: bool = True,
        enable_depth: bool = True,
        enable_alignment: bool = False,
        enable_change: bool = True,
        cd_intermediate_layer_idx: list[int] = [4, 11, 17, 23],
        cd_out_channels: list[int] = [256, 512, 1024, 1024],
        cd_resize_scales: list[float] | None = None,
        enable_inter_session_attn: bool = False,
        inter_session_attn_block_type: str = "full",
        inter_session_attn_num_heads: int = 16,
        camera_reader_type: str | None = None,
        camera_reader_hidden_ratio: float = 0.5,
        camera_reader_use_residual: bool = True,
    ) -> None:
        super().__init__()

        if camera_reader_type is not None and not enable_camera:
            raise ValueError(
                "camera_reader_type requires enable_camera=True (CameraReader needs "
                "CameraHead's camera token)."
            )

        # Depth/camera heads read layers {4, 11, 17, 23}; cache their union with the CD
        # layers so a different cd_intermediate_layer_idx does not break them.
        default_cached = (4, 11, 17, 23)
        cached_layer_indices = tuple(sorted(set(default_cached) | set(cd_intermediate_layer_idx)))

        self.aggregator = Aggregator(
            patch_size=patch_size, embed_dim=embed_dim, cached_layer_indices=cached_layer_indices
        )
        _warn_if_rope_not_max(self.aggregator)
        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        self.dense_head = DenseHead(dim_in=2 * embed_dim, patch_size=patch_size) if enable_depth else None
        self.text_alignment_head = TextAlignmentHead(dim_in=2 * embed_dim) if enable_alignment else None
        self.change_head = (
            ChangeHead(
                dim_in=2 * embed_dim,
                patch_size=patch_size,
                out_channels=cd_out_channels,
                intermediate_layer_idx=cd_intermediate_layer_idx,
                resize_scales=cd_resize_scales,
            )
            if enable_change
            else None
        )
        # Cross-session attention before the change head only; other heads read raw tokens.
        self.inter_session_attn = (
            InterSessionCrossAttention(
                dim=2 * embed_dim,
                num_heads=inter_session_attn_num_heads,
                cd_intermediate_layer_idx=cd_intermediate_layer_idx,
                block_type=inter_session_attn_block_type,
            )
            if (enable_change and enable_inter_session_attn)
            else None
        )
        # Fuses CameraHead's camera token into the CD-input patch tokens.
        self.camera_reader = (
            CameraReader(
                dim=2 * embed_dim,
                reader_type=camera_reader_type,
                cd_intermediate_layer_idx=cd_intermediate_layer_idx,
                hidden_ratio=camera_reader_hidden_ratio,
                use_residual=camera_reader_use_residual,
            )
            if (enable_change and camera_reader_type)
            else None
        )

    def forward(self, images: torch.Tensor, num_session_a: int | None = None) -> dict[str, torch.Tensor]:
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            aggregated_tokens_list, patch_token_start = self.aggregator(images)

        final_tokens = aggregated_tokens_list[-1]  # (B, N, 1 + registers + patches, 2*embed_dim)
        if final_tokens is None:
            raise ValueError("Aggregator did not cache the final layer, which Argos needs.")

        predictions = {
            "camera_and_register_tokens": final_tokens[:, :, :patch_token_start].contiguous(),
        }
        camera_tokens = None
        with torch.autocast(device_type="cuda", enabled=False):
            if self.camera_head is not None:
                if self.camera_reader is not None:
                    pose_enc, camera_tokens = self.camera_head(
                        aggregated_tokens_list,
                        patch_token_start=patch_token_start,
                        return_camera_tokens=True,
                    )
                    predictions["pose_enc"] = pose_enc
                else:
                    predictions["pose_enc"] = self.camera_head(
                        aggregated_tokens_list,
                        patch_token_start=patch_token_start,
                    )

            if self.dense_head is not None:
                depth, depth_conf = self.dense_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_token_start=patch_token_start,
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.text_alignment_head is not None:
                predictions.update(
                    self.text_alignment_head(
                        aggregated_tokens_list,
                        patch_token_start=patch_token_start,
                    )
                )

            if self.change_head is not None:
                cd_tokens_list = aggregated_tokens_list
                if self.camera_reader is not None:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        cd_tokens_list = self.camera_reader(
                            cd_tokens_list, camera_tokens, patch_token_start
                        )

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
                predictions["change_logits"] = change_logits
                predictions["change_conf"] = change_conf
                if not self.training:
                    predictions["change_prob"] = torch.sigmoid(change_logits)

        if not self.training:
            predictions["images"] = images
        return predictions

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------

    def warm_start_change_head_from_depth(self) -> None:
        """Copy depth-head weights into the CD head and re-init its output layers.

        Only tensors whose name and shape match are copied, so non-default layer configs
        load partially. ``camera_reader`` and ``inter_session_attn`` stay randomly initialized.
        """
        if self.dense_head is None:
            raise RuntimeError("warm_start_change_head_from_depth requires enable_depth=True")
        if self.change_head is None:
            raise RuntimeError("warm_start_change_head_from_depth requires enable_change=True")

        depth_sd = self.dense_head.state_dict()
        cd_sd = self.change_head.state_dict()

        compatible = {k: v for k, v in depth_sd.items() if k in cd_sd and cd_sd[k].shape == v.shape}
        skipped_shape_mismatch = [k for k in depth_sd if k in cd_sd and k not in compatible]
        not_in_cd_head = [k for k in depth_sd if k not in cd_sd]

        missing, unexpected = self.change_head.load_state_dict(compatible, strict=False)
        print(
            f"[warm_start] loaded {len(compatible)}/{len(cd_sd)} CD head tensors from depth head "
            f"({len(skipped_shape_mismatch)} skipped due to shape mismatch, "
            f"{len(not_in_cd_head)} depth-only keys not present in CD head)."
        )
        if skipped_shape_mismatch:
            print(f"[warm_start] shape-mismatched keys skipped: {skipped_shape_mismatch}")
        if unexpected:
            print(f"[warm_start] unexpected keys in CD head: {unexpected}")

        # Re-init only the final output layers so depth-specific weights
        # don't bias the change-detection output.
        self.change_head._reinit_output_layers()
        print("[warm_start] CD head decoder loaded from depth head; output layers re-initialized.")

    def freeze_for_cd_training(self) -> None:
        """Freeze the backbone and base heads (eval mode); keep the CD modules trainable."""
        modules_to_freeze = [
            ("aggregator", self.aggregator),
            ("camera_head", self.camera_head),
            ("dense_head", self.dense_head),
            ("text_alignment_head", self.text_alignment_head),
        ]
        for name, module in modules_to_freeze:
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = False
            module.eval()
            print(f"[freeze] {name} frozen and set to eval mode.")

        if self.change_head is not None:
            for param in self.change_head.parameters():
                param.requires_grad = True
            n_trainable = sum(p.numel() for p in self.change_head.parameters())
            print(f"[freeze] change_head is trainable ({n_trainable:,} parameters).")

        if self.inter_session_attn is not None:
            for param in self.inter_session_attn.parameters():
                param.requires_grad = True
            n_trainable = sum(p.numel() for p in self.inter_session_attn.parameters())
            print(f"[freeze] inter_session_attn is trainable ({n_trainable:,} parameters).")

        if self.camera_reader is not None:
            for param in self.camera_reader.parameters():
                param.requires_grad = True
            n_trainable = sum(p.numel() for p in self.camera_reader.parameters())
            print(f"[freeze] camera_reader is trainable ({n_trainable:,} parameters).")


def _warn_if_rope_not_max(aggregator: nn.Module) -> None:
    for name, module in (("aggregator.patch_embed", aggregator.patch_embed), ("aggregator", aggregator)):
        rope_embed = getattr(module, "rope_embed", None)
        normalize_coords = getattr(rope_embed, "normalize_coords", None)
        if normalize_coords != "max":
            warnings.warn(
                f"{name} RoPE normalize_coords is {normalize_coords!r}; "
                "the released VGGT-Omega checkpoint was trained with 'max'.",
                stacklevel=2,
            )
