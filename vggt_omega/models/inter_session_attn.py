"""InterSessionCrossAttention: directional cross-attention between the two sessions."""

import warnings

import torch
import torch.nn as nn

from vggt_omega.models.layers import CrossAttentionBlock


class InterSessionCrossAttention(nn.Module):
    """Cross-attention between session A and session B tokens before the change head.

    One block per CD-input layer, shared by both directions (A->B and B->A), since change
    detection is symmetric. Output shapes match the input.

    Args:
        block_type: ``"full"`` (norm + attention + MLP) or ``"bare"`` (attention + residual).
    """

    def __init__(
        self,
        dim: int = 2048,
        num_heads: int = 16,
        cd_intermediate_layer_idx: list[int] = [4, 11, 17, 23],
        block_type: str = "full",
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        if block_type not in ("full", "bare"):
            raise ValueError(f"block_type must be 'full' or 'bare', got {block_type!r}")

        self.layer_indices = list(cd_intermediate_layer_idx)
        self.block_type = block_type
        self.blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim=dim,
                    num_heads=num_heads,
                    use_ffn=(block_type == "full"),
                    use_qk_norm=use_qk_norm,
                )
                for _ in self.layer_indices
            ]
        )

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        num_session_a: int,
    ) -> list[torch.Tensor | None]:
        """Return a copy of the token list with session-mixed tokens at the CD layers."""
        out = list(aggregated_tokens_list)

        for block, layer_idx in zip(self.blocks, self.layer_indices):
            x = aggregated_tokens_list[layer_idx]
            if x is None:
                raise ValueError(f"Aggregator did not cache layer {layer_idx}, which InterSessionCrossAttention needs.")

            batch_size, num_frames, num_tokens, channels = x.shape
            m = num_session_a

            if m <= 0 or m >= num_frames:
                warnings.warn(
                    f"InterSessionCrossAttention got num_session_a={m} with num_frames={num_frames}; "
                    "one session would be empty, skipping cross-attention for this layer "
                    "(tokens passed through unchanged).",
                    stacklevel=2,
                )
                continue

            session_a = x[:, :m].reshape(batch_size, m * num_tokens, channels)
            session_b = x[:, m:].reshape(batch_size, (num_frames - m) * num_tokens, channels)

            session_a_out = block(session_a, session_b).reshape(batch_size, m, num_tokens, channels)
            session_b_out = block(session_b, session_a).reshape(batch_size, num_frames - m, num_tokens, channels)

            out[layer_idx] = torch.cat([session_a_out, session_b_out], dim=1)

        return out
