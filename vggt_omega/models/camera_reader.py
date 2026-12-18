"""CameraReader: fuses the pose-supervised camera token into the CD-input patch tokens."""

import torch
import torch.nn as nn

from vggt_omega.models.layers import Mlp


class CameraReader(nn.Module):
    """Fuses each frame's pose-supervised camera token into its patch tokens.

    The change head never sees camera tokens, so this injects pose information at the patch
    level. One block per CD-input layer; camera/register slots are left unchanged.

    Args:
        reader_type: ``"mlp"`` (concat camera and patch, MLP) or ``"film"`` (camera -> gamma, beta).
        hidden_ratio: MLP hidden width as a fraction of ``dim``.
        use_residual: Add the fused update to the patch tokens instead of replacing them.
    """

    def __init__(
        self,
        dim: int = 2048,
        reader_type: str = "mlp",
        cd_intermediate_layer_idx: list[int] = [4, 11, 17, 23],
        hidden_ratio: float = 0.5,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        if reader_type not in ("mlp", "film"):
            raise ValueError(f"reader_type must be 'mlp' or 'film', got {reader_type!r}")

        self.dim = dim
        self.reader_type = reader_type
        self.use_residual = use_residual
        self.layer_indices = list(cd_intermediate_layer_idx)
        hidden_dim = max(1, int(dim * hidden_ratio))

        if reader_type == "mlp":
            # Input: concat(camera_token, patch_token) -> dim, output: dim.
            self.blocks = nn.ModuleList(
                [
                    Mlp(in_features=2 * dim, hidden_features=hidden_dim, out_features=dim)
                    for _ in self.layer_indices
                ]
            )
        else:  # film
            # Input: camera_token -> (gamma, beta), each dim.
            self.blocks = nn.ModuleList(
                [_FiLMGenerator(dim=dim, hidden_dim=hidden_dim) for _ in self.layer_indices]
            )

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        camera_tokens: torch.Tensor,
        patch_token_start: int,
    ) -> list[torch.Tensor | None]:
        """Return a copy of the token list with camera-fused patch tokens at the CD layers.

        Args:
            camera_tokens: (B, N, dim), one camera token per frame.
        """
        out = list(aggregated_tokens_list)

        for block, layer_idx in zip(self.blocks, self.layer_indices):
            x = aggregated_tokens_list[layer_idx]
            if x is None:
                raise ValueError(f"Aggregator did not cache layer {layer_idx}, which CameraReader needs.")

            cam_reg = x[:, :, :patch_token_start]
            patch = x[:, :, patch_token_start:]

            camera = camera_tokens
            if camera.dtype != patch.dtype:
                camera = camera.to(patch.dtype)
            camera_broadcast = camera.unsqueeze(2).expand(-1, -1, patch.shape[2], -1)

            if self.reader_type == "mlp":
                fused = block(torch.cat([camera_broadcast, patch], dim=-1))
                patch_new = patch + fused if self.use_residual else fused
            else:  # film
                gamma, beta = block(camera_broadcast)
                if self.use_residual:
                    patch_new = patch * (1.0 + gamma) + beta
                else:
                    patch_new = patch * gamma + beta

            out[layer_idx] = torch.cat([cam_reg, patch_new], dim=2)

        return out


class _FiLMGenerator(nn.Module):
    """Maps a camera token to per-channel (gamma, beta).

    Zero-initialized, so with ``use_residual=True`` the reader starts as the identity.
    """

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = Mlp(in_features=dim, hidden_features=hidden_dim, out_features=2 * dim)
        # Zero-init the final layer so gamma, beta both start at 0.
        nn.init.zeros_(self.net.fc2.weight)
        nn.init.zeros_(self.net.fc2.bias)

    def forward(self, camera_broadcast: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.net(camera_broadcast)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return gamma, beta
