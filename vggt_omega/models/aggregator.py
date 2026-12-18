# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Aggregator: the VGGT-Omega backbone (frame and inter-frame attention), plus an optional attention viewer."""

import torch
import torch.nn as nn
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from vggt_omega.models.layers import Mlp, RopePositionEmbedding, SelfAttentionBlock
from vggt_omega.models.layers.vision_transformer import DinoVisionTransformer


_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]

# Set to True to show the interactive attention visualizer GUI after each forward pass.
viz_attention = False
# Set to True to also show the original RGB image below each attention heatmap.
show_rgb = True
# Set to True to alpha-blend the heatmap over the RGB frame instead of a plain background.
score_overlay = True
# Number of heatmap rows to display per page (up/down arrow to flip pages).
num_row_per_page = 2
# True = cosine similarity for q/k gram modes; False = raw dot product (true Gram matrix).
normalize_gram = True


MODES = ["cosine", "attention", "q_gram", "k_gram", "norm"]


class CosineAttentionVisualizer:
    """Interactive per-layer attention heatmap viewer for the aggregator (debugging aid).

    Click a token to set the reference; left/right switch layers, up/down switch pages,
    ``m`` cycles modes (cosine, attention, q_gram, k_gram, norm).
    """

    def __init__(self):
        self.image_height = 1           # set by Aggregator.forward from patch_grid_size
        self.image_width = 1
        self.token_offset = 17          # default; updated to patch_token_start at runtime
        self.layers = []
        self.current_layer = 0
        self.current_page = 0
        self.num_row_per_page = 2
        self.mode = "cosine"            # see MODES list above
        self.normalize_gram = True      # cosine (True) vs raw dot product (False) for q/k gram
        self.last_clicked = None        # (global_frame_idx, row, col, token_idx)
        self.fig = None
        self.axes = []                  # heatmap slot axes  (len = frames_per_page)
        self.img_axes = []              # RGB slot axes      (len = frames_per_page or 0)
        self.strip_axes = []            # camera/register strip axes (len = frames_per_page)
        self.ims = []                   # heatmap artists    (len = frames_per_page)
        self.rgb_ims = []               # RGB artists        (len = frames_per_page or 0)
        self.overlay_ims = []           # background RGB artists for score_overlay (len = frames_per_page or 0)
        self.strip_ims = []             # camera/register strip artists (len = frames_per_page)
        self.colorbar = None
        self.images = None              # (S, H, W, 3) numpy float32 in [0, 1]
        self.show_rgb = False
        self.score_overlay = False
        self.normalize_gram = True
        # computed by _init_figure:
        self.ncols = 5
        self.frames_per_page = 10
        self.num_pages = 1

    def reset(self):
        self.layers = []
        self.current_layer = 0
        self.current_page = 0
        self.last_clicked = None
        self.fig = None
        self.axes = []
        self.img_axes = []
        self.strip_axes = []
        self.ims = []
        self.rgb_ims = []
        self.overlay_ims = []
        self.strip_ims = []
        self.colorbar = None
        self.images = None
        self.show_rgb = False
        self.score_overlay = False

    def add_layer(self, name, x, k, q):
        """Record one layer's tokens and q/k tensors.

        Args:
            name: Display label (e.g. "Layer 5").
            x:    (S, N, C) per-frame token embeddings (torch.Tensor).
            k:    (1, H, S*N, head_dim) global key vectors.
            q:    (1, H, S*N, head_dim) global scaled query vectors.
        """
        eps = 1e-8
        x_norm = x / (x.norm(dim=-1, keepdim=True) + eps)
        self.layers.append({"name": name, "x_norm": x_norm, "x": x, "k": k, "q": q})

    def show(self):
        if not self.layers:
            print("No layers added.")
            return

        if self.last_clicked is None:
            r = self.image_height // 2
            c = self.image_width // 2
            token_idx = self.token_offset + r * self.image_width + c
            self.last_clicked = (0, r, c, token_idx)

        self._init_figure()
        self._redraw()
        plt.show()

    def _init_figure(self):
        B = self.layers[self.current_layer]["x_norm"].shape[0]  # total frames
        H = self.image_height
        W = self.image_width

        frames_per_row = 5
        self.ncols = min(B, frames_per_row)
        self.frames_per_page = self.num_row_per_page * self.ncols
        self.num_pages = max(1, int(np.ceil(B / self.frames_per_page)))

        use_rgb = self.show_rgb and self.images is not None
        # each frame-row group = heatmap row + camera/register strip row (+ optional RGB row)
        groups_per_row = 2 + (1 if use_rgb else 0)
        grid_rows = self.num_row_per_page * groups_per_row
        height_ratios = ([6, 0.6] + ([6] if use_rgb else [])) * self.num_row_per_page

        self.fig, all_axes = plt.subplots(
            nrows=grid_rows, ncols=self.ncols,
            figsize=(4.5 * self.ncols, (4.5 + 0.5 + (4.5 if use_rgb else 0)) * self.num_row_per_page),
            gridspec_kw={"height_ratios": height_ratios},
        )

        # Normalise all_axes to a 2-D list regardless of shape
        if grid_rows == 1 and self.ncols == 1:
            all_axes = [[all_axes]]
        elif grid_rows == 1:
            all_axes = [list(all_axes)]
        elif self.ncols == 1:
            all_axes = [[ax] for ax in all_axes]
        else:
            all_axes = [list(row) for row in all_axes]

        # Build per-slot axis lists.  Slot j = position in current page.
        self.axes = []
        self.img_axes = []
        self.strip_axes = []
        for j in range(self.frames_per_page):
            fr = j // self.ncols   # which frame-row group within the page
            fc = j % self.ncols
            base = fr * groups_per_row
            self.axes.append(all_axes[base][fc])
            self.strip_axes.append(all_axes[base + 1][fc])
            if use_rgb:
                self.img_axes.append(all_axes[base + 2][fc])

        # Turn off excess subplot slots (only matters if ncols doesn't divide evenly)
        all_ax_flat = [all_axes[r][c] for r in range(grid_rows) for c in range(self.ncols)]
        used_axes = self.axes + self.strip_axes + self.img_axes
        for ax in all_ax_flat:
            if ax not in used_axes:
                ax.axis("off")

        # Create persistent artists once using placeholder data so set_data works later.
        blank_heat = np.zeros((H, W))
        blank_rgb = np.zeros((H, W, 3))
        blank_strip = np.zeros((1, self.token_offset))
        use_overlay = self.score_overlay and self.images is not None
        overlay_extent = (-0.5, W - 0.5, H - 0.5, -0.5)
        self.ims = []
        self.rgb_ims = []
        self.overlay_ims = []
        self.strip_ims = []
        for j in range(self.frames_per_page):
            if use_overlay:
                bim = self.axes[j].imshow(blank_rgb, extent=overlay_extent, aspect="auto")
                self.overlay_ims.append(bim)
                im = self.axes[j].imshow(
                    blank_heat, cmap="viridis", vmin=0, vmax=1, alpha=0.7,
                    extent=overlay_extent, aspect="auto",
                )
            else:
                im = self.axes[j].imshow(blank_heat, cmap="viridis", vmin=0, vmax=1)
            self.axes[j].axis("off")
            self.ims.append(im)
            if use_rgb:
                rim = self.img_axes[j].imshow(blank_rgb)
                self.img_axes[j].axis("off")
                self.rgb_ims.append(rim)

            sim = self.strip_axes[j].imshow(blank_strip, cmap="viridis", vmin=0, vmax=1, aspect="auto")
            self.strip_axes[j].axis("off")
            self.strip_axes[j].add_patch(
                Rectangle((-0.5, -0.5), 1, 1, fill=False, edgecolor="red", linewidth=1.5)
            )
            self.strip_ims.append(sim)

        cbar_axes = self.axes + self.strip_axes + self.img_axes if self.img_axes else self.axes + self.strip_axes
        self.colorbar = self.fig.colorbar(
            self.ims[0], ax=cbar_axes, orientation="horizontal", fraction=0.03, pad=0.08
        )

        keybinds = (
            "Keys:  ←/→ or p/n = prev/next layer   ↑/↓ = prev/next page   "
            "c = cosine   a = attention   g = q_gram   k = k_gram   N = norm   m = cycle modes   "
            "(red-bordered strip cell = camera token; others = register tokens)"
        )
        self.fig.text(0.5, 0.01, keybinds, ha="center", va="bottom",
                      fontsize=8, color="dimgray",
                      bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="lightgray", alpha=0.8))

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _compute_maps(self):
        """Return (patch_maps: B×(H*W), special_maps: B×token_offset, vmin, vmax)
        for the current mode and reference token. ``special_maps`` covers the
        leading camera+register tokens; ``patch_maps`` covers the image patches.
        """
        layer = self.layers[self.current_layer]
        x_norm = layer["x_norm"]
        k = layer["k"]
        q = layer["q"]

        B, N, C = x_norm.shape
        frame_idx, row, col, token_idx = self.last_clicked

        tokens_per_img = self.token_offset + self.image_height * self.image_width
        ref_global = token_idx + frame_idx * tokens_per_img

        if token_idx < 0 or token_idx >= N:
            raise ValueError("Clicked token index out of range.")

        if self.mode == "cosine":
            ref_vec = x_norm[frame_idx, token_idx, :]           # (C,)
            maps_full = torch.einsum("c,bnc->bn", ref_vec, x_norm)
            patch = maps_full[:, self.token_offset:tokens_per_img]
            special = maps_full[:, 0:self.token_offset]
            return patch, special, 0.0, 1.0

        elif self.mode == "attention":
            k_selected = k[:, :, ref_global:ref_global + 1, :]
            attn = q @ k_selected.transpose(-2, -1)
            attn = attn.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn_mean = attn.mean(dim=1)
            attn_mean = attn_mean.view(B, N)
            patch = attn_mean[:, self.token_offset:tokens_per_img]
            special = attn_mean[:, 0:self.token_offset]
            vmin = float(attn_mean.min().detach().cpu())
            vmax = float(attn_mean.max().detach().cpu())
            if vmin == vmax:
                vmax = vmin + 1e-8
            return patch, special, vmin, vmax

        elif self.mode in ("q_gram", "k_gram"):
            # vecs: (1, num_heads, S*N, head_dim) → average over heads
            vecs = q if self.mode == "q_gram" else k
            vecs = vecs.mean(dim=1).squeeze(0)   # (S*N, head_dim)
            ref_vec = vecs[ref_global]            # (head_dim,)
            if self.normalize_gram:
                eps = 1e-8
                vecs = vecs / (vecs.norm(dim=-1, keepdim=True) + eps)
                ref_vec = ref_vec / (ref_vec.norm() + eps)
            sim = vecs @ ref_vec                  # (S*N,)
            sim = sim.view(B, N)
            patch = sim[:, self.token_offset:tokens_per_img]
            special = sim[:, 0:self.token_offset]
            if self.normalize_gram:
                return patch, special, 0.0, 1.0
            vmin = float(sim.min().detach().cpu())
            vmax = float(sim.max().detach().cpu())
            if vmin == vmax:
                vmax = vmin + 1e-8
            return patch, special, vmin, vmax

        else:  # norm
            x = layer["x"]                        # (S, N, C)
            norms = x.norm(dim=-1)                 # (S, N)
            patch = norms[:, self.token_offset:tokens_per_img]
            special = norms[:, 0:self.token_offset]
            vmin = float(norms.min().detach().cpu())
            vmax = float(norms.max().detach().cpu())
            if vmin == vmax:
                vmax = vmin + 1e-8
            return patch, special, vmin, vmax

    def _redraw(self):
        maps, special_maps, vmin, vmax = self._compute_maps()
        B = maps.shape[0]
        H = self.image_height
        W = self.image_width

        ref_gf = self.last_clicked[0]   # global frame of clicked reference
        ref_token_idx = self.last_clicked[3]
        ref_is_special = ref_token_idx < self.token_offset

        for j in range(self.frames_per_page):
            gf = self.current_page * self.frames_per_page + j  # global frame index
            ax = self.axes[j]
            strip_ax = self.strip_axes[j]

            # Clear old click markers
            for ln in list(ax.lines):
                ln.remove()
            for ln in list(strip_ax.lines):
                ln.remove()

            if gf < B:
                frame = maps[gf].float().detach().cpu().reshape(H, W).numpy()
                self.ims[j].set_data(frame)
                self.ims[j].set_clim(vmin, vmax)
                self.ims[j].set_visible(True)
                ax.set_title(f"Frame {gf}")
                ax.set_visible(True)
                ax.axis("off")

                strip_frame = special_maps[gf].float().detach().cpu().reshape(1, -1).numpy()
                self.strip_ims[j].set_data(strip_frame)
                self.strip_ims[j].set_clim(vmin, vmax)
                self.strip_ims[j].set_visible(True)
                strip_ax.set_visible(True)
                strip_ax.axis("off")

                if gf == ref_gf and self.mode != "norm":
                    if ref_is_special:
                        strip_ax.plot(ref_token_idx, 0,
                                       marker='x', markersize=8, mew=2, color='black')
                    else:
                        ax.plot(self.last_clicked[2], self.last_clicked[1],
                                marker='x', markersize=8, mew=2, color='black')
                # Overlay background RGB (static — only update when frame changes)
                if self.overlay_ims:
                    self.overlay_ims[j].set_data(self.images[gf])
                    self.overlay_ims[j].set_visible(True)
                # RGB panel (static — only update when frame changes)
                if self.rgb_ims:
                    self.rgb_ims[j].set_data(self.images[gf])
                    self.rgb_ims[j].set_visible(True)
                    self.img_axes[j].set_title(f"Frame {gf} (RGB)")
                    self.img_axes[j].set_visible(True)
                    self.img_axes[j].axis("off")
            else:
                # Empty trailing slot on the last page — hide
                self.ims[j].set_visible(False)
                ax.set_title("")
                ax.set_visible(True)
                ax.axis("off")
                self.strip_ims[j].set_visible(False)
                strip_ax.set_visible(True)
                strip_ax.axis("off")
                if self.overlay_ims:
                    self.overlay_ims[j].set_visible(False)
                if self.rgb_ims:
                    self.rgb_ims[j].set_visible(False)
                    self.img_axes[j].set_title("")

        self.colorbar.update_normal(self.ims[0])

        ref_desc = "(special token: camera/register)" if ref_is_special else (
            f"(row={self.last_clicked[1]}, col={self.last_clicked[2]})"
        )
        self.fig.suptitle(
            f"Mode: {self.mode}  •  Layer: {self.layers[self.current_layer]['name']}  •  "
            f"Page: {self.current_page + 1}/{self.num_pages}  •  "
            f"Ref: frame={self.last_clicked[0]}, token={self.last_clicked[3]} {ref_desc}",
            fontsize=11,
        )
        self.fig.canvas.draw_idle()

    def _on_click(self, event):
        if event.xdata is None or event.ydata is None:
            return
        B = self.layers[self.current_layer]["x_norm"].shape[0]

        if event.inaxes in self.axes:
            slot = self.axes.index(event.inaxes)
            gf = self.current_page * self.frames_per_page + slot
            if gf >= B:
                return  # clicked an empty trailing slot
            col = int(event.xdata)
            row = int(event.ydata)
            token_idx = self.token_offset + row * self.image_width + col
            self.last_clicked = (gf, row, col, token_idx)
            self._redraw()
        elif event.inaxes in self.strip_axes:
            slot = self.strip_axes.index(event.inaxes)
            gf = self.current_page * self.frames_per_page + slot
            if gf >= B:
                return  # clicked an empty trailing slot
            token_idx = int(round(event.xdata))
            token_idx = max(0, min(self.token_offset - 1, token_idx))
            self.last_clicked = (gf, None, None, token_idx)
            self._redraw()

    def _on_key(self, event):
        if event.key in ("right"):
            self.current_layer = (self.current_layer + 1) % len(self.layers)
        elif event.key in ("left"):
            self.current_layer = (self.current_layer - 1) % len(self.layers)
        elif event.key == "down":
            self.current_page = (self.current_page + 1) % self.num_pages
        elif event.key == "up":
            self.current_page = (self.current_page - 1) % self.num_pages
        elif event.key == "m":
            self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        elif event.key == "c":
            self.mode = "cosine"
        elif event.key == "a":
            self.mode = "attention"
        elif event.key == "g":
            self.mode = "q_gram"
        elif event.key == "k":
            self.mode = "k_gram"
        elif event.key == "n":
            self.mode = "norm"
        else:
            return
        self._redraw()


class Aggregator(nn.Module):
    """Alternating-attention encoder over video frames."""

    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
        register_attention_block_indices: list[int] = [2, 6, 9, 14, 20],
        cached_layer_indices: tuple[int, ...] = (4, 11, 17, 23),
    ) -> None:
        super().__init__()

        self.patch_embed = _build_patch_embed(patch_size=patch_size, embed_dim=embed_dim)
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=100,
            normalize_coords="max",
            dtype=torch.float32,
        )

        self.frame_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    ffn_layer=Mlp,
                    init_values=1e-5,
                    use_qk_norm=True,
                    mask_k_bias=True,
                )
                for _ in range(depth)
            ]
        )
        self.inter_frame_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    ffn_layer=Mlp,
                    init_values=1e-5,
                    use_qk_norm=True,
                    mask_k_bias=True,
                )
                for _ in range(depth)
            ]
        )

        self.depth = depth
        self.patch_size = patch_size
        self.cached_layer_indices = set(cached_layer_indices)
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.empty(1, 2, num_register_tokens, embed_dim))
        self.patch_token_start = 1 + num_register_tokens # The index of the actual image tokens

        self.viz = CosineAttentionVisualizer()

        self.inter_frame_attention_types = ["global"] * depth
        for idx in register_attention_block_indices:
            if idx < 0 or idx >= depth:
                raise ValueError(f"register_attention_block_indices contains invalid block index {idx}")
            self.inter_frame_attention_types[idx] = "register"

        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

        self.init_weights()

    def init_weights(self) -> None:
        nn.init.normal_(self.camera_token, std=1e-3)
        nn.init.normal_(self.register_token, std=1e-3)

    def forward(
        self,
        images: torch.Tensor,
    ) -> tuple[list[torch.Tensor | None], int]:
        batch_size, num_frames, num_channels, height, width = images.shape
        if num_channels != 3:
            raise ValueError(f"Expected 3 input channels, got {num_channels}")

        # Capture un-normalised RGB frames for the visualizer before normalizing.
        if viz_attention and (show_rgb or score_overlay):
            # images: (B, S, 3, H, W) in [0, 1]; take first batch item -> (S, H, W, 3)
            self._viz_images = images[0].detach().float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        else:
            self._viz_images = None

        images = (images - self._resnet_mean) / self._resnet_std
        images = images.view(batch_size * num_frames, num_channels, height, width)

        camera_token = slice_expand_and_flatten(self.camera_token, batch_size, num_frames)
        register_token = slice_expand_and_flatten(self.register_token, batch_size, num_frames)

        patch_tokens = self.patch_embed(images) # dcit of tensors
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"] # (B*N, num_patches, embed_dim)?

        # The input token to the attention blocks is the concatenation of camera, register, and patch tokens.
        # (B*N, 1 + num_register_tokens + num_patches, embed_dim)
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        _, num_tokens, embed_dim = tokens.shape

        patch_grid_size = (height // self.patch_size, width // self.patch_size)
        with torch.no_grad():
            rope_sin, rope_cos = self.rope_embed(H=patch_grid_size[0], W=patch_grid_size[1])
            frame_rope = (
                rope_sin.to(device=patch_tokens.device, dtype=torch.float32),
                rope_cos.to(device=patch_tokens.device, dtype=torch.float32),
            )

        # Configure (and reset) the visualizer for this forward pass.
        self.viz.reset()
        self.viz.token_offset = self.patch_token_start
        self.viz.image_height = patch_grid_size[0]
        self.viz.image_width = patch_grid_size[1]
        self.viz.show_rgb = show_rgb
        self.viz.score_overlay = score_overlay
        self.viz.images = self._viz_images
        self.viz.num_row_per_page = num_row_per_page
        self.viz.normalize_gram = normalize_gram

        outputs = []
        for block_idx in range(self.depth):
            tokens, frame_tokens = self._run_frame_block(
                tokens,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                frame_rope,
            )
            tokens = self._run_inter_frame_attention_block(
                tokens,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                self.inter_frame_attention_types[block_idx],
            )
            if block_idx in self.cached_layer_indices:
                outputs.append(torch.cat([frame_tokens, tokens], dim=-1))
            else:
                outputs.append(None)

        if viz_attention:
            print("Showing the attention visualizer. Use the controls described in the docstring of CosineAttentionVisualizer.")
            self.viz.show()

        return outputs, self.patch_token_start

    def _run_frame_block(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
        rope_sincos: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = tokens.view(batch_size * num_frames, num_tokens, embed_dim)
        tokens = self.frame_blocks[block_idx](tokens, rope_sincos)
        return tokens, tokens.view(batch_size, num_frames, num_tokens, embed_dim)

    def _run_inter_frame_attention_block(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
        attention_type: str,
    ) -> torch.Tensor:
        tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)

        if attention_type == "global":
            tokens = tokens.view(batch_size, num_frames * num_tokens, embed_dim)
            if viz_attention:
                tokens, k, q = self.inter_frame_blocks[block_idx](tokens, None, viz_attention=True)
                # add_layer expects per-frame tokens (axis 0 = frame count); k/q stay global.
                viz_tokens = tokens.view(batch_size * num_frames, num_tokens, embed_dim)
                self.viz.add_layer(f"Layer {block_idx}", viz_tokens, k, q)
            else:
                tokens = self.inter_frame_blocks[block_idx](tokens, None)
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)

        # Note: "register" inter-frame blocks operate only on camera/register tokens
        # (not the full patch grid) and are not captured for visualization.

        if attention_type != "register":
            raise ValueError(f"Unknown inter-frame attention type: {attention_type}")

        patch_token_start = self.patch_token_start
        camera_and_register_tokens = tokens[:, :, :patch_token_start].reshape(
            batch_size,
            num_frames * patch_token_start,
            embed_dim,
        )
        patch_tokens = tokens[:, :, patch_token_start:].reshape(
            batch_size,
            num_frames * (num_tokens - patch_token_start),
            embed_dim,
        )

        camera_and_register_tokens = self.inter_frame_blocks[block_idx](camera_and_register_tokens, None)
        tokens = torch.cat([camera_and_register_tokens, patch_tokens], dim=1)

        camera_and_register_tokens = tokens[:, : num_frames * patch_token_start].view(
            batch_size,
            num_frames,
            patch_token_start,
            embed_dim,
        )
        patch_tokens = tokens[:, num_frames * patch_token_start :].view(
            batch_size,
            num_frames,
            num_tokens - patch_token_start,
            embed_dim,
        )
        return torch.cat([camera_and_register_tokens, patch_tokens], dim=2)


def _build_patch_embed(patch_size: int, embed_dim: int) -> DinoVisionTransformer:
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=patch_size,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="max",
        pos_embed_rope_dtype="fp32",
        embed_dim=embed_dim,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-5,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
    )
    model.init_weights()
    return model


def slice_expand_and_flatten(token_tensor: torch.Tensor, batch_size: int, num_frames: int) -> torch.Tensor:
    """Slice the token tensor (first frame and other frames) and expand it to match the batch size and number of frames."""
    first_frame_token = token_tensor[:, 0:1].expand(batch_size, 1, *token_tensor.shape[2:])
    other_frame_tokens = token_tensor[:, 1:].expand(batch_size, num_frames - 1, *token_tensor.shape[2:])
    tokens = torch.cat([first_frame_token, other_frame_tokens], dim=1)
    return tokens.view(batch_size * num_frames, *tokens.shape[2:])
