"""DINOv2 SALAD wrapper (``third_party/salad``) computing global image descriptors for frame matching.

Reuses ``salad.eval.load_model`` / ``input_transform`` so it stays in sync with upstream.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from salad.eval import input_transform, load_model

_RELEASE_CKPT_URL = "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt"


def _resolve_checkpoint(ckpt_path: str | Path | None) -> str:
    """Return a local path to the pretrained dino_salad.ckpt.

    If `ckpt_path` is given, use it as-is. Otherwise download (once; cached
    by torch hub) the official release checkpoint referenced by
    `third_party/salad/hubconf.py::dinov2_salad`.
    """
    if ckpt_path is not None:
        return str(ckpt_path)

    hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
    hub_dir.mkdir(parents=True, exist_ok=True)
    local_path = hub_dir / "dino_salad.ckpt"
    if not local_path.exists():
        torch.hub.download_url_to_file(_RELEASE_CKPT_URL, str(local_path))
    return str(local_path)


class SaladVPR:
    """L2-normalized DINOv2 SALAD global descriptors (cosine similarity = dot product); needs CUDA."""

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        image_size: tuple[int, int] = (322, 322),
        batch_size: int = 32,
    ):
        h, w = image_size
        assert h % 14 == 0 and w % 14 == 0, (
            f"image_size {image_size} must be a multiple of 14 (DINOv2 patch size)"
        )
        assert torch.cuda.is_available(), "SaladVPR requires a CUDA GPU (salad.eval.load_model loads onto 'cuda')"

        self.image_size = image_size
        self.batch_size = batch_size
        self.device = "cuda"

        resolved_ckpt = _resolve_checkpoint(ckpt_path)
        self.model = load_model(resolved_ckpt)
        self.transform = input_transform(image_size=image_size)

    @torch.inference_mode()
    def embed_paths(self, image_paths: list[str | Path]) -> np.ndarray:
        """Return L2-normalized descriptors, shape (N, D), one row per image."""
        from PIL import Image

        all_descs = []
        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[start : start + self.batch_size]
            imgs = torch.stack(
                [self.transform(Image.open(p).convert("RGB")) for p in batch_paths]
            ).to(self.device)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                descs = self.model(imgs)

            descs = torch.nn.functional.normalize(descs.float(), p=2, dim=-1)
            all_descs.append(descs.cpu().numpy())

        return np.concatenate(all_descs, axis=0)
