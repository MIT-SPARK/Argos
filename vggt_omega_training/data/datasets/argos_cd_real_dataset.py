"""Argos-CD-real dataset (``argos_cd_real``): real-world, test split only."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from vggt_omega_training.data.datasets.scenediff_dataset import SceneDiff


class ArgosCDReal(SceneDiff):
    """Argos-CD-real: the real-world evaluation set, in the SceneDiff on-disk format.

    Test split only; scenes are the subdirectories of ``data_root`` (no splits JSON).
    Everything else is inherited from ``SceneDiff``.
    """

    registry_name: str = "argos_cd_real"

    def __init__(
        self,
        data_root: str | Path,
        split: str = "test",
        num_frames_fixed: int = 8,
        include_scenes: Optional[Sequence[str]] = None,
        image_resolution: int = 512,
        patch_size: int = 16,
        color_jitter: bool = True,
        horizontal_flip: bool = True,
        random_order_swap: bool = True,
        force_aspect_ratio: Optional[float] = None,
        stretch: bool = False,
        only_center_crop: bool = False,
        lighting_aug: str | None = None,
        use_view_match: bool = False,
        view_match_dir: Optional[str | Path] = None,
    ) -> None:
        if split != "test":
            raise ValueError(f"ArgosCDReal only supports split='test', got {split!r}")
        super().__init__(
            data_root=data_root,
            split=split,
            splits_dir=None,
            num_frames_fixed=num_frames_fixed,
            include_scenes=include_scenes,
            image_resolution=image_resolution,
            patch_size=patch_size,
            color_jitter=color_jitter,
            horizontal_flip=horizontal_flip,
            random_order_swap=random_order_swap,
            force_aspect_ratio=force_aspect_ratio,
            stretch=stretch,
            only_center_crop=only_center_crop,
            lighting_aug=lighting_aug,
            use_view_match=use_view_match,
            view_match_dir=view_match_dir,
        )

    def _resolve_scene_names(self) -> List[str]:
        scene_names = sorted(p.name for p in self.data_root.iterdir() if p.is_dir())
        if self.include_scenes is not None:
            scene_names = [s for s in scene_names if s in self.include_scenes]
        return scene_names
