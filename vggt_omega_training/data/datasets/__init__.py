"""Change-detection datasets and ``DATASET_REGISTRY`` (config name -> class).

Every dataset returns ``images`` (N, 3, H, W), ``change_target`` and ``change_valid_mask``
(N, H, W), ``frame_paths`` and ``session_boundaries``; augmentation lives in ``BaseCDDataset``.
"""

from vggt_omega_training.data.datasets.base_dataset import BaseCDDataset
from vggt_omega_training.data.datasets.changesim_dataset import ChangeSimCD
from vggt_omega_training.data.datasets.argos_cd_hssd_dataset import ArgosCDHSSD
from vggt_omega_training.data.datasets.pscd import PSCD, PSCDPers
from vggt_omega_training.data.datasets.scenediff_dataset import SceneDiff
from vggt_omega_training.data.datasets.argos_cd_real_dataset import ArgosCDReal
from vggt_omega_training.data.datasets.argos_cd_scenesmith_dataset import ArgosCDSceneSmithHouse, ArgosCDSceneSmithRoom
from vggt_omega_training.data.datasets.vl_cmu_cd_dataset import VLCMUCD, VLCMUCDBinary
from vggt_omega_training.data.datasets.vscd_dataset import VSCDCD

DATASET_REGISTRY: dict[str, type] = {
    "changesim": ChangeSimCD,
    "pscd": PSCD,
    "pscd_pers": PSCDPers,
    "vlcmucd": VLCMUCD,
    "vlcmucd_binary": VLCMUCDBinary,
    "vscd": VSCDCD,
    "scenediff": SceneDiff,
    "argos_cd_real": ArgosCDReal,
    "argos_cd_hssd": ArgosCDHSSD,
    "argos_cd_scenesmith_house": ArgosCDSceneSmithHouse,
    "argos_cd_scenesmith_room": ArgosCDSceneSmithRoom,
}

__all__ = [
    "DATASET_REGISTRY",
    "BaseCDDataset",
    "ChangeSimCD",
    "PSCD",
    "PSCDPers",
    "VLCMUCD",
    "VLCMUCDBinary",
    "VSCDCD",
    "SceneDiff",
    "ArgosCDReal",
    "ArgosCDHSSD",
    "ArgosCDSceneSmithHouse",
    "ArgosCDSceneSmithRoom",
]
