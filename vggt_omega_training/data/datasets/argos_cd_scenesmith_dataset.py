"""Argos-CD-SceneSmith (House and Room variants): same on-disk layout as Argos-CD-HSSD.

Thin ``ArgosCDHSSD`` subclasses, registered separately so configs name the variant explicitly.
"""

from __future__ import annotations

from vggt_omega_training.data.datasets.argos_cd_hssd_dataset import ArgosCDHSSD


class ArgosCDSceneSmithHouse(ArgosCDHSSD):
    """Argos-CD-SceneSmith, house scenes. Data root: Data/Argos_CD/scenesmith/house."""


class ArgosCDSceneSmithRoom(ArgosCDHSSD):
    """Argos-CD-SceneSmith, room scenes. Data root: Data/Argos_CD/scenesmith/room."""
