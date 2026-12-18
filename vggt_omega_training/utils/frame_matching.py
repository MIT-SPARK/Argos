"""Shared two-way top-k frame-matching utilities.

Used by ``scripts/compute_{scenediff,vscd}_view_matches.py`` to precompute the view-match
tables the video datasets read with ``use_view_match=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_salad_vpr = None  # lazily-built, module-level cache so the SALAD backbone loads once


def _get_salad_vpr(image_size: tuple[int, int]):
    global _salad_vpr
    if _salad_vpr is None:
        from vggt_omega_training.utils.salad_vpr import SaladVPR

        _salad_vpr = SaladVPR(image_size=image_size)
    return _salad_vpr


def compute_embeddings(
    image_paths: list[str | Path],
    method: str = "rgb32_cosine",
    resize: tuple[int, int] = (32, 32),
    salad_image_size: tuple[int, int] = (322, 322),
) -> np.ndarray:
    """Return L2-normalized embeddings, shape ``(N, D)``, one row per image.

    ``method`` is the single seam for swapping in richer embeddings later
    without touching matching/I/O/viewer code.
    """
    if method == "rgb32_cosine":
        embs = []
        for path in image_paths:
            img = Image.open(path).convert("RGB").resize(resize, Image.BILINEAR)
            vec = np.asarray(img, dtype=np.float32).reshape(-1)  # (3*H*W,)
            norm = np.linalg.norm(vec)
            embs.append(vec / norm if norm > 0 else vec)
        return np.stack(embs, axis=0)
    if method == "salad":
        # DINOv2 SALAD VPR global descriptors (vggt_omega_training/utils/salad_vpr.py).
        # `resize` is ignored here; SaladVPR uses its own `salad_image_size`.
        wrapper = _get_salad_vpr(salad_image_size)
        return wrapper.embed_paths(image_paths)
    raise ValueError(f"Unknown method: {method!r}")


def topk_matches(
    sim_matrix: np.ndarray, target_ids: list[str], k: int, exclude_identity: bool = False
) -> list[list[dict]]:
    """For each row of *sim_matrix*, return the top-k ``{frame, score}`` dicts."""
    results = []
    for i, row in enumerate(sim_matrix):
        row = row.copy()
        if exclude_identity and i < len(row):
            row[i] = -np.inf
        order = np.argsort(-row)[:k]
        results.append(
            [{"frame": target_ids[j], "score": round(float(row[j]), 4)} for j in order]
        )
    return results


@dataclass
class MatchUnit:
    """One query/reference video pair to be matched, from any dataset."""

    key: str
    ref_frame_ids: list[str]
    ref_frame_paths: list[str]
    qry_frame_ids: list[str]
    qry_frame_paths: list[str]


def match_unit_to_json(
    unit: MatchUnit,
    method: str = "salad",
    k: int = 10,
    resize: tuple[int, int] = (32, 32),
    salad_image_size: tuple[int, int] = (322, 322),
) -> dict:
    """Compute both-direction top-k matches for one :class:`MatchUnit`.

    Returns a JSON-ready dict with the top-k matches in both directions.
    """
    emb_ref = compute_embeddings(
        unit.ref_frame_paths, method=method, resize=resize, salad_image_size=salad_image_size
    )
    emb_qry = compute_embeddings(
        unit.qry_frame_paths, method=method, resize=resize, salad_image_size=salad_image_size
    )
    sim = emb_ref @ emb_qry.T  # (N_ref, N_qry); rows are L2-normalized -> cosine similarity

    ref_to_qry_lists = topk_matches(sim, unit.qry_frame_ids, k)
    qry_to_ref_lists = topk_matches(sim.T, unit.ref_frame_ids, k)

    return {
        "key": unit.key,
        "method": method,
        "k": k,
        "ref_frame_ids": unit.ref_frame_ids,
        "ref_frame_paths": unit.ref_frame_paths,
        "qry_frame_ids": unit.qry_frame_ids,
        "qry_frame_paths": unit.qry_frame_paths,
        "ref_to_qry": dict(zip(unit.ref_frame_ids, ref_to_qry_lists)),
        "qry_to_ref": dict(zip(unit.qry_frame_ids, qry_to_ref_lists)),
    }


def match_unit_to_arrays(
    unit: MatchUnit,
    method: str = "salad",
    k: int = 5,
    resize: tuple[int, int] = (32, 32),
    salad_image_size: tuple[int, int] = (322, 322),
) -> dict:
    """Compute both-direction top-k matches for one :class:`MatchUnit`, as
    integer *positional* indices into ``unit.ref_frame_ids`` / ``unit.qry_frame_ids``
    (index ``0`` = ``unit.ref_frame_ids[0]`` / ``unit.qry_frame_ids[0]``, etc.) rather
    than the frame-id-keyed JSON :func:`match_unit_to_json` returns. Compact array
    form suited for a per-scene ``.npz`` (see ``scripts/compute_scenediff_view_matches.py``).

    ``k`` is clamped to the size of the *target* list on each side (top-k can't
    exceed the number of candidates).
    """
    emb_ref = compute_embeddings(
        unit.ref_frame_paths, method=method, resize=resize, salad_image_size=salad_image_size
    )
    emb_qry = compute_embeddings(
        unit.qry_frame_paths, method=method, resize=resize, salad_image_size=salad_image_size
    )
    sim = emb_ref @ emb_qry.T  # (N_ref, N_qry); rows are L2-normalized -> cosine similarity

    k_ref_to_qry = min(k, sim.shape[1])
    k_qry_to_ref = min(k, sim.shape[0])

    order_ref_to_qry = np.argsort(-sim, axis=1)[:, :k_ref_to_qry]  # (N_ref, k)
    score_ref_to_qry = np.take_along_axis(sim, order_ref_to_qry, axis=1)

    sim_t = sim.T
    order_qry_to_ref = np.argsort(-sim_t, axis=1)[:, :k_qry_to_ref]  # (N_qry, k)
    score_qry_to_ref = np.take_along_axis(sim_t, order_qry_to_ref, axis=1)

    return {
        "idx_ref_to_qry": order_ref_to_qry.astype(np.int32),
        "score_ref_to_qry": score_ref_to_qry.astype(np.float32),
        "idx_qry_to_ref": order_qry_to_ref.astype(np.int32),
        "score_qry_to_ref": score_qry_to_ref.astype(np.float32),
    }
