# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Gradio demo for Argos change detection on two image/video sessions, with 3D visualization."""

import argparse
import gc
import glob
import json
import os
import shutil
from datetime import datetime

import cv2
import gradio as gr
import numpy as np
import torch
import yaml

from visual_util import build_full_extrinsics_4x4
from visual_util import predictions_to_glb
from visual_util import render_change_visualization_html
from visual_util import select_pointcloud_mode
from vggt_omega.models.argos import Argos
from vggt_omega.models.cd_state import load_trained_state_dict
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

# Explicit extension list (rather than gr.Video's MIME-wildcard "video/*" upload filter) so
# .mov/.MOV uploads aren't silently hidden by browsers on systems without a video/quicktime
# MIME association.
VIDEO_EXTENSIONS = [".mp4", ".mov", ".MOV", ".avi", ".mkv", ".webm"]

# Display label -> internal mode key consumed by visual_util.select_pointcloud_mode.
POINTCLOUD_MODE_LABELS = {
    "Joint (all)": "joint",
    "Session 1 only": "session1",
    "Session 2 only": "session2",
    "Timestamp 1": "timestamp1",
    "Timestamp 2": "timestamp2",
}


def load_model_config(path: str | None) -> dict:
    """Read the `model:` block from a training/eval-style YAML config.

    Only the `model:` sub-dict is returned; unrelated top-level keys (train_data, image_resolution,
    etc.) and training-only model keys (name, checkpoint, unfreeze_all, cd_warm_start, ...) are
    ignored downstream since load_model only reads the specific CD-head keys it needs.
    """
    if path is None:
        return {}
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model config not found: {path}")

    with open(path) as f:
        raw_config = yaml.safe_load(f)

    if not isinstance(raw_config, dict) or "model" not in raw_config:
        raise ValueError(f"Model config {path} must have a top-level 'model:' block.")

    return raw_config["model"]


def load_model(checkpoint_path: str, cd_checkpoint_path: str, model_config: dict | None = None) -> Argos:
    """Base VGGT-Omega checkpoint + CD checkpoint (CD modules only) -> Argos on CUDA."""
    if not torch.cuda.is_available():
        raise gr.Error("CUDA is required to run VGGT-Omega.")
    for path in (checkpoint_path, cd_checkpoint_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

    cfg = model_config or {}
    model = Argos(
        enable_camera=True,
        enable_depth=True,
        enable_alignment=False,
        enable_change=True,
        cd_intermediate_layer_idx=cfg.get("cd_intermediate_layer_idx", [4, 11, 17, 23]),
        cd_out_channels=cfg.get("cd_out_channels", [256, 512, 1024, 1024]),
        cd_resize_scales=cfg.get("cd_resize_scales", None),
        enable_inter_session_attn=cfg.get("enable_inter_session_attn", False),
        inter_session_attn_block_type=cfg.get("inter_session_attn_block_type", "full"),
        inter_session_attn_num_heads=cfg.get("inter_session_attn_num_heads", 16),
        camera_reader_type=cfg.get("camera_reader_type", None),
        camera_reader_hidden_ratio=cfg.get("camera_reader_hidden_ratio", 0.5),
        camera_reader_use_residual=cfg.get("camera_reader_use_residual", True),
    ).eval()

    base_state = torch.load(checkpoint_path, map_location="cpu")
    missing, _ = model.load_state_dict(base_state, strict=False)
    backbone_prefixes = tuple(f"{m}." for m in Argos.PRETRAINED_MODULES)
    missing_backbone = [k for k in missing if k.startswith(backbone_prefixes)]
    if missing_backbone:
        raise RuntimeError(f"Base checkpoint lacks backbone keys: {missing_backbone[:10]} ...")

    cd_state = torch.load(cd_checkpoint_path, map_location="cpu")
    cd_state = cd_state.get("model", cd_state)
    # Raises if the CD checkpoint doesn't match --model-config (pass the run's train_config.yaml).
    load_trained_state_dict(model, cd_state)
    return model.to("cuda")


def _load_session_images(target_dir: str) -> tuple[list[str], int]:
    """Return the ordered flat frame-path list (session1 then session2) and num_session_a."""
    meta_path = os.path.join(target_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise gr.Error("No session metadata found. Please upload images or a video first.")
    with open(meta_path) as f:
        meta = json.load(f)

    session1_dir = os.path.join(target_dir, "images", "session1")
    session2_dir = os.path.join(target_dir, "images", "session2")
    session1_paths = sorted(glob.glob(os.path.join(session1_dir, "*")))
    session2_paths = sorted(glob.glob(os.path.join(session2_dir, "*")))
    if len(session1_paths) == 0 or len(session2_paths) == 0:
        raise gr.Error("Both Session 1 and Session 2 need at least one image or video.")

    image_paths = session1_paths + session2_paths
    num_session_a = meta.get("num_session_a", len(session1_paths))
    return image_paths, num_session_a


def run_model(target_dir: str, model: Argos, image_resolution: int) -> dict:
    print(f"Processing images from {target_dir}")

    image_names, num_session_a = _load_session_images(target_dir)

    images = load_and_preprocess_images(image_names, image_resolution=image_resolution).to("cuda")
    print(f"Preprocessed images shape: {tuple(images.shape)}, num_session_a={num_session_a}")

    with torch.inference_mode():
        predictions = model(images, num_session_a=num_session_a)

    extrinsic, intrinsic = encoding_to_camera(
        predictions["pose_enc"],
        predictions["images"].shape[-2:],
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    predictions_np = {}
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
            if value.shape[0] == 1:
                value = value[0]
            predictions_np[key] = value

    predictions_np["world_points_from_depth"] = unproject_depth_map_to_point_map(
        predictions_np["depth"],
        predictions_np["extrinsic"],
        predictions_np["intrinsic"],
    )

    torch.cuda.empty_cache()
    return predictions_np


def unproject_depth_map_to_point_map(depth_map: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    depth = depth_map[..., 0]
    num_frames, height, width = depth.shape

    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = np.broadcast_to(x[None], (num_frames, height, width))
    y = np.broadcast_to(y[None], (num_frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]

    camera_points = np.stack(
        [
            (x - cx) / fx * depth,
            (y - cy) / fy * depth,
            depth,
        ],
        axis=-1,
    )

    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    )


def _session_frame_ranges(num_frames: int, num_session_a: int) -> list[tuple[int, int]]:
    """Split the flat [0, num_frames) frame axis into (session1, session2) index ranges."""
    return [(0, num_session_a), (num_session_a, num_frames)]


def save_depth_images(predictions: dict, target_dir: str, num_session_a: int) -> None:
    """Save per-frame colorized depth PNGs under target_dir/depth/session{1,2}/.

    Each frame is normalized to its own 2nd-98th depth percentile; invalid pixels are black.
    """
    depth = predictions["depth"][..., 0]  # (N, H, W)

    for session_idx, (start, end) in enumerate(_session_frame_ranges(depth.shape[0], num_session_a), start=1):
        session_dir = os.path.join(target_dir, "depth", f"session{session_idx}")
        os.makedirs(session_dir, exist_ok=True)
        for local_idx, i in enumerate(range(start, end)):
            frame_depth = depth[i]
            valid = np.isfinite(frame_depth) & (frame_depth > 0)
            if valid.any():
                lo, hi = np.percentile(frame_depth[valid], [2, 98])
            else:
                lo, hi = 0.0, 1.0
            normalized = np.clip((frame_depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            depth_u8 = (normalized * 255).astype(np.uint8)
            colored = cv2.applyColorMap(depth_u8, cv2.COLORMAP_VIRIDIS)
            colored[~valid] = 0
            cv2.imwrite(os.path.join(session_dir, f"frame_{local_idx:03d}.png"), colored)


def save_mask_images(
    predictions: dict, target_dir: str, num_session_a: int, change_probability_threshold: float
) -> None:
    """Save a per-frame binary change-mask PNG under target_dir/mask/session{1,2}/.

    `change_prob` is thresholded at `change_probability_threshold` into a uint8 {0, 255}
    mask (no valid-mask concept here, unlike training GT). Frames are split into their own
    session subfolder (index relative to that session), mirroring `save_depth_images`.
    No-op if the model didn't produce `change_prob` (change detection disabled).
    """
    if "change_prob" not in predictions:
        return
    change_prob = predictions["change_prob"]  # (N, H, W)

    for session_idx, (start, end) in enumerate(
        _session_frame_ranges(change_prob.shape[0], num_session_a), start=1
    ):
        session_dir = os.path.join(target_dir, "mask", f"session{session_idx}")
        os.makedirs(session_dir, exist_ok=True)
        for local_idx, i in enumerate(range(start, end)):
            binary_mask = (change_prob[i] > change_probability_threshold).astype(np.uint8) * 255
            cv2.imwrite(os.path.join(session_dir, f"frame_{local_idx:03d}.png"), binary_mask)


def save_overlay_images(
    predictions: dict, target_dir: str, num_session_a: int, change_probability_threshold: float
) -> None:
    """Save per-frame RGB + change-mask overlays under target_dir/overlay/session{1,2}/.

    Uses the preprocessed frames, so overlays align with the saved masks; no-op without
    ``change_prob`` or ``images``.
    """
    if "change_prob" not in predictions or "images" not in predictions:
        return
    change_prob = predictions["change_prob"]  # (N, H, W)
    images = predictions["images"]  # (N, 3, H, W) float [0, 1], RGB

    red_bgr = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    alpha = 0.5

    for session_idx, (start, end) in enumerate(
        _session_frame_ranges(change_prob.shape[0], num_session_a), start=1
    ):
        session_dir = os.path.join(target_dir, "overlay", f"session{session_idx}")
        os.makedirs(session_dir, exist_ok=True)
        for local_idx, i in enumerate(range(start, end)):
            bgr = np.transpose(images[i], (1, 2, 0))[..., ::-1].copy()  # (H, W, 3) BGR float [0, 1]
            mask = change_prob[i] > change_probability_threshold
            bgr[mask] = (1.0 - alpha) * bgr[mask] + alpha * red_bgr
            overlay_u8 = np.clip(bgr * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(session_dir, f"frame_{local_idx:03d}.png"), overlay_u8)


def file_path(file_data) -> str:
    if isinstance(file_data, dict):
        if "name" in file_data:
            return file_data["name"]
        if "path" in file_data:
            return file_data["path"]
        if file_data.get("video") is not None:
            return file_path(file_data["video"])
    if hasattr(file_data, "name"):
        return file_data.name
    return str(file_data)


def _sample_video_frames(video_path: str, target_dir_images: str, video_sample_fps: float, num_frames: int | None) -> list[str]:
    """Extract frames from a video into target_dir_images.

    If num_frames is a positive int, uniformly sample exactly that many evenly-spaced
    frames. Otherwise fall back to fps-based interval sampling using video_sample_fps.
    """
    video = cv2.VideoCapture(video_path)
    image_paths = []

    if num_frames is not None and num_frames > 0:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            # Fall back to reading sequentially and counting, for videos with unreliable metadata.
            frames = []
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                frames.append(frame)
            total = len(frames)
            indices = set(np.linspace(0, max(total - 1, 0), min(num_frames, total)).round().astype(int).tolist())
            for saved_idx, idx in enumerate(sorted(indices)):
                image_path = os.path.join(target_dir_images, f"{saved_idx:06}.png")
                cv2.imwrite(image_path, frames[idx])
                image_paths.append(image_path)
        else:
            indices = np.linspace(0, total - 1, min(num_frames, total)).round().astype(int)
            for saved_idx, idx in enumerate(indices):
                video.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = video.read()
                if not ok:
                    continue
                image_path = os.path.join(target_dir_images, f"{saved_idx:06}.png")
                cv2.imwrite(image_path, frame)
                image_paths.append(image_path)
    else:
        fps = video.get(cv2.CAP_PROP_FPS)
        video_sample_fps = max(float(video_sample_fps), 0.1)
        frame_interval = max(int(round((fps if fps and fps > 0 else 1) / video_sample_fps)), 1)

        frame_idx = 0
        saved_idx = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if frame_idx % frame_interval == 0:
                image_path = os.path.join(target_dir_images, f"{saved_idx:06}.png")
                cv2.imwrite(image_path, frame)
                image_paths.append(image_path)
                saved_idx += 1
            frame_idx += 1

    video.release()
    return sorted(image_paths)


def _video_signature(input_video, num_frames, video_sample_fps) -> tuple | None:
    """Identity of the inputs that determine a session's extracted video frames.

    None means "no video uploaded". fps is only part of the signature when num_frames
    is unset (0), since fps is otherwise ignored by _sample_video_frames.
    """
    if input_video is None:
        return None
    video_path = file_path(input_video)
    n = int(num_frames) if num_frames else 0
    fps = float(video_sample_fps) if n <= 0 else None
    return (video_path, n, fps)


def _staging_dir(session_index: int) -> str:
    return os.path.join("demo_outputs", ".staging", f"session{session_index}")


def _staging_signature_matches(staging_dir: str, sig: tuple) -> bool:
    sig_path = os.path.join(staging_dir, "signature.json")
    if not os.path.exists(sig_path):
        return False
    with open(sig_path) as f:
        cached_sig = json.load(f)
    if cached_sig != list(sig):
        return False
    return any(name != "signature.json" for name in os.listdir(staging_dir))


def _update_video_staging(session_index: int, input_video, num_frames, video_sample_fps) -> list[str]:
    """(Re)extract a session's video frames into a reused scratch folder, for live preview.

    Cache-checked via a signature.json sidecar so repeated .change events with unchanged
    inputs skip re-decoding the video. Returns [] (and clears any stale staging dir) when
    no video is uploaded for this session.
    """
    staging_dir = _staging_dir(session_index)
    sig = _video_signature(input_video, num_frames, video_sample_fps)

    if sig is None:
        if os.path.isdir(staging_dir):
            shutil.rmtree(staging_dir)
        return []

    if _staging_signature_matches(staging_dir, sig):
        return sorted(name for name in glob.glob(os.path.join(staging_dir, "*")) if not name.endswith("signature.json"))

    if os.path.isdir(staging_dir):
        shutil.rmtree(staging_dir)
    os.makedirs(staging_dir, exist_ok=True)

    video_path, n, _ = sig
    frames = _sample_video_frames(video_path, staging_dir, video_sample_fps, n if n > 0 else None)
    with open(os.path.join(staging_dir, "signature.json"), "w") as f:
        json.dump(list(sig), f)
    return sorted(frames)


def _handle_session_uploads(session_index: int, session_dir: str, input_video, input_images, video_sample_fps, num_frames) -> list[str]:
    os.makedirs(session_dir, exist_ok=True)
    image_paths = []

    if input_images is not None:
        for item in input_images:
            src_path = file_path(item)
            dst_path = os.path.join(session_dir, os.path.basename(src_path))
            shutil.copy(src_path, dst_path)
            image_paths.append(dst_path)

    sig = _video_signature(input_video, num_frames, video_sample_fps)
    if sig is not None:
        staging_dir = _staging_dir(session_index)
        if _staging_signature_matches(staging_dir, sig):
            for name in os.listdir(staging_dir):
                if name == "signature.json":
                    continue
                src_path = os.path.join(staging_dir, name)
                dst_path = os.path.join(session_dir, name)
                shutil.copy2(src_path, dst_path)
                image_paths.append(dst_path)
        else:
            video_path, n, _ = sig
            image_paths.extend(
                _sample_video_frames(video_path, session_dir, video_sample_fps, n if n > 0 else None)
            )

    return sorted(image_paths)


def create_target_dir(
    input_video1,
    input_images1,
    num_frames1,
    input_video2,
    input_images2,
    num_frames2,
    video_sample_fps=1.0,
):
    """Build the permanent, cacheable demo_outputs/input_images_<ts>/ folder.

    Only called at Reconstruct time (not on every upload/param change) — reuses staged
    video frames when their signature still matches the current inputs, else re-extracts.
    """
    gc.collect()
    torch.cuda.empty_cache()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target_dir = os.path.join("demo_outputs", f"input_images_{timestamp}")
    session1_dir = os.path.join(target_dir, "images", "session1")
    session2_dir = os.path.join(target_dir, "images", "session2")
    os.makedirs(target_dir, exist_ok=True)

    session1_paths = _handle_session_uploads(1, session1_dir, input_video1, input_images1, video_sample_fps, num_frames1)
    session2_paths = _handle_session_uploads(2, session2_dir, input_video2, input_images2, video_sample_fps, num_frames2)

    with open(os.path.join(target_dir, "meta.json"), "w") as f:
        json.dump({"num_session_a": len(session1_paths)}, f)

    return target_dir, session1_paths, session2_paths


def update_gallery_on_upload(
    input_video1,
    input_images1,
    num_frames1,
    input_video2,
    input_images2,
    num_frames2,
    video_sample_fps,
):
    """Preview-only: never creates a permanent demo_outputs folder.

    Plain image uploads are previewed straight from their Gradio temp paths (no copy).
    Video uploads are extracted into a reused, signature-cached scratch folder per session.
    """
    if not any([input_video1, input_images1, input_video2, input_images2]):
        return None, "None", None, None, "Upload images or a video for both sessions.", "<div>Change visualization will appear after reconstruction.</div>"

    image_paths1 = sorted(file_path(item) for item in (input_images1 or []))
    image_paths2 = sorted(file_path(item) for item in (input_images2 or []))
    video_frames1 = _update_video_staging(1, input_video1, num_frames1, video_sample_fps)
    video_frames2 = _update_video_staging(2, input_video2, num_frames2, video_sample_fps)

    return (
        None,
        "None",
        image_paths1 + video_frames1,
        image_paths2 + video_frames2,
        "Upload complete. Click Reconstruct.",
        "<div>Change visualization will appear after reconstruction.</div>",
    )


def gradio_demo(
    target_dir,
    model,
    image_resolution,
    conf_thres=20.0,
    mask_black_bg=False,
    mask_white_bg=False,
    show_cam=True,
    mask_sky=False,
    max_points_k=1000,
    pointcloud_mode="Joint (all)",
    change_probability_threshold=0.5,
    point_size=0.0,
    mark_change=False,
    save_depth=False,
    save_mask=False,
):
    if not target_dir or target_dir == "None" or not os.path.isdir(target_dir):
        raise gr.Error("Please upload images or a video first.")

    conf_thres = max(3.0, float(conf_thres))

    gc.collect()
    torch.cuda.empty_cache()

    image_names, num_session_a = _load_session_images(target_dir)

    predictions = run_model(target_dir, model, image_resolution)
    prediction_save_path = os.path.join(target_dir, "predictions.npz")
    np.savez(prediction_save_path, **predictions)

    if save_depth:
        save_depth_images(predictions, target_dir, num_session_a)
    if save_mask:
        save_mask_images(predictions, target_dir, num_session_a, change_probability_threshold)
        save_overlay_images(predictions, target_dir, num_session_a, change_probability_threshold)

    glbfile = glb_path(
        target_dir,
        conf_thres,
        mask_black_bg,
        mask_white_bg,
        show_cam,
        mask_sky,
        max_points_k,
        pointcloud_mode,
        change_probability_threshold,
        point_size,
        mark_change,
    )
    scene = _build_scene(
        predictions,
        target_dir,
        conf_thres,
        mask_black_bg,
        mask_white_bg,
        show_cam,
        mask_sky,
        max_points_k,
        pointcloud_mode,
        change_probability_threshold,
        point_size,
        mark_change,
    )
    scene.export(file_obj=glbfile)

    del predictions
    gc.collect()
    torch.cuda.empty_cache()

    return (
        glbfile,
        f"Reconstruction complete: {len(image_names)} frames.",
    )


def glb_path(
    target_dir,
    conf_thres,
    mask_black_bg,
    mask_white_bg,
    show_cam,
    mask_sky,
    max_points_k,
    pointcloud_mode="Joint (all)",
    change_probability_threshold=0.5,
    point_size=0.0,
    mark_change=False,
):
    mode_key = POINTCLOUD_MODE_LABELS.get(pointcloud_mode, pointcloud_mode)
    return os.path.join(
        target_dir,
        f"scene_mode{mode_key}_prob{float(change_probability_threshold):.2f}_"
        f"conf{conf_thres}_black{mask_black_bg}_white{mask_white_bg}_"
        f"cam{show_cam}_sky{mask_sky}_max{int(max_points_k)}k_point{float(point_size):.2f}_"
        f"mark{bool(mark_change)}.glb",
    )


def _build_scene(
    predictions,
    target_dir,
    conf_thres,
    mask_black_bg,
    mask_white_bg,
    show_cam,
    mask_sky,
    max_points_k,
    pointcloud_mode,
    change_probability_threshold,
    point_size=0.0,
    mark_change=False,
):
    mode_key = POINTCLOUD_MODE_LABELS.get(pointcloud_mode, pointcloud_mode)
    _, num_session_a = _load_session_images(target_dir)

    frame_indices, exclude_mask = select_pointcloud_mode(
        predictions, mode_key, num_session_a, change_probability_threshold
    )
    alignment_extrinsics = build_full_extrinsics_4x4(predictions["extrinsic"])
    change_mask = (
        predictions["change_prob"] > float(change_probability_threshold) if mark_change else None
    )

    return predictions_to_glb(
        predictions,
        conf_thres=conf_thres,
        mask_black_bg=mask_black_bg,
        mask_white_bg=mask_white_bg,
        show_cam=show_cam,
        mask_sky=mask_sky,
        target_dir=target_dir,
        max_points=int(max_points_k * 1000),
        frame_indices=frame_indices,
        exclude_mask=exclude_mask,
        alignment_extrinsics=alignment_extrinsics,
        point_size=float(point_size),
        change_mask=change_mask,
    )


def update_visualization(
    target_dir,
    conf_thres,
    mask_black_bg,
    mask_white_bg,
    show_cam,
    mask_sky,
    max_points_k,
    pointcloud_mode="Joint (all)",
    change_probability_threshold=0.5,
    point_size=0.0,
    mark_change=False,
):
    if not target_dir or target_dir == "None" or not os.path.isdir(target_dir):
        return None, "No reconstruction available. Click Reconstruct first."

    predictions_path = os.path.join(target_dir, "predictions.npz")
    if not os.path.exists(predictions_path):
        return None, "No reconstruction available. Click Reconstruct first."

    conf_thres = max(3.0, float(conf_thres))

    glbfile = glb_path(
        target_dir,
        conf_thres,
        mask_black_bg,
        mask_white_bg,
        show_cam,
        mask_sky,
        max_points_k,
        pointcloud_mode,
        change_probability_threshold,
        point_size,
        mark_change,
    )
    if not os.path.exists(glbfile):
        with np.load(predictions_path) as loaded:
            predictions = {key: np.array(loaded[key]) for key in loaded.files}
        scene = _build_scene(
            predictions,
            target_dir,
            conf_thres,
            mask_black_bg,
            mask_white_bg,
            show_cam,
            mask_sky,
            max_points_k,
            pointcloud_mode,
            change_probability_threshold,
            point_size,
            mark_change,
        )
        scene.export(file_obj=glbfile)

    return glbfile, "Visualization updated."


def list_existing_scenes() -> list[str]:
    """Return saved scene dirs (containing predictions.npz), newest-first."""
    scenes = []
    demo_dir = "demo_outputs"
    if os.path.isdir(demo_dir):
        for name in sorted(os.listdir(demo_dir), reverse=True):
            if name.startswith("."):
                continue
            folder = os.path.join(demo_dir, name)
            if os.path.isdir(folder) and os.path.exists(os.path.join(folder, "predictions.npz")):
                scenes.append(folder)
    return scenes


def load_existing_scene(
    target_dir,
    conf_thres,
    mask_black_bg,
    mask_white_bg,
    show_cam,
    mask_sky,
    max_points_k,
    pointcloud_mode="Joint (all)",
    change_probability_threshold=0.5,
    point_size=0.0,
    mark_change=False,
):
    if not target_dir or not os.path.isdir(target_dir):
        return None, "No scene selected.", "None", None, None
    if not os.path.exists(os.path.join(target_dir, "predictions.npz")):
        return None, "Selected folder has no predictions.npz.", "None", None, None

    session1_paths = sorted(glob.glob(os.path.join(target_dir, "images", "session1", "*")))
    session2_paths = sorted(glob.glob(os.path.join(target_dir, "images", "session2", "*")))
    glbfile, log_msg = update_visualization(
        target_dir,
        conf_thres,
        mask_black_bg,
        mask_white_bg,
        show_cam,
        mask_sky,
        max_points_k,
        pointcloud_mode,
        change_probability_threshold,
        point_size,
        mark_change,
    )
    if glbfile is None:
        return None, log_msg, "None", None, None
    num_frames = len(session1_paths) + len(session2_paths)
    return (
        glbfile,
        f"Loaded: {os.path.basename(target_dir)} ({num_frames} frames).",
        target_dir,
        session1_paths,
        session2_paths,
    )


def clear_model3d():
    return None


def update_log():
    return "Loading and Reconstructing..."


def update_visual_log():
    return "Updating visualization..."


def update_change_visualization(target_dir, change_probability_threshold, show_heatmap):
    if not target_dir or target_dir == "None" or not os.path.isdir(target_dir):
        return "<div>Change visualization will appear after reconstruction.</div>"

    predictions_path = os.path.join(target_dir, "predictions.npz")
    if not os.path.exists(predictions_path):
        return "<div>No reconstruction available. Click Reconstruct first.</div>"

    with np.load(predictions_path) as loaded:
        predictions = {key: np.array(loaded[key]) for key in loaded.files}

    return render_change_visualization_html(
        predictions,
        target_dir=target_dir,
        change_probability_threshold=change_probability_threshold,
        show_heatmap=show_heatmap,
    )


def build_ui(
    model: Argos,
    image_resolution: int,
    enable_point_size_control: bool = False,
    save_depth: bool = False,
    save_mask: bool = False,
):
    def reconstruct(
        input_video1,
        input_images1,
        num_frames1,
        input_video2,
        input_images2,
        num_frames2,
        video_sample_fps,
        conf_thres,
        mask_black_bg,
        mask_white_bg,
        show_cam,
        mask_sky,
        max_points_k,
        pointcloud_mode,
        change_probability_threshold,
        point_size,
        mark_change,
    ):
        target_dir, _, _ = create_target_dir(
            input_video1,
            input_images1,
            num_frames1,
            input_video2,
            input_images2,
            num_frames2,
            video_sample_fps,
        )
        glbfile, log_msg = gradio_demo(
            target_dir,
            model,
            image_resolution,
            conf_thres,
            mask_black_bg,
            mask_white_bg,
            show_cam,
            mask_sky,
            max_points_k,
            pointcloud_mode,
            change_probability_threshold,
            point_size,
            mark_change,
            save_depth=save_depth,
            save_mask=save_mask,
        )
        return target_dir, glbfile, log_msg

    theme = gr.themes.Ocean()
    theme.set(
        checkbox_label_background_fill_selected="*button_primary_background_fill",
        checkbox_label_text_color_selected="*button_primary_text_color",
    )

    with gr.Blocks(
        theme=theme,
        css="""
        .custom-log * {
            font-style: italic;
            font-size: 22px !important;
            background-image: linear-gradient(120deg, #0ea5e9 0%, #6ee7b7 60%, #34d399 100%);
            -webkit-background-clip: text;
            background-clip: text;
            font-weight: bold !important;
            color: transparent !important;
            text-align: center !important;
        }

        .cd-change-panel {
            margin-top: 0.5rem;
        }

        """,
    ) as demo:
        gr.HTML(
            """
        <h1>Argos Scene Change Detection</h1>
        <p>
        <a href="https://github.com/MIT-SPARK/Argos">🐙 GitHub Repository</a> |
        <a href="https://www.multyxu.com/argos/">Project Page</a> |
        <a href="https://arxiv.org/abs/2610.10181">Paper</a>
        </p>

        <div style="font-size: 16px; line-height: 1.5;">
        <p>Upload two sessions (each a video or a set of images) capturing the same scene at different times. Argos predicts per-frame change masks and reconstructs a joint 3D point cloud with estimated camera poses across both sessions, built on VGGT-Ω.</p>

        <h3>Getting Started:</h3>
        <ol>
            <li><strong>Upload Session 1 and Session 2:</strong> Use the panels below to provide a video or images for each session. For videos, either set "Frames" to sample a fixed number of evenly-spaced frames, or leave it at 0 to sample by the shared "Video Sampling FPS" slider.</li>
            <li><strong>Preview:</strong> Each session's frames appear in its own gallery.</li>
            <li><strong>Reconstruct:</strong> Click "Reconstruct" to run inference and build the joint GLB scene (all frames from both sessions).</li>
            <li><strong>Visualize:</strong> The point cloud and camera poses appear in the viewer on the right. You can rotate, pan, zoom, and download the GLB file.</li>
            <li>
            <strong>Adjust Visualization (Optional):</strong>
            After reconstruction, adjust the visualization options and click "Update Visual" to refresh the GLB without rerunning inference.
            </li>
        </ol>
        <p><strong style="color: #0ea5e9;">Please note:</strong> <span style="color: #0ea5e9; font-weight: bold;">The demo limits Max Points by default to keep the UI responsive; increase Max Points if you need a denser point cloud.</span></p>
        </div>
            """
        )

        target_dir_output = gr.Textbox(label="Target Dir", visible=False, value="None")

        with gr.Row():
            with gr.Column(scale=2):
                video_sample_fps = gr.Slider(
                    minimum=0.5,
                    maximum=2.0,
                    value=1.0,
                    step=0.1,
                    label="Video Sampling FPS (used when a session's Frames is 0)",
                    interactive=True,
                )

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Session 1")
                        input_video1 = gr.File(
                            file_types=VIDEO_EXTENSIONS,
                            label="Upload Video (Session 1)",
                            interactive=True,
                        )
                        num_frames1 = gr.Number(
                            label="Frames (0 = use fps)", value=0, precision=0, minimum=0, interactive=True
                        )
                        input_images1 = gr.File(file_count="multiple", label="Upload Images (Session 1)", interactive=True)
                        image_gallery1 = gr.Gallery(
                            label="Session 1 Preview",
                            columns=4,
                            height="220px",
                            show_download_button=True,
                            object_fit="contain",
                            preview=True,
                        )
                    with gr.Column():
                        gr.Markdown("### Session 2")
                        input_video2 = gr.File(
                            file_types=VIDEO_EXTENSIONS,
                            label="Upload Video (Session 2)",
                            interactive=True,
                        )
                        num_frames2 = gr.Number(
                            label="Frames (0 = use fps)", value=0, precision=0, minimum=0, interactive=True
                        )
                        input_images2 = gr.File(file_count="multiple", label="Upload Images (Session 2)", interactive=True)
                        image_gallery2 = gr.Gallery(
                            label="Session 2 Preview",
                            columns=4,
                            height="220px",
                            show_download_button=True,
                            object_fit="contain",
                            preview=True,
                        )

                gr.Markdown("**— or load a previously-constructed scene —**")
                with gr.Row():
                    existing_dropdown = gr.Dropdown(
                        choices=list_existing_scenes(),
                        label="Existing Reconstructions",
                        interactive=True,
                        scale=4,
                    )
                    refresh_btn = gr.Button("🔄", scale=1, min_width=40)
                with gr.Row():
                    load_btn = gr.Button("Load Selected", variant="secondary")

            with gr.Column(scale=4):
                with gr.Column():
                    gr.Markdown("**Reconstruction (Point Cloud and Camera Poses)**")
                    log_output = gr.Markdown(
                        "Please upload session 1 and session 2 data, then click Reconstruct.",
                        elem_classes=["custom-log"],
                    )
                    reconstruction_output = gr.Model3D(height=780, zoom_speed=0.2, pan_speed=0.2)

                pointcloud_mode = gr.Radio(
                    choices=list(POINTCLOUD_MODE_LABELS.keys()),
                    value="Joint (all)",
                    label="Point Cloud Mode",
                )
                
                with gr.Column(elem_classes=["cd-change-panel"]):
                    gr.Markdown("**Change Visualization**")
                    change_visual_output = gr.HTML("<div>Change visualization will appear after reconstruction.</div>")

                with gr.Row():
                    submit_btn = gr.Button("Reconstruct", scale=1, variant="primary")
                    update_visual_btn = gr.Button("Update Visual", scale=1)
                    clear_btn = gr.ClearButton(
                        [
                            input_video1,
                            input_images1,
                            input_video2,
                            input_images2,
                            reconstruction_output,
                            change_visual_output,
                            log_output,
                            target_dir_output,
                            image_gallery1,
                            image_gallery2,
                        ],
                        scale=1,
                    )

                with gr.Row():
                    conf_thres = gr.Slider(
                        minimum=2,
                        maximum=100,
                        value=50,
                        step=0.1,
                        label="Confidence Threshold (%)",
                    )
                    change_probability_threshold = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=0.5,
                        step=0.01,
                        label="Change Probability Threshold",
                    )
                    max_points_k = gr.Slider(
                        minimum=500,
                        maximum=10000,
                        value=1000,
                        step=500,
                        label="Max Points (K points)",
                    )
                    if enable_point_size_control:
                        point_size = gr.Slider(
                            minimum=0.5,
                            maximum=5.0,
                            value=1.5,
                            step=0.1,
                            label="Point Size",
                        )
                    else:
                        point_size = gr.State(0.0)
                    with gr.Column():
                        show_cam = gr.Checkbox(label="Show Camera", value=True)
                        mask_sky = gr.Checkbox(label="Filter Sky", value=False)
                        mask_black_bg = gr.Checkbox(label="Filter Black Background", value=False)
                        mask_white_bg = gr.Checkbox(label="Filter White Background", value=False)
                        show_heatmap = gr.Checkbox(label="Show Heat Map", value=False)
                        mark_change = gr.Checkbox(label="Mark Change Point Cloud", value=False)

        upload_inputs = [
            input_video1,
            input_images1,
            num_frames1,
            input_video2,
            input_images2,
            num_frames2,
            video_sample_fps,
        ]
        upload_outputs = [
            reconstruction_output,
            target_dir_output,
            image_gallery1,
            image_gallery2,
            log_output,
            change_visual_output,
        ]

        for comp in [input_video1, input_images1, num_frames1, input_video2, input_images2, num_frames2, video_sample_fps]:
            comp.change(fn=update_gallery_on_upload, inputs=upload_inputs, outputs=upload_outputs)

        submit_btn.click(fn=clear_model3d, inputs=[], outputs=[reconstruction_output]).then(
            fn=update_log,
            inputs=[],
            outputs=[log_output],
        ).then(
            fn=reconstruct,
            inputs=[
                input_video1,
                input_images1,
                num_frames1,
                input_video2,
                input_images2,
                num_frames2,
                video_sample_fps,
                conf_thres,
                mask_black_bg,
                mask_white_bg,
                show_cam,
                mask_sky,
                max_points_k,
                pointcloud_mode,
                change_probability_threshold,
                point_size,
                mark_change,
            ],
            outputs=[target_dir_output, reconstruction_output, log_output],
        ).then(
            fn=update_change_visualization,
            inputs=[target_dir_output, change_probability_threshold, show_heatmap],
            outputs=[change_visual_output],
        )

        pointcloud_viz_inputs = [
            target_dir_output,
            conf_thres,
            mask_black_bg,
            mask_white_bg,
            show_cam,
            mask_sky,
            max_points_k,
            pointcloud_mode,
            change_probability_threshold,
            point_size,
            mark_change,
        ]

        update_visual_btn.click(fn=update_visual_log, inputs=[], outputs=[log_output]).then(
            fn=update_visualization,
            inputs=pointcloud_viz_inputs,
            outputs=[reconstruction_output, log_output],
        )

        # Switching the point-cloud mode immediately rebuilds the cloud (cheap: reads the
        # cached predictions.npz, no re-inference), unlike the threshold slider below.
        pointcloud_mode.change(
            fn=update_visualization,
            inputs=pointcloud_viz_inputs,
            outputs=[reconstruction_output, log_output],
        )

        # The threshold slider only live-updates the change-mask panel; the point cloud only
        # rebuilds via "Update Visual" or a mode switch, to avoid rebuild lag while dragging.
        change_probability_threshold.change(
            fn=update_change_visualization,
            inputs=[target_dir_output, change_probability_threshold, show_heatmap],
            outputs=[change_visual_output],
        )

        show_heatmap.change(
            fn=update_change_visualization,
            inputs=[target_dir_output, change_probability_threshold, show_heatmap],
            outputs=[change_visual_output],
        )

        refresh_btn.click(
            fn=lambda: gr.update(choices=list_existing_scenes()),
            inputs=[],
            outputs=[existing_dropdown],
        )

        load_btn.click(fn=update_visual_log, inputs=[], outputs=[log_output]).then(
            fn=load_existing_scene,
            inputs=[
                existing_dropdown,
                conf_thres,
                mask_black_bg,
                mask_white_bg,
                show_cam,
                mask_sky,
                max_points_k,
                pointcloud_mode,
                change_probability_threshold,
                point_size,
                mark_change,
            ],
            outputs=[reconstruction_output, log_output, target_dir_output, image_gallery1, image_gallery2],
        ).then(
            fn=update_change_visualization,
            inputs=[target_dir_output, change_probability_threshold, show_heatmap],
            outputs=[change_visual_output],
        )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="VGGT-Omega Change Detection Gradio demo")
    parser.add_argument(
        "--checkpoint", required=True, help="Base VGGT-Omega checkpoint (e.g. vggt_omega_1b_256_text.pt)."
    )
    parser.add_argument(
        "--cd-checkpoint", required=True, help="Argos CD checkpoint (e.g. checkpoints/release/argos/foundation/model.pt)."
    )
    parser.add_argument(
        "--model-config",
        default=None,
        help=(
            "Optional path to a training/eval-style YAML with a 'model:' block "
            "describing the CD checkpoint's architecture, e.g. the train_config.yaml shipped "
            "next to it. Defaults to the plain CD head when omitted."
        ),
    )
    parser.add_argument("--image-resolution", type=int, default=256, help="Input image resolution. Default: 256.")
    parser.add_argument(
        "--enable-point-size-control",
        action="store_true",
        help=(
            "Render the point cloud as small cubes with a 'Point Size' slider instead of the "
            "default minimal dots. Off by default: the cube-mesh construction is heavier "
            "(8 vertices + 12 faces per point vs. 1) and untested at very high Max Points values."
        ),
    )
    parser.add_argument(
        "--save_depth",
        action="store_true",
        help=(
            "Save a per-frame colorized (viridis) depth visualization PNG "
            "(target_dir/depth/session{1,2}/frame_NNN.png) after each reconstruction."
        ),
    )
    parser.add_argument(
        "--save_mask",
        action="store_true",
        help=(
            "Save a per-frame binary change-mask PNG, thresholded at the Change Probability "
            "Threshold slider value (target_dir/mask/session{1,2}/frame_NNN.png), plus a "
            "matching RGB+mask overlay PNG (target_dir/overlay/session{1,2}/frame_NNN.png), "
            "after each reconstruction."
        ),
    )
    parser.add_argument(
        "--server-name",
        default="127.0.0.1",
        help="Address to bind; use 0.0.0.0 to serve the demo to other machines.",
    )
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Loading {args.checkpoint} + {args.cd_checkpoint}")
    model_config = load_model_config(args.model_config)
    model = load_model(args.checkpoint, args.cd_checkpoint, model_config=model_config)
    demo = build_ui(
        model,
        args.image_resolution,
        enable_point_size_control=args.enable_point_size_control,
        save_depth=args.save_depth,
        save_mask=args.save_mask,
    )
    demo.queue(max_size=20).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
