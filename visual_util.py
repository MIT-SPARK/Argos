# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Visualization helpers for the demos: GLB scene export and change-visualization HTML."""

import base64
import io
import os

import cv2
import numpy as np
import requests
import trimesh
from matplotlib import colormaps
from scipy.spatial.transform import Rotation
from PIL import Image


# Cube half-size = point_size * scene_scale * _BASE_POINT_FRACTION, consistent with how camera
# cones already scale off scene_scale (see integrate_camera_into_scene's cam_width/cam_height).
_BASE_POINT_FRACTION = 0.0015

# 8 corners of a unit cube, scaled by half_size per point.
_CUBE_CORNER_OFFSETS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float32,
)

# 12 triangles (2 per face) for a cube built from _CUBE_CORNER_OFFSETS' vertex order.
_CUBE_FACE_TEMPLATE = np.array(
    [
        [0, 1, 2], [0, 2, 3],  # -z
        [4, 6, 5], [4, 7, 6],  # +z
        [0, 4, 5], [0, 5, 1],  # -y
        [3, 2, 6], [3, 6, 7],  # +y
        [0, 3, 7], [0, 7, 4],  # -x
        [1, 5, 6], [1, 6, 2],  # +x
    ],
    dtype=np.int64,
)


def _points_to_cubes(vertices: np.ndarray, colors: np.ndarray, half_size: float) -> trimesh.Trimesh:
    """Build one small cube mesh per point, vectorized (no per-point Python loop).

    Renders points as visible cubes instead of trimesh.PointCloud's uncontrollable-size dots.
    """
    n = len(vertices)
    offsets = half_size * _CUBE_CORNER_OFFSETS

    cube_vertices = (vertices[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    face_offsets = (np.arange(n, dtype=np.int64) * 8)[:, None, None]
    cube_faces = (_CUBE_FACE_TEMPLATE[None, :, :] + face_offsets).reshape(-1, 3)
    cube_colors = np.repeat(colors, 8, axis=0)

    return trimesh.Trimesh(vertices=cube_vertices, faces=cube_faces, vertex_colors=cube_colors, process=False)


def predictions_to_glb(
    predictions: dict,
    conf_thres: float = 20.0,
    mask_black_bg: bool = False,
    mask_white_bg: bool = False,
    show_cam: bool = True,
    mask_sky: bool = False,
    target_dir: str | None = None,
    max_points: int = 300000,
    filter_depth_edges: bool = True,
    depth_edge_rtol: float = 0.03,
    frame_indices: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
    alignment_extrinsics: np.ndarray | None = None,
    point_size: float = 0.0,
    change_mask: np.ndarray | None = None,
    change_overlay_alpha: float = 0.6,
) -> trimesh.Scene:
    """Convert VGGT-Omega camera/depth predictions to a GLB scene.

    Args:
        frame_indices: Subset of frames to include (e.g. one session).
        exclude_mask: (N, H, W) bool; True pixels are dropped regardless of confidence.
        alignment_extrinsics: 4x4 extrinsics to anchor alignment, so subsets share one frame.
        point_size: If > 0, draw points as small cubes of this relative size (default: dots).
        change_mask: (N, H, W) bool over all frames; True points are blended toward red.
    """
    if not isinstance(predictions, dict):
        raise ValueError("predictions must be a dictionary")

    conf_thres = max(2.0, float(conf_thres))

    points = predictions["world_points_from_depth"]
    conf = predictions["depth_conf"]
    if filter_depth_edges and "depth" in predictions:
        conf = conf.copy()
        conf[depth_edge(predictions["depth"][..., 0], rtol=depth_edge_rtol)] = 0.0
    images = predictions["images"]
    camera_matrices = predictions["extrinsic"]

    if mask_sky and target_dir is not None:
        conf = apply_sky_mask(conf, target_dir)

    if frame_indices is not None:
        points = points[frame_indices]
        conf = conf[frame_indices]
        images = images[frame_indices]
        camera_matrices_display = camera_matrices[frame_indices]
    else:
        camera_matrices_display = camera_matrices

    vertices = points.reshape(-1, 3)
    colors = _images_to_rgb(images).reshape(-1, 3)
    colors = (colors * 255).clip(0, 255).astype(np.uint8)
    conf = conf.reshape(-1)

    if change_mask is not None:
        changed = (change_mask[frame_indices] if frame_indices is not None else change_mask).reshape(-1)
        red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
        blended = (1.0 - change_overlay_alpha) * colors[changed].astype(np.float32) + change_overlay_alpha * red
        colors[changed] = blended.clip(0, 255).astype(np.uint8)

    mask = np.isfinite(vertices).all(axis=1) & np.isfinite(conf)
    if exclude_mask is not None:
        exclude = exclude_mask[frame_indices] if frame_indices is not None else exclude_mask
        mask &= ~exclude.reshape(-1)
    if conf_thres > 0 and np.any(mask):
        conf_threshold = np.percentile(conf[mask], conf_thres)
        mask &= conf >= conf_threshold
    mask &= conf > 1e-5

    if mask_black_bg:
        mask &= colors.sum(axis=1) >= 16
    if mask_white_bg:
        mask &= ~((colors[:, 0] > 240) & (colors[:, 1] > 240) & (colors[:, 2] > 240))

    vertices = vertices[mask]
    colors = colors[mask]
    vertices, colors = _limit_points(vertices, colors, max_points)

    if vertices.size == 0:
        vertices = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        colors = np.array([[255, 255, 255]], dtype=np.uint8)
        scene_scale = 1.0
    else:
        lower = np.percentile(vertices, 5, axis=0)
        upper = np.percentile(vertices, 95, axis=0)
        scene_scale = float(np.linalg.norm(upper - lower))
        if scene_scale <= 0:
            scene_scale = 1.0

    scene = trimesh.Scene()
    if point_size > 0:
        scene.add_geometry(_points_to_cubes(vertices, colors, half_size=point_size * scene_scale * _BASE_POINT_FRACTION))
    else:
        scene.add_geometry(trimesh.PointCloud(vertices=vertices, colors=colors))

    extrinsics = np.zeros((len(camera_matrices_display), 4, 4), dtype=np.float64)
    extrinsics[:, :3, :4] = camera_matrices_display
    extrinsics[:, 3, 3] = 1.0

    if show_cam:
        colormap = colormaps.get_cmap("gist_rainbow")
        for i, world_to_camera in enumerate(extrinsics):
            camera_to_world = np.linalg.inv(world_to_camera)
            rgba = colormap(i / max(len(extrinsics), 1))
            color = tuple(int(255 * x) for x in rgba[:3])
            integrate_camera_into_scene(scene, camera_to_world, color, scene_scale)

    align_source = alignment_extrinsics if alignment_extrinsics is not None else extrinsics
    return apply_scene_alignment(scene, align_source)


def build_full_extrinsics_4x4(camera_matrices: np.ndarray) -> np.ndarray:
    """Pad (N,3,4) extrinsics to (N,4,4), for use as a shared alignment anchor."""
    extrinsics = np.zeros((len(camera_matrices), 4, 4), dtype=np.float64)
    extrinsics[:, :3, :4] = camera_matrices
    extrinsics[:, 3, 3] = 1.0
    return extrinsics


def select_pointcloud_mode(
    predictions: dict,
    mode: str,
    num_session_a: int,
    change_probability_threshold: float = 0.5,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute (frame_indices, exclude_mask) for a change-aware point-cloud mode.

    mode is one of: "joint", "session1", "session2", "timestamp1", "timestamp2".
    """
    depth_conf = predictions["depth_conf"]
    num_frames = depth_conf.shape[0]

    if mode == "joint":
        return None, None
    if mode == "session1":
        return np.arange(0, num_session_a), None
    if mode == "session2":
        return np.arange(num_session_a, num_frames), None

    change_prob = predictions["change_prob"]
    if change_prob.shape != depth_conf.shape:
        raise ValueError(
            f"change_prob shape {change_prob.shape} does not match depth_conf shape {depth_conf.shape}"
        )
    threshold = float(change_probability_threshold)

    exclude = np.zeros_like(change_prob, dtype=bool)
    if mode == "timestamp1":
        # Faithful reconstruction of time 1: remove objects that only exist in session 2.
        exclude[num_session_a:] = change_prob[num_session_a:] > threshold
    elif mode == "timestamp2":
        # Faithful reconstruction of time 2: remove objects that only existed in session 1.
        exclude[:num_session_a] = change_prob[:num_session_a] > threshold
    else:
        raise ValueError(f"Unknown point-cloud mode: {mode}")

    return None, exclude


def _images_to_rgb(images: np.ndarray) -> np.ndarray:
    if images.ndim == 4 and images.shape[1] == 3:
        return np.transpose(images, (0, 2, 3, 1))
    return images


def render_change_visualization_html(
    predictions: dict,
    target_dir: str,
    change_probability_threshold: float = 0.5,
    show_heatmap: bool = False,
    overlay_alpha: float = 0.5,
) -> str:
    """Render session-wise change overlays, masks, and optional heatmaps as HTML."""
    if not isinstance(predictions, dict):
        raise ValueError("predictions must be a dictionary")

    images = _images_to_rgb(np.asarray(predictions["images"]))
    change_prob = np.asarray(predictions["change_prob"])
    if change_prob.ndim == 4 and change_prob.shape[0] == 1:
        change_prob = change_prob[0]
    if images.ndim == 5 and images.shape[0] == 1:
        images = images[0]
    if images.ndim != 4:
        raise ValueError(f"Unsupported images shape: {images.shape}")
    if change_prob.ndim != 3:
        raise ValueError(f"Unsupported change_prob shape: {change_prob.shape}")

    session1_paths = sorted(os.listdir(os.path.join(target_dir, "images", "session1")))
    session2_paths = sorted(os.listdir(os.path.join(target_dir, "images", "session2")))
    session_sizes = [len(session1_paths), len(session2_paths)]
    session_names = ["Session 1", "Session 2"]

    if sum(session_sizes) != images.shape[0]:
        raise ValueError(
            "Prediction frame count does not match the number of uploaded session frames."
        )

    threshold = float(change_probability_threshold)
    threshold = min(max(threshold, 0.0), 1.0)

    def to_uint8_rgb(array: np.ndarray) -> np.ndarray:
        array = np.asarray(array)
        if array.dtype == np.uint8:
            if array.ndim == 2:
                return np.repeat(array[..., None], 3, axis=2)
            return array
        array = array.astype(np.float32)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        if array.max(initial=0.0) <= 1.0:
            array = array * 255.0
        return np.clip(array, 0, 255).astype(np.uint8)

    def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
        gray = (mask.astype(np.uint8) * 255)
        return np.repeat(gray[..., None], 3, axis=2)

    def prob_to_rgb(prob: np.ndarray) -> np.ndarray:
        rgba = colormaps.get_cmap("magma")(np.clip(prob, 0.0, 1.0))
        return (rgba[..., :3] * 255).astype(np.uint8)

    def overlay_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        rgb = rgb.astype(np.float32)
        tint = np.array([255.0, 0.0, 0.0], dtype=np.float32)
        out = rgb.copy()
        out[mask] = (1.0 - overlay_alpha) * rgb[mask] + overlay_alpha * tint
        return np.clip(out, 0, 255).astype(np.uint8)

    def encode_image(array: np.ndarray) -> str:
        image = Image.fromarray(array)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def build_frame_card(rgb: np.ndarray, prob: np.ndarray) -> str:
        rgb_uint8 = to_uint8_rgb(rgb)
        mask = prob > threshold

        overlay = overlay_mask(rgb_uint8, mask)
        mask_rgb = mask_to_rgb(mask)
        heatmap_rgb = prob_to_rgb(prob) if show_heatmap else None

        parts = [
            f'<img class="cd-frame-image" src="{encode_image(overlay)}" alt="change overlay" />',
            f'<img class="cd-frame-image" src="{encode_image(mask_rgb)}" alt="binary mask" />',
        ]
        if heatmap_rgb is not None:
            parts.append(f'<img class="cd-frame-image" src="{encode_image(heatmap_rgb)}" alt="change heatmap" />')

        return f"""
        <div class=\"cd-frame-card\">
          <div class=\"cd-frame-stack\">{''.join(parts)}</div>
        </div>
        """

    def build_session_section(session_index: int, start: int, length: int) -> str:
        session_images = images[start : start + length]
        session_probs = change_prob[start : start + length]
        label = session_names[session_index]
        subtitle = f"{length} frame(s) · threshold={threshold:.2f}"
        if show_heatmap:
            subtitle += " · heat map on"
        cards_html = ''.join(build_frame_card(rgb, prob) for rgb, prob in zip(session_images, session_probs))
        return f"""
        <section class=\"cd-session\">
          <div class=\"cd-session-title\">{label}</div>
          <div class=\"cd-session-subtitle\">{subtitle}</div>
          <div class=\"cd-scroll\">
            <div class=\"cd-session-row\">{cards_html}</div>
          </div>
        </section>
        """

    session_html = []
    offset = 0
    for session_index, session_length in enumerate(session_sizes):
        session_html.append(build_session_section(session_index, offset, session_length))
        offset += session_length

    return f"""
    <div class=\"cd-viz-root\">
      <style>
        .cd-viz-root {{
          display: flex;
          flex-direction: column;
          gap: 1rem;
          width: 100%;
        }}
        .cd-session {{
          border: 1px solid rgba(255, 255, 255, 0.08);
          border-radius: 12px;
          padding: 0.75rem 0.9rem 1rem;
          background: rgba(255, 255, 255, 0.02);
        }}
        .cd-session-title {{
          font-weight: 700;
          font-size: 1.05rem;
          margin-bottom: 0.25rem;
        }}
        .cd-session-subtitle {{
          opacity: 0.75;
          font-size: 0.9rem;
          margin-bottom: 0.6rem;
        }}
        .cd-scroll {{
          overflow-x: auto;
          overflow-y: visible;
                    padding-bottom: 0.25rem;
        }}
                .cd-session-row {{
                    display: flex;
                    flex-direction: row;
                    gap: 14px;
                    align-items: flex-start;
                    width: max-content;
                    padding-right: 4px;
                }}
                .cd-frame-card {{
                    flex: 0 0 auto;
                    width: 260px;
                    max-width: 260px;
                }}
                .cd-frame-stack {{
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                    gap: 8px;
                }}
                .cd-frame-image {{
                    display: block;
                    width: auto;
                    max-width: 100%;
                    height: auto;
                    max-height: 240px;
                    margin: 0 auto;
                    object-fit: contain;
                    border-radius: 8px;
        }}
      </style>
      {''.join(session_html)}
    </div>
    """


def _limit_points(vertices: np.ndarray, colors: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or len(vertices) <= max_points:
        return vertices, colors
    indices = np.linspace(0, len(vertices) - 1, max_points).astype(np.int64)
    return vertices[indices], colors[indices]


def depth_edge(depth: np.ndarray, rtol: float = 0.03, kernel_size: int = 3) -> np.ndarray:
    depth = np.asarray(depth)
    original_shape = depth.shape
    depth = depth.reshape(-1, *original_shape[-2:])

    pad = kernel_size // 2
    padded = np.pad(depth, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    depth_max = np.full_like(depth, -np.inf)
    depth_min = np.full_like(depth, np.inf)

    for y in range(kernel_size):
        for x in range(kernel_size):
            window = padded[:, y : y + depth.shape[-2], x : x + depth.shape[-1]]
            depth_max = np.maximum(depth_max, window)
            depth_min = np.minimum(depth_min, window)

    relative_jump = (depth_max - depth_min) / np.maximum(np.abs(depth), 1e-6)
    return (relative_jump > rtol).reshape(original_shape)


def integrate_camera_into_scene(scene: trimesh.Scene, transform: np.ndarray, face_colors: tuple, scene_scale: float):
    cam_width = scene_scale * 0.05
    cam_height = scene_scale * 0.1

    rot_45_degree = np.eye(4)
    rot_45_degree[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    rot_45_degree[2, 3] = -cam_height

    complete_transform = transform @ get_opengl_conversion_matrix() @ rot_45_degree
    camera_cone_shape = trimesh.creation.cone(cam_width, cam_height, sections=4)

    slight_rotation = np.eye(4)
    slight_rotation[:3, :3] = Rotation.from_euler("z", 2, degrees=True).as_matrix()

    vertices = np.concatenate(
        [
            camera_cone_shape.vertices,
            0.95 * camera_cone_shape.vertices,
            transform_points(slight_rotation, camera_cone_shape.vertices),
        ]
    )
    vertices = transform_points(complete_transform, vertices)

    camera_mesh = trimesh.Trimesh(vertices=vertices, faces=compute_camera_faces(camera_cone_shape))
    camera_mesh.visual.face_colors[:, :3] = face_colors
    scene.add_geometry(camera_mesh)


def apply_scene_alignment(scene: trimesh.Scene, extrinsics: np.ndarray) -> trimesh.Scene:
    opengl_conversion_matrix = get_opengl_conversion_matrix()
    scene.apply_transform(np.linalg.inv(extrinsics[0]) @ opengl_conversion_matrix)
    return scene


def get_opengl_conversion_matrix() -> np.ndarray:
    matrix = np.identity(4)
    matrix[1, 1] = -1
    matrix[2, 2] = -1
    return matrix


def transform_points(transformation: np.ndarray, points: np.ndarray, dim: int | None = None) -> np.ndarray:
    points = np.asarray(points)
    initial_shape = points.shape[:-1]
    dim = dim or points.shape[-1]
    transformation = transformation.swapaxes(-1, -2)
    points = points @ transformation[..., :-1, :] + transformation[..., -1:, :]
    return points[..., :dim].reshape(*initial_shape, dim)


def compute_camera_faces(cone_shape: trimesh.Trimesh) -> np.ndarray:
    faces = []
    num_vertices = len(cone_shape.vertices)

    for face in cone_shape.faces:
        if 0 in face:
            continue
        v1, v2, v3 = face
        v1_offset, v2_offset, v3_offset = face + num_vertices
        v1_offset_2, v2_offset_2, v3_offset_2 = face + 2 * num_vertices

        faces.extend(
            [
                (v1, v2, v2_offset),
                (v1, v1_offset, v3),
                (v3_offset, v2, v3),
                (v1, v2, v2_offset_2),
                (v1, v1_offset_2, v3),
                (v3_offset_2, v2, v3),
            ]
        )

    faces += [(v3, v2, v1) for v1, v2, v3 in faces]
    return np.array(faces)


def apply_sky_mask(conf: np.ndarray, target_dir: str) -> np.ndarray:
    image_dir = os.path.join(target_dir, "images")
    # Frames are in images/ (single session) or images/session1/ + images/session2/ (change
    # detection demo); either way, order them as the predictions are: session 1 first.
    image_names = []
    for entry in sorted(os.listdir(image_dir)):
        sub = os.path.join(image_dir, entry)
        if os.path.isdir(sub):
            image_names += [os.path.join(entry, name) for name in sorted(os.listdir(sub))]
        else:
            image_names.append(entry)
    height, width = conf.shape[-2:]
    masks = []
    skyseg_session = None

    for image_name in image_names:
        image_path = os.path.join(image_dir, image_name)
        mask_path = os.path.join(target_dir, "sky_masks", image_name)
        if os.path.exists(mask_path):
            sky_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            if not os.path.exists("skyseg.onnx"):
                download_file_from_url(
                    "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx",
                    "skyseg.onnx",
                )
            if skyseg_session is None:
                import onnxruntime

                skyseg_session = onnxruntime.InferenceSession("skyseg.onnx")
            sky_mask = segment_sky(image_path, skyseg_session, mask_path)

        if sky_mask.shape != (height, width):
            sky_mask = cv2.resize(sky_mask, (width, height))
        masks.append(sky_mask)

    return conf * (np.array(masks) > 0.1).astype(np.float32)


def segment_sky(image_path: str, onnx_session, mask_filename: str) -> np.ndarray:
    image = cv2.imread(image_path)
    result_map = run_skyseg(onnx_session, [320, 320], image)
    result_map = cv2.resize(result_map, (image.shape[1], image.shape[0]))

    output_mask = np.zeros_like(result_map)
    output_mask[result_map < 32] = 255

    os.makedirs(os.path.dirname(mask_filename), exist_ok=True)
    cv2.imwrite(mask_filename, output_mask)
    return output_mask


def run_skyseg(onnx_session, input_size: list[int], image: np.ndarray) -> np.ndarray:
    image = cv2.resize(image, dsize=(input_size[0], input_size[1]))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.array(image, dtype=np.float32)
    image = (image / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    image = image.transpose(2, 0, 1)
    image = image.reshape(-1, 3, input_size[0], input_size[1]).astype("float32")

    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name
    result = onnx_session.run([output_name], {input_name: image})
    result = np.array(result).squeeze()
    result_min = np.min(result)
    result_max = np.max(result)
    if result_max > result_min:
        result = (result - result_min) / (result_max - result_min)
    else:
        result = np.zeros_like(result)
    return (result * 255).astype("uint8")


def download_file_from_url(url: str, filename: str) -> None:
    tmp_filename = f"{filename}.tmp"
    response = requests.get(url, stream=True)
    response.raise_for_status()

    with open(tmp_filename, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    os.replace(tmp_filename, filename)
