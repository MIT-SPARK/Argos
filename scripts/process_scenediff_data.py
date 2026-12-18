"""Process SceneDiff-format scenes: extract 30 fps RGB frames and merged per-frame change masks.

Masks are decoded from ``segments.pkl`` (whose frame indices already use the 30 fps numbering).
"""
import os
import pickle
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm
import argparse

DATA_ROOT = "Data/scenediff_data/scenediff_benchmark/data"


def get_frame_count(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return {"total_frames": total_frames, "fps": fps}


def process_video_to_frames(video_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        'ffmpeg',
        '-loglevel', 'quiet',
        '-i', video_path,
        '-q:v', '2',
        '-r', '30',
        '-start_number', '0',
        os.path.join(output_dir, '%05d.jpg')
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError as e:
        tqdm.write(f"Error processing video: {e}")
        return False


def get_target_hw_from_gt(gt, max_length=None):
    candidate_sizes = []
    for video_key in ['video1_objects', 'video2_objects']:
        video_objects = gt.get(video_key, {})
        for _, frames in video_objects.items():
            for _, frame_meta in frames.items():
                size = frame_meta.get('size', None)
                if size is not None and len(size) >= 2:
                    h, w = int(size[0]), int(size[1])  # GT stores size as (H, W)
                    if w > 0 and h > 0:
                        candidate_sizes.append((w, h))
                    break
            if candidate_sizes:
                break

    if not candidate_sizes:
        return None

    src_w, src_h = max(candidate_sizes, key=lambda x: x[0] * x[1])
    if max_length is None:
        return src_h, src_w
    scale = float(max_length) / float(max(src_w, src_h))
    target_w = max(1, int(round(src_w * scale)))
    target_h = max(1, int(round(src_h * scale)))
    return target_h, target_w


def decode_and_resize_mask(mask_rle, H, W):
    gt_mask = torch.tensor(mask_utils.decode(mask_rle))
    gt_mask = F.interpolate(
        gt_mask.unsqueeze(0).unsqueeze(0).float(),
        size=(H, W), mode='nearest'
    ).squeeze(0).squeeze(0) > 0.5
    return gt_mask


def object_track_keys(video_objects, obj_k, merge_views):
    """Keys of ``video_objects`` holding masks for object ``obj_k``.

    The annotator (scenediff_annotator) stores each annotated view of an object as its
    own track, keyed ``original_obj_idx + view_idx * 100``. ``view_idx`` is never reused,
    so view 0 can be absent. With ``merge_views`` every view of the object is returned;
    otherwise only the plain ``obj_k`` key (view 0), the SceneDiff benchmark convention.
    """
    if merge_views:
        return [key for key in video_objects if int(key) % 100 == obj_k]
    return [obj_k] if obj_k in video_objects else []


def extract_ground_truth_masks(gt_data, H, W, resample_rate, merge_views=False):
    """Merge per-object masks into one binary change mask per frame, per video."""
    gt_video_1_objects = gt_data['video1_objects']
    gt_video_2_objects = gt_data['video2_objects']
    gt_meta = gt_data.get('objects', {})

    gt_video_1_masks = {}
    gt_video_2_masks = {}

    for object_info in gt_meta:
        obj_k = object_info['original_obj_idx']
        in_video1 = object_info.get('in_video1', False)
        in_video2 = object_info.get('in_video2', False)

        if in_video1:
            for track_key in object_track_keys(gt_video_1_objects, obj_k, merge_views):
                for frame_index, mask in gt_video_1_objects[track_key].items():
                    frame_index = int(frame_index)
                    if frame_index % resample_rate == 0:
                        actual_frame_index = int(frame_index // resample_rate)
                        gt_mask = decode_and_resize_mask(mask, H, W)
                        gt_video_1_masks.setdefault(actual_frame_index, torch.zeros((H, W), dtype=torch.bool))
                        gt_video_1_masks[actual_frame_index] |= gt_mask

        if in_video2:
            for track_key in object_track_keys(gt_video_2_objects, obj_k, merge_views):
                for frame_index, mask in gt_video_2_objects[track_key].items():
                    frame_index = int(frame_index)
                    if frame_index % resample_rate == 0:
                        actual_frame_index = int(frame_index // resample_rate)
                        gt_mask = decode_and_resize_mask(mask, H, W)
                        gt_video_2_masks.setdefault(actual_frame_index, torch.zeros((H, W), dtype=torch.bool))
                        gt_video_2_masks[actual_frame_index] |= gt_mask

    return gt_video_1_masks, gt_video_2_masks


def save_mask_frames(gt_masks, output_dir, total_num_frames, H, W):
    os.makedirs(output_dir, exist_ok=True)
    for frame_idx in range(total_num_frames):
        if frame_idx in gt_masks:
            mask = gt_masks[frame_idx].numpy().astype('uint8') * 255
        else:
            mask = np.zeros((H, W), dtype='uint8')
        mask_image = Image.fromarray(mask)
        mask_image.save(os.path.join(output_dir, f"{frame_idx:05d}.png"))


def expected_frame_count(video_path):
    info = get_frame_count(str(video_path))
    if info is None or not info["fps"]:
        return None
    return round(info["total_frames"] / info["fps"] * 30)


def is_video_complete(video_path, frame_dir):
    expected = expected_frame_count(video_path)
    if expected is None:
        return False
    existing = len(list(frame_dir.glob("*.jpg"))) if frame_dir.exists() else 0
    return existing == expected


def find_video_path(scene_dir: Path, video_idx: int) -> Path:
    for ext in (".MOV", ".mov", ".mp4"):
        candidate = scene_dir / f"original_video{video_idx}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing original_video{video_idx}.MOV/.mov/.mp4 in {scene_dir}")


def process_scene(scene_dir: Path, merge_views: bool = False, overwrite_masks: bool = False):
    gt_pkl_path = scene_dir / "segments.pkl"
    if not gt_pkl_path.exists():
        raise FileNotFoundError(f"Missing segments.pkl in {scene_dir}")

    with open(gt_pkl_path, "rb") as f:
        gt_data = pickle.load(f)

    target_hw = get_target_hw_from_gt(gt_data)
    if target_hw is None:
        cap = cv2.VideoCapture(str(find_video_path(scene_dir, 1)))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    else:
        H, W = target_hw

    gt_v1_masks = None
    gt_v2_masks = None

    for video_idx in (1, 2):
        video_path = find_video_path(scene_dir, video_idx)
        frame_dir = scene_dir / f"original_video{video_idx}"
        mask_dir = scene_dir / f"original_video{video_idx}_masks"

        if not is_video_complete(video_path, frame_dir):
            process_video_to_frames(str(video_path), str(frame_dir))

        num_rgb_frames = len(list(frame_dir.glob("*.jpg")))

        existing_masks = len(list(mask_dir.glob("*.png"))) if mask_dir.exists() else 0
        if overwrite_masks or existing_masks != num_rgb_frames:
            if gt_v1_masks is None and gt_v2_masks is None:
                gt_v1_masks, gt_v2_masks = extract_ground_truth_masks(
                    gt_data, H, W, resample_rate=1, merge_views=merge_views
                )
            gt_masks = gt_v1_masks if video_idx == 1 else gt_v2_masks
            save_mask_frames(gt_masks, str(mask_dir), total_num_frames=num_rgb_frames, H=H, W=W)

def _parse_args():
    parser = argparse.ArgumentParser(description="Process SceneDiff dataset to extract frames and masks.")
    parser.add_argument(
        "--data_root",
        type=str,
        default=DATA_ROOT,
        help="Root directory of the SceneDiff dataset."
    )
    parser.add_argument(
        "--merge_views",
        action="store_true",
        help="Union every annotated view of each object (keys original_obj_idx + view_idx * 100). "
             "Required for data labeled with scenediff_annotator, e.g. ArgosCDReal."
    )
    parser.add_argument(
        "--overwrite_masks",
        action="store_true",
        help="Rewrite mask PNGs even when their count already matches the RGB frames."
    )
    return parser.parse_args()

def main():
    args = _parse_args()
    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root {data_root} does not exist.")
    scene_dirs = sorted(p for p in Path(data_root).iterdir() if p.is_dir())
    failed = []
    for i, scene_dir in enumerate(tqdm(scene_dirs)):
        tqdm.write(f"[{i + 1}/{len(scene_dirs)}] Processing {scene_dir.name} ...")
        try:
            process_scene(scene_dir, merge_views=args.merge_views, overwrite_masks=args.overwrite_masks)
        except Exception as e:
            tqdm.write(f"[FAILED] {scene_dir.name}: {e}")
            failed.append(scene_dir.name)

    tqdm.write(f"Done. {len(scene_dirs) - len(failed)}/{len(scene_dirs)} succeeded.")
    if failed:
        tqdm.write(f"Failed scenes: {failed}")


if __name__ == "__main__":
    main()
