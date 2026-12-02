import argparse
import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("prepare_pianovam")

SPLIT_MAP = {
    "train": "train.csv",
    "valid": "val.csv",
    "test": "test.csv",
}


def parse_duration(raw_duration: Any) -> Optional[float]:
    if raw_duration is None or raw_duration == "":
        return None
    if isinstance(raw_duration, (int, float)):
        val = float(raw_duration)
        return val if val > 0 else None

    text = str(raw_duration).strip()
    # Fix non-standard fractional seconds in metadata.json (e.g. "00:08:13.653.000000")
    if "." in text:
        head, tail = text.split(".", 1)
        clean_tail = re.sub(r"\.+", "", tail)
        text = f"{head}.{clean_tail}" if clean_tail else head

    # Handle "... days HH:MM:SS"
    days = 0.0
    day_match = re.match(r"^(?:(\d+)\s+days?\s+)?(\d+):(\d+):(\d+(?:\.\d+)?)$", text)
    if day_match:
        if day_match.group(1):
            days = float(day_match.group(1))
        hours = float(day_match.group(2))
        minutes = float(day_match.group(3))
        seconds = float(day_match.group(4))
        total = days * 86400.0 + hours * 3600.0 + minutes * 60.0 + seconds
        return total if total > 0 else None

    try:
        val = float(text)
        return val if val > 0 else None
    except ValueError:
        return None


def _hand_to_xy(hand_data: Any, num_joints: int = 21) -> np.ndarray:
    """Convert a 'Left' or 'Right' entry (list of 21 [x, y, z] items or None) to [21, 2]."""
    out = np.full((num_joints, 2), np.nan, dtype=np.float32)
    if not isinstance(hand_data, (list, tuple)):
        return out

    for idx in range(min(num_joints, len(hand_data))):
        pt = hand_data[idx]
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out[idx, 0] = float(pt[0])
            out[idx, 1] = float(pt[1])
    return out


def _frame_to_joints(frame_obj: Any, joints_per_hand: int = 21) -> np.ndarray:
    """Convert {'Left': ..., 'Right': ...} frame dict to [42, 2]."""
    if not isinstance(frame_obj, dict):
        return np.full((joints_per_hand * 2, 2), np.nan, dtype=np.float32)

    left = _hand_to_xy(frame_obj.get("Left"), joints_per_hand)
    right = _hand_to_xy(frame_obj.get("Right"), joints_per_hand)
    return np.concatenate([left, right], axis=0)


def load_handskeleton_json(json_path: Path, joints_per_hand: int = 21) -> Optional[np.ndarray]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        logger.warning("Expected dict in %s, got %s", json_path, type(data))
        return None

    frame_keys = sorted(
        (k for k in data.keys() if k.isdigit()),
        key=int,
    )
    if not frame_keys:
        logger.warning("No numeric frame keys found in %s", json_path)
        return None

    frames = [_frame_to_joints(data[k], joints_per_hand) for k in frame_keys]
    return np.stack(frames, axis=0).astype(np.float32)


def resample_frames(arr: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """Resample along axis 0 from src_fps to dst_fps using linear interpolation."""
    if len(arr) == 0 or abs(src_fps - dst_fps) < 1e-6:
        return arr.astype(np.float32)

    orig_len = arr.shape[0]
    new_len = max(1, int(round(orig_len * (dst_fps / src_fps))))
    src_positions = np.linspace(0.0, orig_len - 1, num=new_len, dtype=np.float64)

    idx_low = np.floor(src_positions).astype(np.int64)
    idx_high = np.minimum(idx_low + 1, orig_len - 1)
    weights = (src_positions - idx_low).astype(np.float32)

    # Broadcast weights to trailing dimensions of arr
    expand_shape = (new_len,) + (1,) * (arr.ndim - 1)
    w = weights.reshape(expand_shape)

    low_vals = arr[idx_low]
    high_vals = arr[idx_high]

    # If either endpoint is NaN, choose non-NaN endpoint
    low_nan = np.isnan(low_vals)
    high_nan = np.isnan(high_vals)
    safe_low = np.where(low_nan, high_vals, low_vals)
    safe_high = np.where(high_nan, low_vals, high_vals)

    resampled = safe_low * (1.0 - w) + safe_high * w
    resampled = np.where(low_nan & high_nan, np.nan, resampled)
    return resampled.astype(np.float32)


def sanitize_pose(arr: np.ndarray, nan_fill: float = 0.0) -> np.ndarray:
    return np.nan_to_num(arr, nan=nan_fill, posinf=nan_fill, neginf=nan_fill).astype(np.float32)


def convert_pianovam(
    dataset_root: Path,
    out_csv_dir: Path,
    out_pose_dir: Path,
    src_fps: float = 60.0,
    dst_fps: float = 29.97,
    joints_per_hand: int = 21,
    min_duration: float = 0.0,
) -> None:
    metadata_path = dataset_root / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.json not found at {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata: Dict[str, Dict[str, Any]] = json.load(f)

    out_csv_dir.mkdir(parents=True, exist_ok=True)
    out_pose_dir.mkdir(parents=True, exist_ok=True)

    rows_by_split: Dict[str, List[Dict[str, Any]]] = {
        "train.csv": [],
        "val.csv": [],
        "test.csv": [],
    }
    converted_vids = set()

    for key, entry in metadata.items():
        raw_split = str(entry.get("split", "")).strip()
        if raw_split not in SPLIT_MAP:
            continue

        record_time = str(entry.get("record_time") or key).strip()
        duration = parse_duration(entry.get("duration"))
        if duration is None or duration < min_duration:
            logger.debug("Skipping %s due to invalid/short duration: %s", record_time, entry.get("duration"))
            continue

        midi_file = dataset_root / "MIDI" / f"{record_time}.mid"
        pose_json = dataset_root / "Handskeleton" / f"{record_time}.json"
        out_npy = out_pose_dir / f"{record_time}.npy"

        if not midi_file.is_file():
            logger.warning("Missing MIDI file for %s: %s", record_time, midi_file)
            continue

        if record_time not in converted_vids:
            if not pose_json.is_file():
                logger.warning("Missing Handskeleton JSON for %s: %s", record_time, pose_json)
                continue

            size_b = pose_json.stat().st_size
            size_mb = size_b / (1024 * 1024)
            logger.info("Processing %s (%.2f MB, %d bytes)", pose_json.name, size_mb, size_b)

            pose_arr = load_handskeleton_json(pose_json, joints_per_hand=joints_per_hand)
            if pose_arr is None:
                continue

            pose_arr = resample_frames(pose_arr, src_fps=src_fps, dst_fps=dst_fps)
            pose_arr = sanitize_pose(pose_arr, nan_fill=0.0)

            # T = pose_arr.shape[0]
            # pose_arr = pose_arr.reshape(T, 2, joints_per_hand, 2)
            # pose_arr = np.transpose(pose_arr, (0, 3, 2, 1)).astype(np.float32)  # [T, C=2, V=21, M=2]
            pose_arr = np.transpose(pose_arr, (0, 2, 1))
            pose_arr = pose_arr[..., np.newaxis].astype(np.float32)

            np.save(out_npy, pose_arr)
            converted_vids.add(record_time)

        csv_name = SPLIT_MAP[raw_split]
        rows_by_split[csv_name].append(
            {
                "vid": record_time,
                "start_time": 0.0,
                "duration": duration,
                "composer": entry.get("composer", ""),
                "piece": entry.get("piece", ""),
            }
        )

    fieldnames = ["vid", "start_time", "duration", "composer", "piece"]
    for csv_name, rows in rows_by_split.items():
        csv_path = out_csv_dir / csv_name
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Wrote %d rows to %s", len(rows), csv_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PianoVAM CSV splits and pose .npy files.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root directory of PianoVAM dataset")
    parser.add_argument("--out-csv-dir", type=Path, default=Path("resources/pianovam"), help="Output folder for train/val/test CSVs")
    parser.add_argument("--out-pose-dir", type=Path, default=Path("data/pianovam/pose"), help="Output folder for .npy pose files")
    parser.add_argument("--src-fps", type=float, default=60.0, help="Source FPS of PianoVAM videos")
    parser.add_argument("--dst-fps", type=float, default=29.97, help="Target FPS")
    parser.add_argument("--joints-per-hand", type=int, default=21, help="Number of joints per hand")
    parser.add_argument("--min-duration", type=float, default=0.0, help="Optional minimum recording duration in seconds")
    args = parser.parse_args()

    convert_pianovam(
        dataset_root=args.dataset_root,
        out_csv_dir=args.out_csv_dir,
        out_pose_dir=args.out_pose_dir,
        src_fps=args.src_fps,
        dst_fps=args.dst_fps,
        joints_per_hand=args.joints_per_hand,
        min_duration=args.min_duration,
    )


if __name__ == "__main__":
    main()