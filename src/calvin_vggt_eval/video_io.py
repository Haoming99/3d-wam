from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def save_rgb_png(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path)


def write_rgb_video(
    path: str | Path,
    frames: list[np.ndarray],
    fps: float = 30.0,
) -> Path:
    if not frames:
        raise ValueError("Cannot write an empty video")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    height, width = frames[0].shape[:2]
    candidates = [
        (path.with_suffix(".mp4"), "mp4v"),
        (path.with_suffix(".avi"), "MJPG"),
    ]
    for candidate, codec in candidates:
        writer = cv2.VideoWriter(
            str(candidate),
            cv2.VideoWriter_fourcc(*codec),
            float(fps),
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            continue
        try:
            for frame in frames:
                frame = np.asarray(frame, dtype=np.uint8)
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    raise RuntimeError("OpenCV could not initialize an MP4 or AVI video writer")


def make_dual_camera_frames(
    static_frames: list[np.ndarray],
    gripper_frames: list[np.ndarray],
) -> list[np.ndarray]:
    if len(static_frames) != len(gripper_frames):
        raise ValueError("Static and gripper videos must contain the same number of frames")
    result = []
    for static, gripper in zip(static_frames, gripper_frames, strict=True):
        height, width = static.shape[:2]
        gripper_resized = cv2.resize(gripper, (width, height), interpolation=cv2.INTER_NEAREST)
        canvas = np.concatenate([static, gripper_resized], axis=1)
        cv2.putText(canvas, "static", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "gripper",
            (width + 8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        result.append(canvas)
    return result


def read_rgb_video(path: str | Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return frames
