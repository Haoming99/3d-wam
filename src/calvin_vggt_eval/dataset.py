from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np


@dataclass(frozen=True)
class CalvinClip:
    split: str
    annotation_index: int
    start_frame: int
    end_frame: int
    frame_ids: tuple[int, ...]
    task: str
    instruction: str

    @property
    def clip_id(self) -> str:
        return f"{self.split}_ann_{self.annotation_index:06d}"

    def to_dict(self) -> dict:
        result = asdict(self)
        result["clip_id"] = self.clip_id
        result["frame_ids"] = list(self.frame_ids)
        return result


def episode_path(split_root: Path, frame_id: int) -> Path:
    return split_root / f"episode_{frame_id:07d}.npz"


def load_language_clips(
    dataset_root: str | Path,
    split: str = "validation",
    frame_stride: int = 1,
    max_frames: int | None = 65,
) -> list[CalvinClip]:
    dataset_root = Path(dataset_root)
    split_root = dataset_root / split
    annotation_path = split_root / "lang_annotations" / "auto_lang_ann.npy"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"CALVIN language annotations not found: {annotation_path}")
    if frame_stride <= 0:
        raise ValueError("frame_stride must be positive")

    annotations = np.load(annotation_path, allow_pickle=True).item()
    ranges = annotations["info"]["indx"]
    tasks = annotations["language"]["task"]
    instructions = annotations["language"]["ann"]

    clips: list[CalvinClip] = []
    for annotation_index, ((start, end), task, instruction) in enumerate(
        zip(ranges, tasks, instructions, strict=True)
    ):
        frame_ids = list(range(int(start), int(end) + 1, frame_stride))
        if max_frames is not None and max_frames > 0 and len(frame_ids) > max_frames:
            positions = np.linspace(0, len(frame_ids) - 1, max_frames)
            frame_ids = [frame_ids[int(round(position))] for position in positions]
            frame_ids = list(dict.fromkeys(frame_ids))
        clips.append(
            CalvinClip(
                split=split,
                annotation_index=annotation_index,
                start_frame=int(start),
                end_frame=int(end),
                frame_ids=tuple(frame_ids),
                task=str(task),
                instruction=str(instruction),
            )
        )
    return clips


def select_clips(
    clips: list[CalvinClip],
    num_clips: int = -1,
    start_clip: int = 0,
    clip_indices: Iterable[int] | None = None,
    tasks: set[str] | None = None,
) -> list[CalvinClip]:
    if clip_indices is not None:
        requested = set(int(index) for index in clip_indices)
        selected = [clip for clip in clips if clip.annotation_index in requested]
        missing = requested - {clip.annotation_index for clip in selected}
        if missing:
            raise IndexError(f"Unknown annotation indices: {sorted(missing)}")
    else:
        selected = clips

    if tasks:
        selected = [clip for clip in selected if clip.task in tasks]

    selected = selected[start_clip:]
    if num_clips >= 0:
        selected = selected[:num_clips]
    return selected


def load_frame(split_root: str | Path, frame_id: int, keys: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    split_root = Path(split_root)
    path = episode_path(split_root, frame_id)
    if not path.is_file():
        raise FileNotFoundError(f"CALVIN frame not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        selected_keys = data.files if keys is None else keys
        return {key: np.asarray(data[key]) for key in selected_keys}


def iter_clip_frames(
    split_root: str | Path,
    clip: CalvinClip,
    keys: Iterable[str],
) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
    for frame_id in clip.frame_ids:
        yield frame_id, load_frame(split_root, frame_id, keys)


def read_manifest(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def parse_int_list(value: str | None) -> list[int] | None:
    if value is None or value.strip() == "":
        return None
    result: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if "-" in token:
            start, end = token.split("-", 1)
            result.extend(range(int(start), int(end) + 1))
        else:
            result.append(int(token))
    return result


def parse_string_set(value: str | None) -> set[str] | None:
    if value is None or value.strip() == "":
        return None
    return {token.strip() for token in value.split(",") if token.strip()}
