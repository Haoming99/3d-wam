from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from .dataset import (
    iter_clip_frames,
    load_language_clips,
    parse_int_list,
    parse_string_set,
    select_clips,
)
from .video_io import make_dual_camera_frames, save_rgb_png, write_rgb_video


def build_clip(
    dataset_root: Path,
    output_root: Path,
    clip,
    fps: float,
    overwrite: bool,
) -> dict:
    split_root = dataset_root / clip.split
    clip_root = output_root / clip.clip_id
    metadata_path = clip_root / "metadata.json"
    if overwrite and clip_root.exists():
        shutil.rmtree(clip_root)

    camera_frames = {"static": [], "gripper": []}
    camera_paths = {"static": [], "gripper": []}
    for sequence_index, (frame_id, frame) in enumerate(
        iter_clip_frames(split_root, clip, keys=("rgb_static", "rgb_gripper"))
    ):
        for camera in ("static", "gripper"):
            image = frame[f"rgb_{camera}"]
            relative_path = Path(clip.clip_id) / camera / "frames" / f"{sequence_index:06d}_{frame_id:07d}.png"
            absolute_path = output_root / relative_path
            if overwrite or not absolute_path.is_file():
                save_rgb_png(absolute_path, image)
            camera_frames[camera].append(image)
            camera_paths[camera].append(relative_path.as_posix())

    videos = {}
    for camera in ("static", "gripper"):
        requested_path = clip_root / camera / "input.mp4"
        if overwrite or not requested_path.is_file():
            actual_path = write_rgb_video(requested_path, camera_frames[camera], fps=fps)
        else:
            actual_path = requested_path
        videos[camera] = actual_path.relative_to(output_root).as_posix()

    dual_requested = clip_root / "dual_camera_input.mp4"
    if overwrite or not dual_requested.is_file():
        dual_actual = write_rgb_video(
            dual_requested,
            make_dual_camera_frames(camera_frames["static"], camera_frames["gripper"]),
            fps=fps,
        )
    else:
        dual_actual = dual_requested

    record = clip.to_dict()
    record.update(
        {
            "dataset_root": str(dataset_root.resolve()),
            "split_root": str(split_root.resolve()),
            "fps": fps,
            "cameras": {
                camera: {
                    "frame_paths": camera_paths[camera],
                    "video_path": videos[camera],
                }
                for camera in ("static", "gripper")
            },
            "dual_video_path": dual_actual.relative_to(output_root).as_posix(),
        }
    )
    clip_root.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Construct continuous CALVIN ABC_D video clips.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/scratch/haoming6/calvin/dataset/task_ABC_D"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("prepared/abc_d_validation"))
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--num-clips", type=int, default=3, help="-1 means all selected clips.")
    parser.add_argument("--start-clip", type=int, default=0)
    parser.add_argument("--clip-indices", type=str, default=None, help="Comma/range list, e.g. 0,4,10-12.")
    parser.add_argument("--tasks", type=str, default=None, help="Comma-separated CALVIN task IDs.")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=65, help="<=0 keeps every frame.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset_root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    max_frames = None if args.max_frames <= 0 else args.max_frames
    clips = load_language_clips(
        dataset_root,
        split=args.split,
        frame_stride=args.frame_stride,
        max_frames=max_frames,
    )
    clips = select_clips(
        clips,
        num_clips=args.num_clips,
        start_clip=args.start_clip,
        clip_indices=parse_int_list(args.clip_indices),
        tasks=parse_string_set(args.tasks),
    )
    if not clips:
        raise RuntimeError("No CALVIN clips matched the requested selection")

    records = []
    for position, clip in enumerate(clips, start=1):
        print(
            f"[{position}/{len(clips)}] {clip.clip_id}: "
            f"{clip.task}, frames={len(clip.frame_ids)}, range={clip.start_frame}-{clip.end_frame}",
            flush=True,
        )
        records.append(
            build_clip(
                dataset_root=dataset_root,
                output_root=output_root,
                clip=clip,
                fps=args.fps,
                overwrite=args.overwrite,
            )
        )

    manifest_path = output_root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(f"Wrote {len(records)} clips and manifest: {manifest_path}")


if __name__ == "__main__":
    main()
