from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .calibration import (
    ground_truth_extrinsics,
    intrinsics_from_vertical_fov,
    load_camera_configs,
)
from .dataset import load_frame, read_manifest
from .inference import VGGTOmegaRunner
from .metrics import (
    evaluate_depth_sequence,
    evaluate_intrinsics,
    evaluate_pose_sequence,
    finite_or_none,
)
from .reporting import summarize_records
from .visualization import (
    save_camera_motion_animation,
    save_depth_visualizations,
    save_point_clouds,
    save_trajectory_plot,
)


def resolve_manifest_path(manifest_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else manifest_root / path


def load_ground_truth(record: dict, camera: str) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    split_root = Path(record["split_root"])
    rgb_frames, depths, robot_observations = [], [], []
    for frame_id in record["frame_ids"]:
        frame = load_frame(
            split_root,
            int(frame_id),
            keys=(f"rgb_{camera}", f"depth_{camera}", "robot_obs"),
        )
        rgb_frames.append(frame[f"rgb_{camera}"])
        depths.append(frame[f"depth_{camera}"])
        robot_observations.append(frame["robot_obs"])
    return rgb_frames, np.stack(depths), np.stack(robot_observations)


def should_visualize(position: int, visualized: int, every: int, maximum: int) -> bool:
    if every <= 0:
        return False
    if maximum >= 0 and visualized >= maximum:
        return False
    return position % every == 0


def existing_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate VGGT-Omega on prepared CALVIN videos.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/abc_d_validation"))
    parser.add_argument("--vggt-root", type=Path, default=Path("vggt-omega"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/scratch/haoming6/ckpt/vggt_omega_1b_512.pt"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--image-resolution", type=int, default=512)
    parser.add_argument("--preprocess-mode", choices=("balanced", "max_size"), default="balanced")
    parser.add_argument("--cameras", type=str, default="static,gripper")
    parser.add_argument("--num-clips", type=int, default=-1, help="-1 evaluates all manifest clips.")
    parser.add_argument("--start-clip", type=int, default=0)
    parser.add_argument("--visualize-every", type=int, default=25)
    parser.add_argument("--max-visualizations", type=int, default=20)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = args.manifest.resolve()
    manifest_root = manifest_path.parent
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "metrics.jsonl"

    records = read_manifest(manifest_path)
    records = records[args.start_clip :]
    if args.num_clips >= 0:
        records = records[: args.num_clips]
    if not records:
        raise RuntimeError("The selected manifest range is empty")

    cameras = [camera.strip() for camera in args.cameras.split(",") if camera.strip()]
    unknown_cameras = set(cameras) - {"static", "gripper"}
    if unknown_cameras:
        raise ValueError(f"Unknown cameras: {sorted(unknown_cameras)}")

    completed_records = existing_records(metrics_path) if args.resume else []
    completed_keys = {(item["clip_id"], item["camera"]) for item in completed_records}
    file_mode = "a" if args.resume else "w"

    runner = VGGTOmegaRunner(
        vggt_root=args.vggt_root,
        checkpoint=args.checkpoint,
        device=args.device,
        image_resolution=args.image_resolution,
        preprocess_mode=args.preprocess_mode,
    )

    visualized = 0
    total_jobs = len(records) * len(cameras)
    job_position = 0
    with metrics_path.open(file_mode, encoding="utf-8") as metrics_handle:
        for record_position, record in enumerate(records):
            split_root = Path(record["split_root"])
            camera_configs = load_camera_configs(split_root)
            for camera in cameras:
                job_position += 1
                key = (record["clip_id"], camera)
                if key in completed_keys:
                    print(f"[{job_position}/{total_jobs}] skip completed {key}", flush=True)
                    continue

                print(
                    f"[{job_position}/{total_jobs}] {record['clip_id']} {camera}: "
                    f"{record['task']} ({len(record['frame_ids'])} frames)",
                    flush=True,
                )
                start_time = time.perf_counter()
                frame_paths = [
                    resolve_manifest_path(manifest_root, path)
                    for path in record["cameras"][camera]["frame_paths"]
                ]
                predictions, runtime = runner.infer(frame_paths)
                image_hw = tuple(int(value) for value in predictions["image_hw"])

                rgb_frames, gt_depths, robot_observations = load_ground_truth(record, camera)
                gt_extrinsics = ground_truth_extrinsics(camera, robot_observations, camera_configs)
                gt_intrinsics_model = intrinsics_from_vertical_fov(camera_configs[camera], image_hw)
                gt_intrinsics_native = intrinsics_from_vertical_fov(camera_configs[camera])

                depth_result, aligned_depths, depth_scale = evaluate_depth_sequence(
                    gt_depths,
                    predictions["depth"],
                    far_plane=camera_configs[camera].far,
                )
                pose_result, alignment = evaluate_pose_sequence(
                    predictions["extrinsics"],
                    gt_extrinsics,
                    depth_scale=depth_scale,
                )
                intrinsics_result = evaluate_intrinsics(
                    predictions["intrinsics"],
                    gt_intrinsics_model,
                    image_hw=image_hw,
                )
                runtime["total_clip_seconds"] = time.perf_counter() - start_time

                result = finite_or_none(
                    {
                        "clip_id": record["clip_id"],
                        "annotation_index": record["annotation_index"],
                        "camera": camera,
                        "task": record["task"],
                        "instruction": record["instruction"],
                        "start_frame": record["start_frame"],
                        "end_frame": record["end_frame"],
                        "frame_ids": record["frame_ids"],
                        "depth": depth_result,
                        "pose": pose_result,
                        "intrinsics": intrinsics_result,
                        "runtime": runtime,
                    }
                )
                metrics_handle.write(json.dumps(result) + "\n")
                metrics_handle.flush()
                completed_records.append(result)

                clip_output = output_root / "clips" / record["clip_id"] / camera
                clip_output.mkdir(parents=True, exist_ok=True)
                with (clip_output / "metrics.json").open("w", encoding="utf-8") as handle:
                    json.dump(result, handle, indent=2)

                if should_visualize(record_position, visualized, args.visualize_every, args.max_visualizations):
                    save_depth_visualizations(
                        clip_output,
                        rgb_frames,
                        gt_depths,
                        aligned_depths,
                        fps=float(record.get("fps", 30.0)),
                    )
                    save_trajectory_plot(
                        clip_output / "trajectory.png",
                        alignment["ground_truth_c2w"][:, :3, 3],
                        alignment["depth_scale_aligned_centers"],
                        title=f"{record['clip_id']} / {camera} / {record['task']}",
                    )
                    if camera == "gripper":
                        save_camera_motion_animation(
                            clip_output / "camera_motion.gif",
                            alignment["ground_truth_c2w"],
                            alignment["motion_aligned_c2w"],
                            rgb_frames=rgb_frames,
                            frame_ids=record["frame_ids"],
                            title=f"{record['clip_id']} — does the wrist trajectory follow?",
                            alignment_note=(
                                f"First pose anchored; depth scale "
                                f"{depth_scale:.4f}×; no full-trajectory fit"
                            ),
                            frame_step=2,
                            fps=8.0,
                        )
                    save_point_clouds(
                        clip_output,
                        rgb_frames,
                        gt_depths,
                        aligned_depths,
                        gt_intrinsics_native,
                        predictions["intrinsics"],
                        image_hw,
                        alignment["ground_truth_c2w"],
                        alignment["predicted_c2w"],
                        float(alignment["depth_scale"]),
                        alignment["depth_scale_rotation"],
                        alignment["depth_scale_translation"],
                    )
                    visualized += 1

                if args.save_predictions:
                    np.savez_compressed(
                        clip_output / "predictions.npz",
                        depth=predictions["depth"].astype(np.float16),
                        depth_conf=predictions["depth_conf"].astype(np.float16),
                        extrinsics=predictions["extrinsics"].astype(np.float32),
                        intrinsics=predictions["intrinsics"].astype(np.float32),
                        aligned_depth_native=aligned_depths.astype(np.float16),
                    )

                summary = finite_or_none(summarize_records(completed_records))
                with (output_root / "summary.json").open("w", encoding="utf-8") as handle:
                    json.dump(summary, handle, indent=2)

    summary = finite_or_none(summarize_records(completed_records))
    with (output_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Evaluation complete. Metrics: {metrics_path}", flush=True)
    print(f"Summary: {output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
