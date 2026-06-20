from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from calvin_vggt_eval.calibration import ground_truth_extrinsics, load_camera_configs
from calvin_vggt_eval.dataset import load_frame, read_manifest
from calvin_vggt_eval.metrics import evaluate_pose_sequence
from calvin_vggt_eval.visualization import save_camera_motion_animation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a GIF comparing CALVIN and VGGT-Omega wrist-camera motion."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-index", type=int, default=0)
    parser.add_argument("--frame-step", type=int, default=2)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--dpi", type=int, default=90)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    records = read_manifest(args.manifest)
    record = records[args.manifest_index]
    split_root = Path(record["split_root"])
    camera_configs = load_camera_configs(split_root)

    rgb_frames = []
    robot_observations = []
    for frame_id in record["frame_ids"]:
        frame = load_frame(split_root, frame_id, keys=("rgb_gripper", "robot_obs"))
        rgb_frames.append(frame["rgb_gripper"])
        robot_observations.append(frame["robot_obs"])
    robot_observations = np.stack(robot_observations)
    ground_truth = ground_truth_extrinsics("gripper", robot_observations, camera_configs)

    with np.load(args.predictions) as predictions:
        predicted_extrinsics = np.asarray(predictions["extrinsics"])
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    _, alignment = evaluate_pose_sequence(
        predicted_extrinsics,
        ground_truth,
        depth_scale=float(metrics["depth"]["scale_factor"]),
    )
    save_camera_motion_animation(
        args.output,
        alignment["ground_truth_c2w"],
        alignment["motion_aligned_c2w"],
        rgb_frames=rgb_frames,
        frame_ids=record["frame_ids"],
        title=f"{record['clip_id']} — does the wrist trajectory follow?",
        alignment_note=(
            f"First pose anchored; depth scale {float(metrics['depth']['scale_factor']):.4f}×; "
            f"no full-trajectory fit"
        ),
        frame_step=args.frame_step,
        fps=args.fps,
        dpi=args.dpi,
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
