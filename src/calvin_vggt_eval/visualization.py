from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .video_io import write_rgb_video


def _turbo(values: np.ndarray, value_min: float, value_max: float) -> np.ndarray:
    normalized = np.clip((values - value_min) / max(value_max - value_min, 1e-8), 0.0, 1.0)
    uint8 = np.asarray(normalized * 255.0, dtype=np.uint8)
    bgr = cv2.applyColorMap(uint8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _panel(image: np.ndarray, label: str, size: int = 320) -> np.ndarray:
    panel = cv2.resize(np.asarray(image, dtype=np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(panel, (0, 0), (size, 30), (0, 0, 0), thickness=-1)
    cv2.putText(panel, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def make_depth_comparison_frames(
    rgb_frames: list[np.ndarray],
    ground_truth_depths: np.ndarray,
    predicted_depths_aligned: np.ndarray,
) -> list[np.ndarray]:
    valid = np.isfinite(ground_truth_depths) & (ground_truth_depths > 0)
    depths = ground_truth_depths[valid]
    value_min = float(np.percentile(depths, 1)) if depths.size else 0.0
    value_max = float(np.percentile(depths, 99)) if depths.size else 1.0
    absolute_errors = np.abs(predicted_depths_aligned - ground_truth_depths)
    error_valid = absolute_errors[valid]
    error_max = float(np.percentile(error_valid, 99)) if error_valid.size else 1.0

    frames = []
    for rgb, gt, pred, error in zip(
        rgb_frames,
        ground_truth_depths,
        predicted_depths_aligned,
        absolute_errors,
        strict=True,
    ):
        frames.append(
            np.concatenate(
                [
                    _panel(rgb, "RGB"),
                    _panel(_turbo(gt, value_min, value_max), "GT depth"),
                    _panel(_turbo(pred, value_min, value_max), "VGGT depth (scaled)"),
                    _panel(_turbo(error, 0.0, error_max), "absolute error"),
                ],
                axis=1,
            )
        )
    return frames


def save_depth_visualizations(
    output_dir: str | Path,
    rgb_frames: list[np.ndarray],
    ground_truth_depths: np.ndarray,
    predicted_depths_aligned: np.ndarray,
    fps: float,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = make_depth_comparison_frames(rgb_frames, ground_truth_depths, predicted_depths_aligned)
    write_rgb_video(output_dir / "comparison.mp4", frames, fps=fps)

    indices = sorted(set([0, len(frames) // 2, len(frames) - 1]))
    montage = np.concatenate([frames[index] for index in indices], axis=0)
    cv2.imwrite(str(output_dir / "depth_montage.png"), cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))


def save_trajectory_plot(
    path: str | Path,
    ground_truth_centers: np.ndarray,
    aligned_predicted_centers: np.ndarray,
    title: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_centers = np.asarray(ground_truth_centers)
    aligned_predicted_centers = np.asarray(aligned_predicted_centers)

    figure = plt.figure(figsize=(11, 5))
    axis_3d = figure.add_subplot(1, 2, 1, projection="3d")
    axis_xy = figure.add_subplot(1, 2, 2)
    axis_3d.plot(*ground_truth_centers.T, color="black", label="CALVIN GT", linewidth=2)
    axis_3d.plot(*aligned_predicted_centers.T, color="tab:orange", label="VGGT aligned", linewidth=1.5)
    axis_3d.scatter(*ground_truth_centers[0], color="tab:green", s=35, label="start")
    axis_3d.set_xlabel("x [m]")
    axis_3d.set_ylabel("y [m]")
    axis_3d.set_zlabel("z [m]")
    axis_3d.legend(loc="best")

    axis_xy.plot(ground_truth_centers[:, 0], ground_truth_centers[:, 1], color="black", label="CALVIN GT")
    axis_xy.plot(
        aligned_predicted_centers[:, 0],
        aligned_predicted_centers[:, 1],
        color="tab:orange",
        label="VGGT aligned",
    )
    axis_xy.set_xlabel("x [m]")
    axis_xy.set_ylabel("y [m]")
    axis_xy.axis("equal")
    axis_xy.grid(alpha=0.3)
    axis_xy.legend(loc="best")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def scale_intrinsics(intrinsics: np.ndarray, source_hw: tuple[int, int], target_hw: tuple[int, int]) -> np.ndarray:
    source_height, source_width = source_hw
    target_height, target_width = target_hw
    result = np.asarray(intrinsics, dtype=np.float64).copy()
    result[0, :] *= target_width / source_width
    result[1, :] *= target_height / source_height
    result[2, 2] = 1.0
    return result


def unproject_depth(depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    height, width = depth.shape
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    z = depth
    points = np.stack(
        [
            (x - intrinsics[0, 2]) / intrinsics[0, 0] * z,
            (y - intrinsics[1, 2]) / intrinsics[1, 1] * z,
            z,
        ],
        axis=-1,
    )
    return points


def write_colored_ply(path: str | Path, points: np.ndarray, colors: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    valid = np.all(np.isfinite(points), axis=1)
    points = points[valid]
    colors = colors[valid]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for point, color in zip(points, colors, strict=True):
            handle.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def save_point_clouds(
    output_dir: str | Path,
    rgb_frames: list[np.ndarray],
    ground_truth_depths: np.ndarray,
    predicted_depths_aligned: np.ndarray,
    ground_truth_intrinsics: np.ndarray,
    predicted_intrinsics: np.ndarray,
    predicted_image_hw: tuple[int, int],
    ground_truth_c2w: np.ndarray,
    predicted_c2w: np.ndarray,
    depth_scale: float,
    depth_scale_rotation: np.ndarray,
    depth_scale_translation: np.ndarray,
    frame_step: int = 4,
    pixel_step: int = 6,
) -> None:
    output_dir = Path(output_dir)
    gt_points_all, pred_points_all, colors_all = [], [], []
    for index in range(0, len(rgb_frames), frame_step):
        rgb = rgb_frames[index]
        gt_depth = ground_truth_depths[index]
        pred_depth = predicted_depths_aligned[index]
        target_hw = gt_depth.shape
        pred_k = scale_intrinsics(predicted_intrinsics[index], predicted_image_hw, target_hw)

        gt_camera_points = unproject_depth(gt_depth, ground_truth_intrinsics)
        pred_camera_points = unproject_depth(pred_depth, pred_k)

        gt_world = np.einsum("ij,hwj->hwi", ground_truth_c2w[index, :3, :3], gt_camera_points)
        gt_world += ground_truth_c2w[index, :3, 3]

        pred_rotation_aligned = depth_scale_rotation @ predicted_c2w[index, :3, :3]
        pred_center_aligned = (
            depth_scale * (depth_scale_rotation @ predicted_c2w[index, :3, 3]) + depth_scale_translation
        )
        pred_world = np.einsum("ij,hwj->hwi", pred_rotation_aligned, pred_camera_points)
        pred_world += pred_center_aligned

        sample = np.s_[::pixel_step, ::pixel_step]
        valid = np.isfinite(gt_depth[sample]) & np.isfinite(pred_depth[sample]) & (gt_depth[sample] > 0)
        gt_sample = gt_world[sample][valid]
        pred_sample = pred_world[sample][valid]
        color_sample = rgb[sample][valid]
        gt_points_all.append(gt_sample)
        pred_points_all.append(pred_sample)
        colors_all.append(color_sample)

    if not gt_points_all:
        return
    colors = np.concatenate(colors_all)
    write_colored_ply(output_dir / "pointcloud_gt.ply", np.concatenate(gt_points_all), colors)
    write_colored_ply(output_dir / "pointcloud_pred_aligned.ply", np.concatenate(pred_points_all), colors)
