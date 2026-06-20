from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection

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


def align_camera_poses(
    camera_to_world: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Apply one world-frame similarity transform to a camera trajectory."""

    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)
    result = camera_to_world.copy()
    result[:, :3, :3] = np.einsum("ij,njk->nik", rotation, camera_to_world[:, :3, :3])
    result[:, :3, 3] = scale * (rotation @ camera_to_world[:, :3, 3].T).T + translation
    return result


def camera_frustum_segments(camera_to_world: np.ndarray, size: float) -> np.ndarray:
    """Return line segments for an OpenCV-coordinate camera frustum."""

    local_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.70, -0.52, 1.0],
            [0.70, -0.52, 1.0],
            [0.70, 0.52, 1.0],
            [-0.70, 0.52, 1.0],
        ],
        dtype=np.float64,
    )
    local_points *= size
    world_points = (camera_to_world[:3, :3] @ local_points.T).T + camera_to_world[:3, 3]
    edges = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))
    return np.stack([[world_points[start], world_points[end]] for start, end in edges])


def _set_3d_limits(axis, points: np.ndarray, padding_fraction: float = 0.12) -> float:
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) / 2.0
    span = max(float(np.max(maximum - minimum)), 1e-3)
    half_span = span * (0.5 + padding_fraction)
    axis.set_xlim(center[0] - half_span, center[0] + half_span)
    axis.set_ylim(center[1] - half_span, center[1] + half_span)
    axis.set_zlim(center[2] - half_span, center[2] + half_span)
    axis.set_box_aspect((1.0, 1.0, 1.0))
    return span


def save_camera_motion_animation(
    path: str | Path,
    ground_truth_c2w: np.ndarray,
    predicted_c2w_aligned: np.ndarray,
    rgb_frames: list[np.ndarray] | None = None,
    frame_ids: list[int] | None = None,
    title: str = "Wrist camera motion",
    alignment_note: str | None = None,
    frame_step: int = 1,
    fps: float = 10.0,
    dpi: int = 90,
) -> None:
    """Save a GIF comparing ground-truth and aligned predicted camera motion."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_c2w = np.asarray(ground_truth_c2w, dtype=np.float64)
    predicted_c2w_aligned = np.asarray(predicted_c2w_aligned, dtype=np.float64)
    if ground_truth_c2w.shape != predicted_c2w_aligned.shape:
        raise ValueError("Ground-truth and predicted camera trajectories must have matching shapes")
    if ground_truth_c2w.ndim != 3 or ground_truth_c2w.shape[1:] != (4, 4):
        raise ValueError(f"Expected Nx4x4 camera poses, got {ground_truth_c2w.shape}")
    if frame_step <= 0:
        raise ValueError("frame_step must be positive")

    num_frames = len(ground_truth_c2w)
    if rgb_frames is not None and len(rgb_frames) != num_frames:
        raise ValueError("RGB frame count must match camera pose count")
    if frame_ids is None:
        frame_ids = list(range(num_frames))
    if len(frame_ids) != num_frames:
        raise ValueError("frame_ids must match camera pose count")

    selected_indices = list(range(0, num_frames, frame_step))
    if selected_indices[-1] != num_frames - 1:
        selected_indices.append(num_frames - 1)

    gt_centers = ground_truth_c2w[:, :3, 3]
    pred_centers = predicted_c2w_aligned[:, :3, 3]
    all_centers = np.concatenate([gt_centers, pred_centers], axis=0)

    figure = plt.figure(figsize=(11.2, 5.4), facecolor="#0b1020")
    trajectory_axis = figure.add_subplot(1, 2, 1, projection="3d", facecolor="#111827")
    image_axis = figure.add_subplot(1, 2, 2, facecolor="#111827")

    span = _set_3d_limits(trajectory_axis, all_centers)
    frustum_size = max(span * 0.08, 0.012)
    trajectory_axis.view_init(elev=24, azim=-58)
    trajectory_axis.set_xlabel("x [m]", color="white")
    trajectory_axis.set_ylabel("y [m]", color="white")
    trajectory_axis.set_zlabel("z [m]", color="white")
    trajectory_axis.tick_params(colors="#d1d5db", labelsize=8)
    for axis in (trajectory_axis.xaxis, trajectory_axis.yaxis, trajectory_axis.zaxis):
        axis.pane.set_facecolor((0.07, 0.10, 0.16, 1.0))
        axis.pane.set_edgecolor((0.35, 0.40, 0.50, 0.5))
    trajectory_axis.grid(color="#4b5563", alpha=0.28)

    gt_color = "#22d3ee"
    pred_color = "#fb923c"
    trajectory_axis.plot(*gt_centers.T, color=gt_color, linewidth=1.0, alpha=0.22)
    trajectory_axis.plot(*pred_centers.T, color=pred_color, linewidth=1.0, alpha=0.22)
    (gt_trail,) = trajectory_axis.plot([], [], [], color=gt_color, linewidth=2.8)
    (pred_trail,) = trajectory_axis.plot([], [], [], color=pred_color, linewidth=2.8)
    gt_marker = trajectory_axis.scatter([], [], [], color=gt_color, s=48, depthshade=False)
    pred_marker = trajectory_axis.scatter([], [], [], color=pred_color, s=48, depthshade=False)
    gt_frustum = Line3DCollection(
        camera_frustum_segments(ground_truth_c2w[0], frustum_size),
        colors=gt_color,
        linewidths=1.8,
    )
    pred_frustum = Line3DCollection(
        camera_frustum_segments(predicted_c2w_aligned[0], frustum_size),
        colors=pred_color,
        linewidths=1.8,
    )
    trajectory_axis.add_collection3d(gt_frustum)
    trajectory_axis.add_collection3d(pred_frustum)
    trajectory_axis.legend(
        handles=[
            Line2D([0], [0], color=gt_color, linewidth=3, label="CALVIN GT wrist camera"),
            Line2D([0], [0], color=pred_color, linewidth=3, label="VGGT-Omega (start + scale aligned)"),
        ],
        loc="upper left",
        framealpha=0.85,
        fontsize=8,
    )

    if rgb_frames is not None:
        image_artist = image_axis.imshow(rgb_frames[0], interpolation="nearest")
        image_axis.set_title("Synchronized wrist RGB input", color="white", fontsize=11)
    else:
        image_artist = None
        image_axis.text(
            0.5,
            0.5,
            "No wrist RGB supplied",
            color="white",
            ha="center",
            va="center",
            transform=image_axis.transAxes,
        )
    image_axis.axis("off")
    status_text = image_axis.text(
        0.5,
        0.02,
        "",
        color="#e5e7eb",
        fontsize=8.5,
        ha="center",
        va="bottom",
        transform=image_axis.transAxes,
        bbox={"facecolor": "#030712", "edgecolor": "none", "alpha": 0.82, "pad": 4},
    )
    figure.suptitle(title, color="white", fontsize=15, y=0.98)
    figure.subplots_adjust(left=0.03, right=0.98, bottom=0.08, top=0.90, wspace=0.08)

    gt_step_lengths = np.linalg.norm(np.diff(gt_centers, axis=0), axis=1)
    pred_step_lengths = np.linalg.norm(np.diff(pred_centers, axis=0), axis=1)
    gt_path_length = max(float(np.sum(gt_step_lengths)), 1e-12)
    pred_path_length = max(float(np.sum(pred_step_lengths)), 1e-12)
    gt_progress = np.concatenate([[0.0], np.cumsum(gt_step_lengths)]) / gt_path_length
    pred_progress = np.concatenate([[0.0], np.cumsum(pred_step_lengths)]) / pred_path_length

    def update(animation_index: int):
        frame_index = selected_indices[animation_index]
        trail_slice = slice(0, frame_index + 1)
        gt_trail.set_data(gt_centers[trail_slice, 0], gt_centers[trail_slice, 1])
        gt_trail.set_3d_properties(gt_centers[trail_slice, 2])
        pred_trail.set_data(pred_centers[trail_slice, 0], pred_centers[trail_slice, 1])
        pred_trail.set_3d_properties(pred_centers[trail_slice, 2])
        gt_marker._offsets3d = (
            [gt_centers[frame_index, 0]],
            [gt_centers[frame_index, 1]],
            [gt_centers[frame_index, 2]],
        )
        pred_marker._offsets3d = (
            [pred_centers[frame_index, 0]],
            [pred_centers[frame_index, 1]],
            [pred_centers[frame_index, 2]],
        )
        gt_frustum.set_segments(camera_frustum_segments(ground_truth_c2w[frame_index], frustum_size))
        pred_frustum.set_segments(camera_frustum_segments(predicted_c2w_aligned[frame_index], frustum_size))
        if image_artist is not None:
            image_artist.set_data(rgb_frames[frame_index])
        if frame_index == 0:
            direction_text = "common start pose"
        else:
            previous_index = selected_indices[animation_index - 1]
            gt_step = gt_centers[frame_index] - gt_centers[previous_index]
            pred_step = pred_centers[frame_index] - pred_centers[previous_index]
            denominator = np.linalg.norm(gt_step) * np.linalg.norm(pred_step)
            if denominator > 1e-12:
                cosine = np.clip(np.dot(gt_step, pred_step) / denominator, -1.0, 1.0)
                direction_text = f"displayed-motion direction Δ {np.rad2deg(np.arccos(cosine)):.0f}°"
            else:
                direction_text = "negligible inter-frame motion"
        status_text.set_text(
            f"Frame {frame_ids[frame_index]}  •  {direction_text}\n"
            f"Normalized path progress: GT {gt_progress[frame_index] * 100.0:.0f}%  •  "
            f"prediction {pred_progress[frame_index] * 100.0:.0f}%"
            + (f"\n{alignment_note}" if alignment_note else "")
        )
        return gt_trail, pred_trail, gt_marker, pred_marker, gt_frustum, pred_frustum, status_text

    animation = FuncAnimation(
        figure,
        update,
        frames=len(selected_indices),
        interval=1000.0 / fps,
        blit=False,
    )
    animation.save(
        path,
        writer=PillowWriter(fps=fps),
        dpi=dpi,
        savefig_kwargs={"facecolor": figure.get_facecolor()},
    )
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
