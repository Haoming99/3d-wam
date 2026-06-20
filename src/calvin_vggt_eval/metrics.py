from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def resize_depth(depth: np.ndarray, output_hw: tuple[int, int]) -> np.ndarray:
    height, width = output_hw
    return cv2.resize(np.asarray(depth, dtype=np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def robust_depth_scale(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    gt = ground_truth[valid_mask]
    pred = prediction[valid_mask]
    valid = np.isfinite(gt) & np.isfinite(pred) & (gt > 0) & (pred > 1e-8)
    if not np.any(valid):
        return float("nan")
    return float(np.median(gt[valid] / pred[valid]))


def depth_metrics(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float | int]:
    gt = np.asarray(ground_truth, dtype=np.float64)[valid_mask]
    pred = np.asarray(prediction, dtype=np.float64)[valid_mask]
    valid = np.isfinite(gt) & np.isfinite(pred) & (gt > 1e-8) & (pred > 1e-8)
    gt = gt[valid]
    pred = pred[valid]
    if gt.size == 0:
        return {"valid_pixels": 0}

    error = pred - gt
    abs_error = np.abs(error)
    ratio = np.maximum(pred / gt, gt / pred)
    log_error = np.log(pred) - np.log(gt)
    return {
        "valid_pixels": int(gt.size),
        "abs_rel": float(np.mean(abs_error / gt)),
        "sq_rel": float(np.mean(error**2 / gt)),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "rmse_log": float(np.sqrt(np.mean(log_error**2))),
        "silog": float(100.0 * np.sqrt(max(np.mean(log_error**2) - np.mean(log_error) ** 2, 0.0))),
        "log10": float(np.mean(np.abs(np.log10(pred) - np.log10(gt)))),
        "delta_1": float(np.mean(ratio < 1.25)),
        "delta_2": float(np.mean(ratio < 1.25**2)),
        "delta_3": float(np.mean(ratio < 1.25**3)),
        "mae_m": float(np.mean(abs_error)),
        "median_error_m": float(np.median(abs_error)),
    }


def evaluate_depth_sequence(
    ground_truth_depths: np.ndarray,
    predicted_depths: np.ndarray,
    far_plane: float,
) -> tuple[dict[str, Any], np.ndarray, float]:
    if len(ground_truth_depths) != len(predicted_depths):
        raise ValueError("Ground-truth and predicted depth sequences differ in length")

    resized_predictions = np.stack(
        [resize_depth(prediction, gt.shape) for gt, prediction in zip(ground_truth_depths, predicted_depths, strict=True)]
    )
    valid_mask = (
        np.isfinite(ground_truth_depths)
        & (ground_truth_depths > 1e-6)
        & (ground_truth_depths < far_plane * (1.0 - 1e-5))
    )
    scale = robust_depth_scale(ground_truth_depths, resized_predictions, valid_mask)
    aligned = resized_predictions * scale
    result = {
        "scale_factor": scale,
        "raw": depth_metrics(ground_truth_depths, resized_predictions, valid_mask),
        "scale_aligned": depth_metrics(ground_truth_depths, aligned, valid_mask),
    }
    return result, aligned, scale


def to_homogeneous(extrinsics: np.ndarray) -> np.ndarray:
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    if extrinsics.shape[-2:] == (4, 4):
        return extrinsics
    if extrinsics.shape[-2:] != (3, 4):
        raise ValueError(f"Expected (...,3,4) or (...,4,4) extrinsics, got {extrinsics.shape}")
    result = np.zeros(extrinsics.shape[:-2] + (4, 4), dtype=np.float64)
    result[..., :3, :] = extrinsics
    result[..., 3, 3] = 1.0
    return result


def extrinsics_to_camera_to_world(extrinsics: np.ndarray) -> np.ndarray:
    return np.linalg.inv(to_homogeneous(extrinsics))


def rotation_angle_deg(rotation: np.ndarray) -> float:
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cosine)))


def umeyama_alignment(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Umeyama alignment expects matching Nx3 point arrays")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_variance = np.mean(np.sum(source_centered**2, axis=1))
    if source_variance < 1e-14:
        raise ValueError("Source trajectory is degenerate")

    covariance = target_centered.T @ source_centered / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1.0
    correction = np.diag(sign)
    rotation = u @ correction @ vt
    scale = float(np.sum(singular_values * sign) / source_variance)
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def fixed_scale_alignment(
    source: np.ndarray,
    target: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    source_scaled = np.asarray(source, dtype=np.float64) * scale
    target = np.asarray(target, dtype=np.float64)
    source_mean = source_scaled.mean(axis=0)
    target_mean = target.mean(axis=0)
    covariance = (target - target_mean).T @ (source_scaled - source_mean)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    translation = target_mean - rotation @ source_mean
    return rotation, translation


def orientation_gauge_alignment(
    predicted_rotations: np.ndarray,
    ground_truth_rotations: np.ndarray,
) -> np.ndarray:
    correlation = np.zeros((3, 3), dtype=np.float64)
    for predicted, ground_truth in zip(predicted_rotations, ground_truth_rotations, strict=True):
        correlation += ground_truth @ predicted.T
    u, _, vt = np.linalg.svd(correlation)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    return u @ correction @ vt


def first_pose_align_camera_trajectory(
    predicted_c2w: np.ndarray,
    ground_truth_c2w: np.ndarray,
    translation_scale: float,
) -> np.ndarray:
    """Anchor prediction at the first GT pose without fitting the full path."""

    predicted_c2w = to_homogeneous(predicted_c2w)
    ground_truth_c2w = to_homogeneous(ground_truth_c2w)
    if predicted_c2w.shape != ground_truth_c2w.shape:
        raise ValueError("Predicted and ground-truth trajectories must have matching shapes")

    world_rotation = ground_truth_c2w[0, :3, :3] @ predicted_c2w[0, :3, :3].T
    predicted_centers = predicted_c2w[:, :3, 3]
    predicted_start = predicted_centers[0]
    ground_truth_start = ground_truth_c2w[0, :3, 3]

    aligned = predicted_c2w.copy()
    aligned[:, :3, :3] = np.einsum("ij,njk->nik", world_rotation, predicted_c2w[:, :3, :3])
    relative_centers = predicted_centers - predicted_start
    aligned[:, :3, 3] = (
        translation_scale * (world_rotation @ relative_centers.T).T + ground_truth_start
    )
    return aligned


def motion_agreement_metrics(
    predicted_c2w_aligned: np.ndarray,
    ground_truth_c2w: np.ndarray,
    minimum_step_m: float = 1e-5,
) -> dict[str, float]:
    """Measure whether two camera trajectories move together, not absolute pose error."""

    predicted_centers = to_homogeneous(predicted_c2w_aligned)[:, :3, 3]
    ground_truth_centers = to_homogeneous(ground_truth_c2w)[:, :3, 3]
    predicted_steps = np.diff(predicted_centers, axis=0)
    ground_truth_steps = np.diff(ground_truth_centers, axis=0)
    predicted_step_lengths = np.linalg.norm(predicted_steps, axis=1)
    ground_truth_step_lengths = np.linalg.norm(ground_truth_steps, axis=1)
    center_errors = np.linalg.norm(predicted_centers - ground_truth_centers, axis=1)
    result: dict[str, float] = {
        "start_aligned_center_rmse_m": float(np.sqrt(np.mean(center_errors**2))),
        "start_aligned_center_mean_m": float(np.mean(center_errors)),
        "start_aligned_center_median_m": float(np.median(center_errors)),
        "start_aligned_endpoint_error_m": float(center_errors[-1]),
    }

    predicted_rotations = to_homogeneous(predicted_c2w_aligned)[:, :3, :3]
    ground_truth_rotations = to_homogeneous(ground_truth_c2w)[:, :3, :3]
    orientation_errors = np.asarray(
        [
            rotation_angle_deg(gt_rotation.T @ pred_rotation)
            for gt_rotation, pred_rotation in zip(
                ground_truth_rotations,
                predicted_rotations,
                strict=True,
            )
        ]
    )
    result.update(
        {
            "start_aligned_orientation_mean_deg": float(np.mean(orientation_errors)),
            "start_aligned_orientation_median_deg": float(np.median(orientation_errors)),
            "start_aligned_orientation_final_deg": float(orientation_errors[-1]),
        }
    )

    moving = (predicted_step_lengths > minimum_step_m) & (ground_truth_step_lengths > minimum_step_m)
    if np.any(moving):
        cosines = np.sum(predicted_steps[moving] * ground_truth_steps[moving], axis=1)
        cosines /= predicted_step_lengths[moving] * ground_truth_step_lengths[moving]
        cosines = np.clip(cosines, -1.0, 1.0)
        angles = np.rad2deg(np.arccos(cosines))
        result.update(
            {
                "step_direction_cosine_mean": float(np.mean(cosines)),
                "step_direction_angle_mean_deg": float(np.mean(angles)),
                "step_direction_angle_median_deg": float(np.median(angles)),
                "step_direction_within_30deg_fraction": float(np.mean(angles <= 30.0)),
                "step_direction_within_60deg_fraction": float(np.mean(angles <= 60.0)),
            }
        )

    predicted_path_length = float(np.sum(predicted_step_lengths))
    ground_truth_path_length = float(np.sum(ground_truth_step_lengths))
    result["predicted_path_length_m"] = predicted_path_length
    result["ground_truth_path_length_m"] = ground_truth_path_length
    if ground_truth_path_length > 1e-12:
        result["path_length_ratio"] = predicted_path_length / ground_truth_path_length

    if len(predicted_step_lengths) >= 2:
        predicted_std = float(np.std(predicted_step_lengths))
        ground_truth_std = float(np.std(ground_truth_step_lengths))
        if predicted_std > 1e-12 and ground_truth_std > 1e-12:
            result["step_speed_correlation"] = float(
                np.corrcoef(predicted_step_lengths, ground_truth_step_lengths)[0, 1]
            )

    if predicted_path_length > 1e-12 and ground_truth_path_length > 1e-12:
        predicted_progress = np.concatenate([[0.0], np.cumsum(predicted_step_lengths)]) / predicted_path_length
        ground_truth_progress = (
            np.concatenate([[0.0], np.cumsum(ground_truth_step_lengths)]) / ground_truth_path_length
        )
        result["normalized_path_progress_rmse"] = float(
            np.sqrt(np.mean((predicted_progress - ground_truth_progress) ** 2))
        )

    predicted_displacement = predicted_centers[-1] - predicted_centers[0]
    ground_truth_displacement = ground_truth_centers[-1] - ground_truth_centers[0]
    predicted_displacement_norm = np.linalg.norm(predicted_displacement)
    ground_truth_displacement_norm = np.linalg.norm(ground_truth_displacement)
    if predicted_displacement_norm > 1e-12 and ground_truth_displacement_norm > 1e-12:
        cosine = np.clip(
            np.dot(predicted_displacement, ground_truth_displacement)
            / (predicted_displacement_norm * ground_truth_displacement_norm),
            -1.0,
            1.0,
        )
        result["net_displacement_direction_angle_deg"] = float(np.rad2deg(np.arccos(cosine)))
    return result


def relative_pose_errors(
    predicted_c2w: np.ndarray,
    ground_truth_c2w: np.ndarray,
    translation_scale: float,
) -> dict[str, float]:
    rotation_errors = []
    translation_errors = []
    gt_translation_magnitudes = []
    for index in range(len(predicted_c2w) - 1):
        pred_i, pred_j = predicted_c2w[index], predicted_c2w[index + 1]
        gt_i, gt_j = ground_truth_c2w[index], ground_truth_c2w[index + 1]

        pred_rotation = pred_i[:3, :3].T @ pred_j[:3, :3]
        gt_rotation = gt_i[:3, :3].T @ gt_j[:3, :3]
        rotation_errors.append(rotation_angle_deg(gt_rotation.T @ pred_rotation))

        pred_translation = pred_i[:3, :3].T @ (pred_j[:3, 3] - pred_i[:3, 3])
        gt_translation = gt_i[:3, :3].T @ (gt_j[:3, 3] - gt_i[:3, 3])
        translation_errors.append(np.linalg.norm(translation_scale * pred_translation - gt_translation))
        gt_translation_magnitudes.append(np.linalg.norm(gt_translation))

    if not rotation_errors:
        return {}
    translation_errors = np.asarray(translation_errors)
    gt_translation_magnitudes = np.asarray(gt_translation_magnitudes)
    moving = gt_translation_magnitudes > 1e-6
    normalized = translation_errors[moving] / gt_translation_magnitudes[moving] if np.any(moving) else np.array([])
    return {
        "rpe_rotation_mean_deg": float(np.mean(rotation_errors)),
        "rpe_rotation_median_deg": float(np.median(rotation_errors)),
        "rpe_translation_mean_m": float(np.mean(translation_errors)),
        "rpe_translation_median_m": float(np.median(translation_errors)),
        "rpe_translation_relative_mean": float(np.mean(normalized)) if normalized.size else float("nan"),
        "mean_gt_step_m": float(np.mean(gt_translation_magnitudes)),
    }


def evaluate_pose_sequence(
    predicted_extrinsics: np.ndarray,
    ground_truth_extrinsics: np.ndarray,
    depth_scale: float,
) -> tuple[dict[str, float], dict[str, np.ndarray | float]]:
    predicted_c2w = extrinsics_to_camera_to_world(predicted_extrinsics)
    ground_truth_c2w = extrinsics_to_camera_to_world(ground_truth_extrinsics)
    predicted_centers = predicted_c2w[:, :3, 3]
    ground_truth_centers = ground_truth_c2w[:, :3, 3]
    predicted_rotations = predicted_c2w[:, :3, :3]
    ground_truth_rotations = ground_truth_c2w[:, :3, :3]

    result = relative_pose_errors(predicted_c2w, ground_truth_c2w, depth_scale)
    motion_aligned_c2w = first_pose_align_camera_trajectory(
        predicted_c2w,
        ground_truth_c2w,
        depth_scale,
    )
    result.update(motion_agreement_metrics(motion_aligned_c2w, ground_truth_c2w))
    result["predicted_center_jitter_m_raw"] = float(
        np.sqrt(np.mean(np.sum((predicted_centers - predicted_centers.mean(axis=0)) ** 2, axis=1)))
    )
    result["predicted_center_jitter_m_depth_scaled"] = result["predicted_center_jitter_m_raw"] * depth_scale
    first_relative_rotations = [
        rotation_angle_deg(predicted_rotations[0].T @ rotation) for rotation in predicted_rotations
    ]
    result["predicted_rotation_jitter_mean_deg"] = float(np.mean(first_relative_rotations))
    orientation_rotation = orientation_gauge_alignment(predicted_rotations, ground_truth_rotations)
    orientation_aligned = np.einsum("ij,njk->nik", orientation_rotation, predicted_rotations)
    orientation_errors = [
        rotation_angle_deg(gt_rotation.T @ pred_rotation)
        for gt_rotation, pred_rotation in zip(ground_truth_rotations, orientation_aligned, strict=True)
    ]
    result["orientation_mean_deg_gauge_aligned"] = float(np.mean(orientation_errors))
    result["orientation_median_deg_gauge_aligned"] = float(np.median(orientation_errors))

    gt_variance = float(np.mean(np.sum((ground_truth_centers - ground_truth_centers.mean(axis=0)) ** 2, axis=1)))
    alignment: dict[str, np.ndarray | float]
    if len(predicted_centers) >= 3 and gt_variance > 1e-12:
        sim3_scale, align_rotation, align_translation = umeyama_alignment(predicted_centers, ground_truth_centers)
        aligned_centers = (sim3_scale * (align_rotation @ predicted_centers.T)).T + align_translation
        center_errors = np.linalg.norm(aligned_centers - ground_truth_centers, axis=1)
        result.update(
            {
                "sim3_scale": sim3_scale,
                "ate_rmse_m_sim3": float(np.sqrt(np.mean(center_errors**2))),
                "ate_mean_m_sim3": float(np.mean(center_errors)),
                "ate_median_m_sim3": float(np.median(center_errors)),
            }
        )

        fixed_rotation, fixed_translation = fixed_scale_alignment(
            predicted_centers,
            ground_truth_centers,
            depth_scale,
        )
        fixed_centers = (depth_scale * (fixed_rotation @ predicted_centers.T)).T + fixed_translation
        fixed_errors = np.linalg.norm(fixed_centers - ground_truth_centers, axis=1)
        result["ate_rmse_m_depth_scale"] = float(np.sqrt(np.mean(fixed_errors**2)))
        alignment = {
            "scale": sim3_scale,
            "rotation": align_rotation,
            "translation": align_translation,
            "aligned_centers": aligned_centers,
            "depth_scale": depth_scale,
            "depth_scale_rotation": fixed_rotation,
            "depth_scale_translation": fixed_translation,
            "depth_scale_aligned_centers": fixed_centers,
        }
    else:
        scale = depth_scale if math.isfinite(depth_scale) else 1.0
        align_rotation = ground_truth_rotations[0] @ predicted_rotations[0].T
        align_translation = ground_truth_centers[0] - scale * (align_rotation @ predicted_centers[0])
        aligned_centers = (scale * (align_rotation @ predicted_centers.T)).T + align_translation
        alignment = {
            "scale": scale,
            "rotation": align_rotation,
            "translation": align_translation,
            "aligned_centers": aligned_centers,
            "depth_scale": scale,
            "depth_scale_rotation": align_rotation,
            "depth_scale_translation": align_translation,
            "depth_scale_aligned_centers": aligned_centers,
        }
    alignment["predicted_c2w"] = predicted_c2w
    alignment["ground_truth_c2w"] = ground_truth_c2w
    alignment["motion_aligned_c2w"] = motion_aligned_c2w
    return result, alignment


def evaluate_intrinsics(
    predicted_intrinsics: np.ndarray,
    ground_truth_intrinsics: np.ndarray,
    image_hw: tuple[int, int],
) -> dict[str, float]:
    predicted_intrinsics = np.asarray(predicted_intrinsics, dtype=np.float64)
    ground_truth_intrinsics = np.asarray(ground_truth_intrinsics, dtype=np.float64)
    height, width = image_hw

    gt_fx = ground_truth_intrinsics[0, 0]
    gt_fy = ground_truth_intrinsics[1, 1]
    pred_fx = predicted_intrinsics[:, 0, 0]
    pred_fy = predicted_intrinsics[:, 1, 1]
    pred_fov_x = np.rad2deg(2.0 * np.arctan((width / 2.0) / pred_fx))
    pred_fov_y = np.rad2deg(2.0 * np.arctan((height / 2.0) / pred_fy))
    gt_fov_x = np.rad2deg(2.0 * np.arctan((width / 2.0) / gt_fx))
    gt_fov_y = np.rad2deg(2.0 * np.arctan((height / 2.0) / gt_fy))
    return {
        "fx_relative_error_mean": float(np.mean(np.abs(pred_fx - gt_fx) / gt_fx)),
        "fy_relative_error_mean": float(np.mean(np.abs(pred_fy - gt_fy) / gt_fy)),
        "fov_x_error_mean_deg": float(np.mean(np.abs(pred_fov_x - gt_fov_x))),
        "fov_y_error_mean_deg": float(np.mean(np.abs(pred_fov_y - gt_fov_y))),
        "predicted_fov_x_mean_deg": float(np.mean(pred_fov_x)),
        "predicted_fov_y_mean_deg": float(np.mean(pred_fov_y)),
        "ground_truth_fov_x_deg": float(gt_fov_x),
        "ground_truth_fov_y_deg": float(gt_fov_y),
    }


def finite_or_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_or_none(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
