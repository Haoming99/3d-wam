import numpy as np

from calvin_vggt_eval.calibration import make_transform
from calvin_vggt_eval.metrics import (
    evaluate_depth_sequence,
    evaluate_pose_sequence,
    umeyama_alignment,
)


def test_depth_scale_alignment_recovers_constant_scale():
    ground_truth = np.full((2, 8, 8), 2.0, dtype=np.float32)
    prediction = np.full((2, 4, 4), 1.0, dtype=np.float32)
    metrics, aligned, scale = evaluate_depth_sequence(ground_truth, prediction, far_plane=10.0)
    np.testing.assert_allclose(scale, 2.0)
    np.testing.assert_allclose(aligned, ground_truth)
    np.testing.assert_allclose(metrics["scale_aligned"]["abs_rel"], 0.0)


def test_umeyama_recovers_similarity():
    source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    target = (2.5 * (rotation @ source.T)).T + np.array([1.0, -2.0, 0.5])
    scale, recovered_rotation, translation = umeyama_alignment(source, target)
    np.testing.assert_allclose(scale, 2.5)
    np.testing.assert_allclose(recovered_rotation, rotation, atol=1e-12)
    np.testing.assert_allclose(translation, [1.0, -2.0, 0.5], atol=1e-12)


def test_pose_metrics_are_zero_after_similarity_alignment():
    gt_c2w = []
    pred_c2w = []
    global_rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for index in range(5):
        gt = make_transform(np.eye(3), np.array([0.1 * index, 0.02 * index, 0.0]))
        pred_center = global_rotation.T @ ((gt[:3, 3] - np.array([0.3, -0.2, 0.1])) / 2.0)
        pred_rotation = global_rotation.T @ gt[:3, :3]
        pred = make_transform(pred_rotation, pred_center)
        gt_c2w.append(gt)
        pred_c2w.append(pred)
    gt_w2c = np.linalg.inv(np.stack(gt_c2w))[:, :3, :]
    pred_w2c = np.linalg.inv(np.stack(pred_c2w))[:, :3, :]
    metrics, _ = evaluate_pose_sequence(pred_w2c, gt_w2c, depth_scale=2.0)
    assert metrics["ate_rmse_m_sim3"] < 1e-10
    assert metrics["orientation_mean_deg_gauge_aligned"] < 2e-6
