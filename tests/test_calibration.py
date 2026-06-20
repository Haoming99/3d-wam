import numpy as np

from calvin_vggt_eval.calibration import (
    CameraConfig,
    gripper_camera_to_world,
    intrinsics_from_vertical_fov,
    static_camera_to_world,
)


def test_static_camera_axes_are_orthonormal_and_forward_points_at_target():
    config = CameraConfig(
        name="static",
        width=200,
        height=200,
        fov_y_deg=10.0,
        near=0.01,
        far=10.0,
        look_from=(2.0, -1.0, 1.5),
        look_at=(0.0, 0.0, 0.5),
        up_vector=(0.0, 0.0, 1.0),
    )
    pose = static_camera_to_world(config)
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
    expected_forward = np.asarray(config.look_at) - np.asarray(config.look_from)
    expected_forward /= np.linalg.norm(expected_forward)
    np.testing.assert_allclose(pose[:3, 2], expected_forward, atol=1e-12)


def test_intrinsics_match_vertical_fov():
    config = CameraConfig("camera", 200, 200, 75.0, 0.01, 2.0)
    intrinsics = intrinsics_from_vertical_fov(config, (512, 512))
    recovered_fov = 2.0 * np.arctan(256.0 / intrinsics[1, 1])
    np.testing.assert_allclose(np.rad2deg(recovered_fov), 75.0)


def test_gripper_pose_is_rigid():
    robot_obs = np.zeros(15)
    pose = gripper_camera_to_world(robot_obs)
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(pose[:3, :3]), 1.0, atol=1e-12)
