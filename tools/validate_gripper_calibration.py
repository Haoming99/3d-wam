from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from calvin_vggt_eval.calibration import gripper_camera_to_world, make_transform


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frame",
        type=Path,
        default=Path(
            "/scratch/haoming6/calvin/dataset/task_ABC_D/validation/episode_0000040.npz"
        ),
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=PROJECT_ROOT / "calvin/calvin_env/data/franka_panda/panda_longer_finger.urdf",
    )
    args = parser.parse_args()

    with np.load(args.frame) as data:
        robot_obs = np.asarray(data["robot_obs"], dtype=np.float64)

    client = p.connect(p.DIRECT)
    try:
        robot = p.loadURDF(
            str(args.urdf.resolve()),
            basePosition=[-0.34, -0.46, 0.24],
            baseOrientation=[0.0, 0.0, 0.0, 1.0],
            useFixedBase=True,
            physicsClientId=client,
        )
        for joint_index, value in enumerate(robot_obs[7:14]):
            p.resetJointState(robot, joint_index, float(value), physicsClientId=client)
        p.stepSimulation(physicsClientId=client)

        links = {
            p.getJointInfo(robot, index, physicsClientId=client)[12].decode("utf-8"): index
            for index in range(p.getNumJoints(robot, physicsClientId=client))
        }
        link_position, link_quaternion = p.getLinkState(
            robot,
            links["gripper_cam"],
            computeForwardKinematics=True,
            physicsClientId=client,
        )[:2]
        world_from_link = make_transform(
            Rotation.from_quat(link_quaternion).as_matrix(),
            np.asarray(link_position),
        )
        link_from_optical = np.array(
            [
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        )
        expected = world_from_link.copy()
        expected[:3, :3] = world_from_link[:3, :3] @ link_from_optical
        recovered = gripper_camera_to_world(robot_obs)

        translation_error = np.linalg.norm(expected[:3, 3] - recovered[:3, 3])
        rotation_delta = expected[:3, :3].T @ recovered[:3, :3]
        rotation_error_deg = np.rad2deg(
            np.arccos(np.clip((np.trace(rotation_delta) - 1.0) / 2.0, -1.0, 1.0))
        )
        print(f"translation error: {translation_error:.9f} m")
        print(f"rotation error:    {rotation_error_deg:.9f} deg")
        # The released frame stores rounded TCP and joint observations from the
        # original serialized simulation. Replaying only the joint values with
        # the current URDF leaves a small residual; the camera-to-TCP rigid
        # transform itself should agree within 2 mm / 0.2 degrees.
        if translation_error > 2e-3 or rotation_error_deg > 0.2:
            raise SystemExit("Calibration validation failed")
        print("Calibration validation passed")
    finally:
        p.disconnect(client)


if __name__ == "__main__":
    main()
