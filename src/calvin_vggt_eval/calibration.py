from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


@dataclass(frozen=True)
class CameraConfig:
    name: str
    width: int
    height: int
    fov_y_deg: float
    near: float
    far: float
    look_from: tuple[float, float, float] | None = None
    look_at: tuple[float, float, float] | None = None
    up_vector: tuple[float, float, float] | None = None


def load_camera_configs(split_root: str | Path) -> dict[str, CameraConfig]:
    config_path = Path(split_root) / ".hydra" / "merged_config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"CALVIN merged camera config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    result: dict[str, CameraConfig] = {}
    for name in ("static", "gripper"):
        camera = config["cameras"][name]
        result[name] = CameraConfig(
            name=name,
            width=int(camera["width"]),
            height=int(camera["height"]),
            fov_y_deg=float(camera["fov"]),
            near=float(camera["nearval"]),
            far=float(camera["farval"]),
            look_from=_optional_tuple(camera.get("look_from")),
            look_at=_optional_tuple(camera.get("look_at")),
            up_vector=_optional_tuple(camera.get("up_vector")),
        )
    return result


def _optional_tuple(value) -> tuple[float, float, float] | None:
    if value is None:
        return None
    return tuple(float(item) for item in value)


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError("Cannot normalize a near-zero vector")
    return vector / norm


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def intrinsics_from_vertical_fov(config: CameraConfig, output_hw: tuple[int, int] | None = None) -> np.ndarray:
    height, width = output_hw if output_hw is not None else (config.height, config.width)
    focal = height / (2.0 * np.tan(np.deg2rad(config.fov_y_deg) / 2.0))
    intrinsics = np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return intrinsics


def static_camera_to_world(config: CameraConfig) -> np.ndarray:
    if config.look_from is None or config.look_at is None or config.up_vector is None:
        raise ValueError("Static camera config is missing look_from/look_at/up_vector")

    eye = np.asarray(config.look_from, dtype=np.float64)
    forward = normalize(np.asarray(config.look_at, dtype=np.float64) - eye)
    requested_up = normalize(np.asarray(config.up_vector, dtype=np.float64))
    right = normalize(np.cross(forward, requested_up))
    corrected_up = normalize(np.cross(right, forward))

    # OpenCV camera coordinates: +x right, +y down, +z forward.
    rotation_camera_to_world = np.column_stack((right, -corrected_up, forward))
    return make_transform(rotation_camera_to_world, eye)


def static_world_to_camera(config: CameraConfig) -> np.ndarray:
    return invert_transform(static_camera_to_world(config))


def gripper_camera_to_world(robot_obs: np.ndarray) -> np.ndarray:
    """Recover the CALVIN gripper optical pose from the recorded TCP pose.

    `robot_obs[:3]` and `robot_obs[3:6]` are the world-frame position and
    roll/pitch/yaw of the fixed TCP link. The camera and TCP are both fixed
    children of `panda_hand`, so no simulator replay or joint-angle FK is
    needed.
    """

    robot_obs = np.asarray(robot_obs, dtype=np.float64)
    if robot_obs.shape[-1] < 6:
        raise ValueError(f"Expected robot_obs with at least 6 values, got {robot_obs.shape}")

    world_from_tcp = make_transform(
        Rotation.from_euler("xyz", robot_obs[3:6]).as_matrix(),
        robot_obs[:3],
    )
    hand_from_tcp = make_transform(np.eye(3), np.array([0.0, 0.0, 0.14]))
    world_from_hand = world_from_tcp @ invert_transform(hand_from_tcp)

    hand_from_camera_link = make_transform(
        Rotation.from_euler("xyz", np.array([1.3, 0.0, -1.57])).as_matrix(),
        np.array([-0.1, 0.0, 0.0]),
    )
    world_from_camera_link = world_from_hand @ hand_from_camera_link

    # GripperCamera.render looks along link +Y and uses link -Z as image up.
    # Therefore OpenCV optical axes expressed in the camera-link frame are:
    # x(right)=-X_link, y(down)=+Z_link, z(forward)=+Y_link.
    camera_link_from_optical = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    world_from_optical = world_from_camera_link.copy()
    world_from_optical[:3, :3] = world_from_camera_link[:3, :3] @ camera_link_from_optical
    return world_from_optical


def gripper_world_to_camera(robot_obs: np.ndarray) -> np.ndarray:
    return invert_transform(gripper_camera_to_world(robot_obs))


def ground_truth_extrinsics(
    camera_name: str,
    robot_observations: np.ndarray,
    camera_configs: dict[str, CameraConfig],
) -> np.ndarray:
    if camera_name == "static":
        pose = static_world_to_camera(camera_configs["static"])
        return np.repeat(pose[None, :3, :], len(robot_observations), axis=0)
    if camera_name == "gripper":
        return np.stack([gripper_world_to_camera(obs)[:3, :] for obs in robot_observations])
    raise KeyError(f"Unsupported camera: {camera_name}")
