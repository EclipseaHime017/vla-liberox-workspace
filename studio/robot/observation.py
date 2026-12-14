"""Robot state and camera frames as the observation the policies were trained on."""
from __future__ import annotations

from typing import Any

import numpy as np

from studio.robot.motion import quaternion_from_rotation

# q and -q are the same orientation but give different axis-angle vectors, which policies read.
# Simulation stays on the branch of its start posture (gripper pointing down).
REFERENCE_QUATERNION = np.array([1.0, 0.0, 0.0, 0.0])


def end_effector(position, rotation, proprioception: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Franka O_T_EE in the robot base frame -> simulation's position and (x, y, z, w) quaternion."""
    rotation = np.asarray(rotation, dtype=np.float64)
    position = (np.asarray(proprioception["base_position"], dtype=np.float64) + np.asarray(position, dtype=np.float64)
                + rotation @ np.asarray(proprioception["tool_offset"], dtype=np.float64))
    quaternion = quaternion_from_rotation(rotation)
    return position, quaternion if quaternion @ REFERENCE_QUATERNION >= 0 else -quaternion


def policy_observation(state: dict[str, Any], frames: dict[str, np.ndarray],
                       proprioception: dict[str, Any]) -> dict[str, np.ndarray]:
    """``state``: measured position, rotation and gripper width; ``frames``: upright RGB images."""
    position, quaternion = end_effector(state["position"], state["rotation"], proprioception)
    half_width = float(state["gripper_width"]) / 2
    return {
        "robot0_eef_pos": position,
        "robot0_eef_quat": quaternion,
        "robot0_gripper_qpos": np.array([half_width, -half_width]),
        # Simulation frames are stored bottom row first; every consumer orients them from there.
        "agentview_image": np.ascontiguousarray(frames["agentview"][::-1]),
        "robot0_eye_in_hand_image": np.ascontiguousarray(frames["wrist"][::-1]),
    }
