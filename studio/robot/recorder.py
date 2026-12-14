"""One continuous robot episode in the trajectory format of the platform."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sim.recording import TrajectoryRecorder, quaternion_to_axis_angle


@dataclass
class RobotRecorder(TrajectoryRecorder):
    """``env_action`` is what the arm executed within its limits; ``raw_action`` what was asked.

    ``time_seconds`` stays on the 20 Hz control grid: the arm rests while the policy infers, as
    simulated time does. ``wall_time_seconds`` keeps the real clock of every state.
    """

    joint_positions: list[np.ndarray] = field(default_factory=list)
    target_positions: list[np.ndarray] = field(default_factory=list)
    wrenches: list[np.ndarray] = field(default_factory=list)
    wall_times: list[float] = field(default_factory=list)
    limited: list[bool] = field(default_factory=list)

    def _append_state(self, env: Any, observation: dict[str, Any]) -> None:
        """``env`` carries the measured robot state of this observation."""
        quaternion = np.asarray(observation["robot0_eef_quat"], dtype=np.float64)
        self.eef_positions.append(np.asarray(observation["robot0_eef_pos"], dtype=np.float64).copy())
        self.eef_quaternions.append(quaternion.copy())
        self.eef_axis_angles.append(quaternion_to_axis_angle(quaternion))
        self.gripper_qpos.append(np.asarray(observation["robot0_gripper_qpos"], dtype=np.float64).copy())
        self.agentview_images.append(np.asarray(observation["agentview_image"], dtype=np.uint8).copy())
        self.wrist_images.append(np.asarray(observation["robot0_eye_in_hand_image"], dtype=np.uint8).copy())
        self.joint_positions.append(np.asarray(env["joints"], dtype=np.float64).copy())
        self.target_positions.append(np.asarray(env.get("target_position", env["position"]), dtype=np.float64).copy())
        self.wrenches.append(np.asarray(env["wrench"], dtype=np.float64).copy())
        self.wall_times.append(float(env["wall_time"]))

    @property
    def human_action_count(self) -> int:
        return sum(source == "human" for source in self.action_sources)

    @property
    def handoff_steps(self) -> list[int]:
        """Actions at which control changed hands."""
        return [index for index in range(1, self.action_count)
                if self.action_sources[index] != self.action_sources[index - 1]]

    def mark_success(self, steps: int) -> bool:
        """Label the last ``steps`` states as done: the operator confirms success afterwards."""
        if self.action_count < steps:
            return False
        self.dones[-steps:] = [True] * steps
        return True

    def arrays(self) -> dict[str, np.ndarray]:
        result = super().arrays()
        if len(self.limited) != self.action_count or len(self.wall_times) != self.state_count:
            raise ValueError("Robot recording arrays have inconsistent lengths")
        wall = np.asarray(self.wall_times, dtype=np.float64)
        return {**result, "action_limited": np.asarray(self.limited, dtype=np.bool_),
                "robot_joint_position": np.stack(self.joint_positions),
                "robot_target_position": np.stack(self.target_positions),
                "robot_external_wrench": np.stack(self.wrenches),
                "wall_time_seconds": wall - wall[0]}
