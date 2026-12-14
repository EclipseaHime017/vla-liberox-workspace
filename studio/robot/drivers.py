"""Franka Panda through franky, libfranka's native Cartesian motion generation.

Runs only on the control machine. franky is imported when the arm is opened; its names follow
the franky 2.1 documentation.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Protocol

import numpy as np

from studio.robot.config import RobotConfig
from studio.robot.motion import quaternion_from_rotation

# Panda (FER) joint limits from the manufacturer's specification.
PANDA_JOINTS = {
    "velocity": [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61],
    "acceleration": [15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0],
    "jerk": [7500.0, 3750.0, 5000.0, 6250.0, 7500.0, 10000.0, 10000.0],
}


class ArmFault(RuntimeError):
    """The arm stopped itself (reflex, limit, lost connection); an operator must recover it."""


class ArmDriver(Protocol):
    def state(self) -> dict[str, Any]: ...  # position, rotation, joints, gripper_width, wrench
    def move_to(self, position: np.ndarray, rotation: np.ndarray) -> None: ...  # returns at once
    def set_gripper(self, closed: bool) -> None: ...  # returns at once
    def home(self) -> None: ...  # blocks until the arm is at its start posture
    def stop(self) -> None: ...
    def recover(self) -> None: ...
    def close(self) -> None: ...


class FrankaHand:
    """Gripper commands take up to a second, so one thread owns the gripper."""

    def __init__(self, gripper, settings: dict[str, float]):
        self.gripper, self.settings = gripper, settings
        self.width = float(gripper.width)
        self.error: str | None = None
        self._closed: bool | None = None
        self._changed, self._stop = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="franka-hand")
        self._thread.start()

    def set(self, closed: bool) -> None:
        if closed != self._closed:
            self._closed = closed
            self._changed.set()

    def _run(self) -> None:
        pending = None
        while not self._stop.is_set():
            try:
                if self._changed.is_set():
                    self._changed.clear()
                    if pending is not None and not pending.wait(0):
                        self.gripper.stop()
                    if self._closed:
                        # Any object width counts as a grasp; an empty grasp simply closes.
                        pending = self.gripper.grasp_async(0.0, self.settings["speed"], self.settings["force"],
                                                           epsilon_inner=0.08, epsilon_outer=0.08)
                    else:
                        pending = self.gripper.move_async(self.settings["open_width"], self.settings["speed"])
                self.width = float(self.gripper.width)
                self.error = None
            except Exception as exc:  # reported with the next state; the arm keeps its own safety
                self.error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(0.02)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


class FrankyDriver:
    def __init__(self, config: RobotConfig):
        import franky

        self.franky, self.config = franky, config
        address = config.raw["server"]["robot_ip"]
        if not address:
            raise ValueError("Set server.robot_ip in configs/devices/local/franka.yaml")
        # The default realtime setting refuses to connect from a kernel without real-time support.
        self.robot = franky.Robot(address)
        self.robot.relative_dynamics_factor = 1.0
        for group, values in config.raw["dynamics"].items():
            for name, value in values.items():
                getattr(self.robot, f"{group}_{name}_limit").set(value)  # validated against Panda maxima
        for name, values in PANDA_JOINTS.items():
            getattr(self.robot, f"joint_{name}_limit").set(values)
        self.hand = FrankaHand(franky.Gripper(address), config.raw["gripper"])

    def _check(self) -> None:
        try:
            self.robot.poll_motion()  # raises what stopped an asynchronous motion
        except Exception as exc:
            raise ArmFault(f"{type(exc).__name__}: {exc}") from exc

    def state(self) -> dict[str, Any]:
        self._check()
        state = self.robot.state
        pose = np.asarray(state.O_T_EE.matrix if hasattr(state.O_T_EE, "matrix") else state.O_T_EE, dtype=np.float64)
        if pose.shape == (16,):
            pose = pose.reshape(4, 4, order="F")  # libfranka stores poses column by column
        return {"position": pose[:3, 3], "rotation": pose[:3, :3], "joints": np.asarray(state.q, dtype=np.float64),
                "gripper_width": self.hand.width, "gripper_error": self.hand.error,
                "wrench": np.asarray(state.O_F_ext_hat_K, dtype=np.float64)}

    def move_to(self, position, rotation) -> None:
        target = self.franky.Affine(np.asarray(position), quaternion_from_rotation(rotation))
        try:
            self.robot.move(self.franky.CartesianMotion(target), asynchronous=True)
        except Exception as exc:
            raise ArmFault(f"{type(exc).__name__}: {exc}") from exc

    def set_gripper(self, closed: bool) -> None:
        self.hand.set(closed)

    def home(self) -> None:
        self.stop()
        try:
            self.robot.relative_dynamics_factor = self.config.raw["home"]["relative_speed"]
            self.robot.move(self.franky.JointMotion(self.config.home_joints.tolist()))
        except Exception as exc:
            raise ArmFault(f"{type(exc).__name__}: {exc}") from exc
        finally:
            self.robot.relative_dynamics_factor = 1.0

    def stop(self) -> None:
        try:
            self.robot.stop()
            self.robot.join_motion(timeout=2)
        except Exception as exc:
            raise ArmFault(f"{type(exc).__name__}: {exc}") from exc

    def recover(self) -> None:
        if not self.robot.recover_from_errors():
            raise ArmFault("Error recovery failed: check the arm, the emergency stop and Desk")

    def close(self) -> None:
        self.hand.close()
        self.stop()


class MockArm:
    """A kinematic arm for development and tests: it follows targets with a short lag."""

    def __init__(self, config: RobotConfig, clock=time.monotonic):
        self.config, self.clock = config, clock
        self.position = np.array([0.4511, 0.0, 0.2544])
        self.rotation = np.diag([1.0, -1.0, -1.0])
        self.target = self.position, self.rotation
        self.width = config.raw["gripper"]["open_width"]
        self.closed = False
        self.fault: str | None = None
        self.commands: list[tuple[np.ndarray, np.ndarray]] = []

    def state(self):
        if self.fault:
            raise ArmFault(self.fault)
        self.position = self.position + 0.6 * (self.target[0] - self.position)
        self.rotation = self.target[1]
        goal = 0.0 if self.closed else self.config.raw["gripper"]["open_width"]
        self.width += float(np.clip(goal - self.width, -0.01, 0.01))
        return {"position": self.position, "rotation": self.rotation, "joints": self.config.home_joints,
                "gripper_width": self.width, "gripper_error": None, "wrench": np.zeros(6)}

    def move_to(self, position, rotation):
        if self.fault:
            raise ArmFault(self.fault)
        self.target = np.asarray(position), np.asarray(rotation)
        self.commands.append(self.target)

    def set_gripper(self, closed):
        self.closed = bool(closed)

    def home(self):
        self.position, self.rotation = np.array([0.4511, 0.0, 0.2544]), np.diag([1.0, -1.0, -1.0])
        self.target = self.position, self.rotation

    def stop(self):
        self.target = self.position, self.rotation

    def recover(self):
        self.fault = None

    def close(self):
        pass
