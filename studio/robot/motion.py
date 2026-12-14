"""End-effector targets from normalized actions, within the configured motion limits.

NumPy only: the control machine applies these limits to every command it receives.
"""
from __future__ import annotations

import math

import numpy as np

from studio.robot.config import Limits


def rotation_from_rotvec(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


def quaternion_from_rotation(rotation) -> np.ndarray:
    """(x, y, z, w) with w >= 0, choosing the numerically largest component."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = np.trace(m)
    options = np.array([m[0, 0], m[1, 1], m[2, 2], trace])
    index = int(np.argmax(options))
    q = np.empty(4)
    if index == 3:
        q[:] = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], 1 + trace
    else:
        i, j, k = index, (index + 1) % 3, (index + 2) % 3
        q[i] = 1 - trace + 2 * m[i, i]
        q[j], q[k] = m[j, i] + m[i, j], m[k, i] + m[i, k]
        q[3] = m[k, j] - m[j, k]
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def rotation_from_quaternion(quaternion) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-3:
        raise ValueError("Expected a unit (x, y, z, w) quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec_from_rotation(rotation) -> np.ndarray:
    q = quaternion_from_rotation(rotation)
    sine = float(np.linalg.norm(q[:3]))
    return np.zeros(3) if sine < 1e-12 else q[:3] * (2 * math.atan2(sine, q[3]) / sine)


def _shorten(vector: np.ndarray, maximum: float) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    return vector if length <= maximum else vector * (maximum / length)


def validate_action(action) -> np.ndarray:
    value = np.asarray(action, dtype=np.float64)
    if value.shape != (7,) or not np.isfinite(value).all() or np.abs(value).max() > 1.0001:
        raise ValueError("A robot action is seven finite numbers in [-1, 1]")
    return value


def next_target(action, target: tuple, measured: tuple, limits: Limits) -> tuple[tuple, np.ndarray, bool]:
    """Advance the commanded pose by one action.

    Poses are (position, rotation matrix) in the robot base frame; rotation increments act in
    that frame, like simulation's OSC_POSE. Returns the new target, the action it executes in
    the same normalized units, and whether a limit changed the motion.
    """
    action = validate_action(action)
    (position, rotation), (measured_position, measured_rotation) = target, measured
    # Step size, then distance to the measured arm, then the step size again: following the arm
    # back to the allowed distance must not move the target faster than a command may.
    wanted = position + _shorten(action[:3] * limits.translation_scale, limits.translation_step)
    wanted = measured_position + _shorten(wanted - measured_position, limits.translation_lead)
    wanted = position + _shorten(wanted - position, limits.translation_step)
    # A target that starts outside the box may stay or return, never move further out.
    new_position = np.clip(wanted, np.minimum(limits.workspace_min, position),
                           np.maximum(limits.workspace_max, position))

    turn = _shorten(action[3:6] * limits.rotation_scale, limits.rotation_step)
    lead = rotvec_from_rotation(rotation_from_rotvec(turn) @ rotation @ measured_rotation.T)
    wanted_rotation = rotation_from_rotvec(_shorten(lead, limits.rotation_lead)) @ measured_rotation
    turn = _shorten(rotvec_from_rotation(wanted_rotation @ rotation.T), limits.rotation_step)
    new_rotation = rotation_from_rotvec(turn) @ rotation

    executed = np.r_[(new_position - position) / limits.translation_scale, turn / limits.rotation_scale, action[6]]
    limited = not np.allclose(executed[:6], action[:6], rtol=0, atol=1e-6)
    if not limited:
        executed = action.copy()  # exact, without the round trip through the pose
    return (new_position, new_rotation), executed, limited
