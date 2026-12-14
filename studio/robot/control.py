"""20 Hz control shared by a policy and an operator within one continuous episode.

Motion never restarts by itself: the operator takes over at any moment, also while the policy
is inferring, and the policy continues only after an explicit hand-back.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
from typing import Any, Callable, Protocol

import numpy as np

from studio.robot.motion import rotation_from_rotvec
from studio.robot.recorder import RobotRecorder


class Robot(Protocol):
    def hold(self) -> dict[str, Any]: ...
    def command(self, action) -> tuple[np.ndarray, bool, dict[str, Any]]: ...


class Operator(Protocol):
    def moving(self) -> bool: ...  # deliberate motion that should take control
    def engage(self, gripper: float) -> None: ...
    def action(self, state: dict[str, Any]) -> np.ndarray: ...


class Requests:
    """Operator decisions arriving from the web page while the loop runs."""

    def __init__(self, stop: threading.Event | None = None):
        self._lock = threading.Lock()
        self._owner: str | None = None
        self._outcome: str | None = None
        self._stop = stop or threading.Event()

    @property
    def outcome(self) -> str | None:  # success | failure | stopped
        with self._lock:
            return self._outcome or ("stopped" if self._stop.is_set() else None)

    def take_over(self) -> None:
        with self._lock:
            self._owner = "human"

    def hand_back(self) -> None:
        with self._lock:
            self._owner = "policy"

    def finish(self, outcome: str) -> None:
        with self._lock:
            # The first decision counts: a label is not lost to a later stop.
            self._outcome = self._outcome or outcome

    def pop_owner(self) -> str | None:
        with self._lock:
            owner, self._owner = self._owner, None
            return owner


class SpaceMouseOperator:
    """The calibrated SpaceMouse of the platform, armed for one robot session."""

    def __init__(self, service, session_id: str, *, threshold: float, scale):
        self.service, self.session_id = service, session_id
        self.threshold, self.scale = threshold, np.asarray(scale, dtype=np.float64)
        self._released = True

    def moving(self) -> bool:
        snapshot = self.service.snapshot(self.session_id)  # raises when the device is lost
        deflection = 0.0 if snapshot.stale else float(np.abs(snapshot.corrected_axes).max())
        # After a hand-back the cap must return to rest before it can take over again;
        # otherwise the hand still on it would cancel the hand-back at once.
        if not self._released:
            self._released = deflection < self.threshold
            return False
        return deflection >= self.threshold

    def engage(self, gripper: float) -> None:
        self.service.engage(self.session_id, gripper)

    def release(self) -> None:
        self._released = False

    def action(self, state: dict[str, Any]) -> np.ndarray:
        from studio.devices.spacemouse_motion import tool_command_to_world

        snapshot = self.service.snapshot(self.session_id)
        action = np.asarray(snapshot.action, dtype=np.float32)
        if snapshot.control_frame == "tool" and action[:6].any():
            # The simulated grip_site is the Franka end-effector frame turned -90° about z.
            tool = np.asarray(state["rotation"]) @ rotation_from_rotvec([0, 0, -np.pi / 2])
            action, _ = tool_command_to_world(action, tool, self.scale)
        return action


@dataclass(frozen=True)
class SharedControlResult:
    reason: str  # success | failure | stopped | max_steps
    step_times: list[float]
    policy_queries: int
    takeovers: int


def run_shared_control(*, robot: Robot, operator: Operator, requests: Requests, recorder: RobotRecorder,
                       observe: Callable[[dict[str, Any]], dict[str, np.ndarray]],
                       policy: Callable[[dict[str, np.ndarray]], np.ndarray],
                       process_action: Callable[[np.ndarray], np.ndarray],
                       max_steps: int, open_loop_steps: int, hz: int,
                       on_step: Callable[[str, RobotRecorder], None] = lambda owner, recorder: None,
                       clock: Callable[[], float] = time.monotonic,
                       sleep: Callable[[float], None] = time.sleep) -> SharedControlResult:
    """Run until the operator ends the episode or ``max_steps`` actions are recorded.

    Each 50 ms tick reads the arm, records the transition of the previous action, then sends at
    most one new action. Inference runs in its own thread; the arm holds its target meanwhile.
    """
    period = 1.0 / hz
    owner, gripper = "policy", -1.0
    queue: deque[np.ndarray] = deque()
    pending: Future | None = None
    sent: tuple | None = None
    step_times: list[float] = []
    queries = takeovers = 0

    def measure() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        state = {**robot.hold(), "wall_time": clock()}
        return state, observe(state)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot-policy") as executor:
        state, observation = measure()
        recorder.record_initial(state, observation)
        on_step(owner, recorder)
        tick = clock()
        while True:
            # The next tick follows the schedule, or starts now after a late one (no catch-up).
            tick = max(tick + period, clock())
            if tick > clock():
                sleep(tick - clock())
            if sent is not None:
                state, observation = measure()
                raw, executed, limited, source = sent
                recorder.record_transition(state, observation, raw, executed, 0.0, False, action_source=source)
                recorder.limited.append(limited)
                sent = None
                on_step(owner, recorder)
            else:
                state = robot.hold()
            if requests.outcome is not None:
                return SharedControlResult(requests.outcome, step_times, queries, takeovers)
            if recorder.action_count >= max_steps:
                return SharedControlResult("max_steps", step_times, queries, takeovers)

            wanted = requests.pop_owner()
            if owner == "policy" and (wanted == "human" or operator.moving()):
                owner, pending, takeovers = "human", None, takeovers + 1
                queue.clear()
                operator.engage(gripper)
                on_step(owner, recorder)
            elif owner == "human" and wanted == "policy":
                owner = "policy"
                operator.release()
                on_step(owner, recorder)

            if owner == "human":
                raw = np.asarray(operator.action(state), dtype=np.float32)
                action, source = raw, "human"
            else:
                if not queue:
                    if pending is None:
                        pending = executor.submit(policy, observation)
                    if not pending.done():
                        continue
                    chunk, pending = np.asarray(pending.result(), dtype=np.float32), None
                    if chunk.ndim != 2 or chunk.shape[1] != 7 or len(chunk) < open_loop_steps or not np.isfinite(chunk).all():
                        raise ValueError(f"Invalid policy chunk {chunk.shape}; execution needs {open_loop_steps} actions")
                    recorder.record_inference(recorder.action_count, chunk)
                    queue.extend(chunk[:open_loop_steps])
                    queries += 1
                raw = queue.popleft()
                action, source = np.asarray(process_action(raw), dtype=np.float32), "policy"
            step_times.append(clock())
            executed, limited, _ = robot.command(action)
            gripper = float(np.sign(executed[6])) or gripper
            sent = raw, executed, limited, source
