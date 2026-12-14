"""Robot sessions of the platform: connection, shared control and saving one episode."""
from __future__ import annotations

from datetime import datetime
import logging
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from sim.control import confirmed_success_step, success_confirm_steps
from studio.domain.run import ACTIVE_STATES, SimulationSession, utc_now
from studio.exceptions import ConflictError
from studio.robot.cameras import CameraPair
from studio.robot.checks import check_arm, check_cameras
from studio.robot.client import RobotClient, RobotError
from studio.robot.config import CAMERAS, RobotConfig, load_robot_config
from studio.robot.control import Requests, SpaceMouseOperator, run_shared_control
from studio.robot.observation import policy_observation
from studio.robot.recorder import RobotRecorder
from studio.robot.tasks import TASKS, add_real_task, load_real_tasks, remove_real_task
from studio.storage.files import atomic_write_json, safe_artifacts

LOGGER = logging.getLogger(__name__)


class RobotSessionService:
    """One robot, one operator. Runs share the manager's records, policy and GPU lease."""

    def __init__(self, manager, *, datasets=None, load_config: Callable[[], RobotConfig] = load_robot_config,
                 tasks_file: Path = TASKS, client_factory=RobotClient, camera_factory=CameraPair):
        self.manager, self.datasets = manager, datasets
        self.load_config, self.tasks_file = load_config, tasks_file
        self.client_factory, self.camera_factory = client_factory, camera_factory
        self.lock = threading.RLock()
        self.config: RobotConfig | None = None
        self.client = None
        self.cameras = None
        self.record: SimulationSession | None = None
        self.requests: Requests | None = None
        self.begin_event = threading.Event()
        self.robot_state: dict[str, Any] | None = None
        self.camera_error: str | None = None
        self.preview: tuple[bytes | None, int] = (None, 0)
        self._preview_stop: threading.Event | None = None

    # Tasks ----------------------------------------------------------------------------------

    def tasks(self) -> list[dict[str, Any]]:
        """For the task selectors, which stay usable when the file is broken; ``task_list`` reports the reason."""
        try:
            return list(load_real_tasks(self.tasks_file).values())
        except (OSError, ValueError) as exc:
            LOGGER.warning("Real-robot tasks are unavailable: %s", exc)
            return []

    def _recordings(self) -> dict[str, list[str]]:
        """The prompt of every real recording, by task ID."""
        prompts: dict[str, list[str]] = {}
        for run in self.manager.list_sessions():
            if run.get("platform") == "real":
                prompts.setdefault(str(run.get("task_id")), []).append(str(run.get("task")))
        return prompts

    def task_list(self) -> list[dict[str, Any]]:
        recordings = self._recordings()
        return [{"task_id": task["task_id"], "label": task["family_label"], "prompt": task["prompt"],
                 "recordings": len(recordings.get(task["task_id"], ()))}
                for task in load_real_tasks(self.tasks_file).values()]

    def create_task(self, prompt: str, label: str = "") -> list[dict[str, Any]]:
        with self.lock:
            add_real_task(prompt, label, self.tasks_file,
                          {task_id: set(prompts) for task_id, prompts in self._recordings().items()})
        return self.task_list()

    def delete_task(self, task_id: str) -> list[dict[str, Any]]:
        with self.lock:
            if count := len(self._recordings().get(task_id, ())):
                raise ConflictError(f"这个任务已有 {count} 条记录，不能删除", code="TASK_HAS_RECORDINGS")
            remove_real_task(task_id, self.tasks_file)
        return self.task_list()

    # Connection -----------------------------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.record is not None and self.record.status in ACTIVE_STATES

    def _require_idle(self) -> None:
        if self.active:
            raise ConflictError("真机正在运行，请先结束当前回合", code="ROBOT_SESSION_ACTIVE")

    def _require_client(self):
        if self.client is None or self.client.closed:
            raise ConflictError("请先连接机械臂", code="ROBOT_NOT_CONNECTED")
        return self.client

    def connect(self) -> dict[str, Any]:
        with self.lock:
            self._require_idle()
            self._disconnect()
            config = self.load_config()
            client = self.client_factory(config)
            try:
                cameras = self.camera_factory(config.raw["cameras"])
            except BaseException:
                client.close()
                raise
            try:
                cameras.wait_ready()
            except BaseException:
                cameras.close()
                client.close()
                raise
            self.config, self.client, self.cameras = config, client, cameras
            self._preview_stop = threading.Event()
            threading.Thread(target=self._preview_loop, args=(cameras, self._preview_stop), daemon=True,
                             name="robot-preview").start()
        return self.status()

    def _disconnect(self) -> None:
        if self._preview_stop is not None:
            self._preview_stop.set()
        for resource in (self.client, self.cameras):
            if resource is not None:
                resource.close()
        self.client = self.cameras = self._preview_stop = self.robot_state = None
        self.preview = None, self.preview[1] + 1

    def disconnect(self) -> dict[str, Any]:
        with self.lock:
            self._require_idle()
            self._disconnect()
        return self.status()

    def close(self) -> None:
        with self.lock:
            record = self.record if self.active else None
            if record is not None:
                record.stop_event.set()
        if record is not None and record.thread is not None:
            record.thread.join(timeout=30)
        with self.lock:
            self._disconnect()

    def _preview_loop(self, cameras, stop: threading.Event) -> None:
        import cv2

        while not stop.wait(1 / 15):
            try:
                frames = cameras.latest()
                image = np.concatenate([frames["agentview"], frames["wrist"]], axis=1)
                ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    self.preview = encoded.tobytes(), self.preview[1] + 1
                self.camera_error = None
            except Exception as exc:
                self.camera_error = str(exc)

    def operate(self, operation: str) -> dict[str, Any]:
        """Recover the arm or drive it to its start posture between episodes."""
        if operation not in ("home", "recover", "disable"):
            raise ValueError(f"Unknown robot operation: {operation}")
        with self.lock:
            self._require_idle()
            self.robot_state = getattr(self._require_client(), operation)()
        return self.status()

    def check(self, part: str) -> dict[str, Any]:
        """Test the arm connection or the cameras without keeping them open or enabling motion."""
        with self.lock:
            if self.active or (self.client is not None and not self.client.closed):
                raise ConflictError("「真机」页正在使用机械臂和相机，请先断开再测试", code="ROBOT_IN_USE")
            self._disconnect()  # a lost arm connection still holds the cameras
            config = self.load_config()
            if part == "arm":
                items, simulated = check_arm(config, self.client_factory), config.raw["driver"] == "mock"
            elif part == "cameras":
                items = check_cameras(config)
                simulated = "mock" in [config.raw["cameras"][name]["driver"] for name in CAMERAS]
            else:
                raise ValueError(f"Unknown robot check: {part}")
        return {"part": part, "simulated": simulated, "ok": all(item["level"] != "error" for item in items),
                "items": items}

    def status(self) -> dict[str, Any]:
        with self.lock:
            error = None
            config = self.config
            if config is None:
                try:
                    config = self.load_config()
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    error = str(exc)
            connected = self.client is not None and not self.client.closed
            if connected and not self.active:
                try:
                    self.robot_state = self.client.state()
                except RuntimeError as exc:
                    error, connected = str(exc), not self.client.closed
            record, state = self.record, self.robot_state if connected else None
            return {
                "connected": connected, "error": error, "camera_error": self.camera_error if connected else None,
                "driver": None if config is None else config.raw["driver"],
                "simulated": None if config is None else config.simulated,
                "limits": None if config is None else config.limits.public(),
                "state": None if state is None else {key: value.tolist() if isinstance(value, np.ndarray) else value
                                                     for key, value in state.items()},
                "session": None if record is None else record.public(safe_artifacts(record.output_dir)),
                "success_confirm_steps": success_confirm_steps(),
            }

    # Episode --------------------------------------------------------------------------------

    def start(self, *, task_id: str, policy_id: str, max_steps: int, open_loop_steps: int | None = None) -> dict[str, Any]:
        """Load the policy and wait in READY; the arm moves only after ``begin``."""
        manager = self.manager
        with self.lock:
            self._require_idle()
            self._require_client()
            state = self.client.state()
            if state.get("fault") or state.get("homing"):
                raise ConflictError(state.get("reason") or "机械臂尚未就绪", code="ROBOT_NOT_READY")
            self.cameras.latest()
            tasks = load_real_tasks(self.tasks_file)
            if task_id not in tasks:
                raise ValueError(f"Unknown real-robot task: {task_id}")
            controller = manager._controller_service("spacemouse")
            if controller is None or controller.status()["state"] != "READY":
                raise ConflictError("请先连接并校准 SpaceMouse：没有接管设备时不能启动真机",
                                    code="TAKEOVER_DEVICE_NOT_READY")
            policy = manager._policy_entry(policy_id)
            steps = policy.resolve_open_loop_steps(open_loop_steps)
            manager._validate_session_values(max_steps, steps, 0)
            record = self._new_record(tasks[task_id], policy, max_steps, steps)
            coordinator = getattr(manager, "work_queue", None)
            lease = None
            try:
                # Never queued: a robot must not start when nobody expects it any more.
                lease = None if coordinator is None else coordinator.immediate_lease()
                record.resource_owned = lease is not None
                manager._persist_effective_config(record, policy)
                manager._claim(record)
            except BaseException:
                if lease is not None:
                    lease.close()
                shutil.rmtree(record.output_dir, ignore_errors=True)
                raise
            self.record, self.requests = record, Requests(record.stop_event)
            self.begin_event = threading.Event()
            record.thread = threading.Thread(target=self._run, args=(record, controller, lease), daemon=True,
                                             name=f"robot-{record.id}")
            record.thread.start()
            return record.public(safe_artifacts(record.output_dir))

    def _new_record(self, task: dict[str, Any], policy, max_steps: int, open_loop_steps: int) -> SimulationSession:
        session_id = uuid.uuid4().hex[:12]
        output_dir = (self.manager.ui_config.output_root / task["task_name"]
                      / f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}__{session_id}")
        (output_dir / "episodes" / "episode_000").mkdir(parents=True)
        takeover, raw = self.config.raw["takeover"], self.config.raw
        return SimulationSession(
            id=session_id, kind="original", output_dir=output_dir, max_steps=max_steps, open_loop_steps=open_loop_steps,
            platform="real", control_mode="shared", control_owner="hold", status="LOADING", branchable=False,
            policy_id=policy.policy_id, policy_label=policy.label, policy_family=getattr(policy, "family", None),
            policy_base_checkpoint=policy.base_checkpoint,
            policy_overlay=None if policy.manifest is None else str(policy.manifest),
            policy_compatibility_sha256=policy.compatibility_sha256,
            policy_content_sha256=getattr(policy, "content_sha256", None),
            task_id=task["task_id"], task_level=task["level"], task_name=task["task_name"], task_prompt=task["prompt"],
            root_session_id=session_id, manual_source="spacemouse",
            manual_translation_gain=float(takeover["translation_gain"]), manual_rotation_gain=float(takeover["rotation_gain"]),
            manual_control_frame=getattr(self.manager.spacemouse_config, "control_frame", "world"),
            robot={"arm": "franka_panda", "driver": raw["driver"],
                   "cameras": {name: {key: value for key, value in raw["cameras"][name].items() if key != "serial"}
                               for name in CAMERAS},
                   "simulated": self.config.simulated, "limits": self.config.limits.public(),
                   "proprioception": raw["proprioception"], "success_label": "operator", "takeovers": 0},
        )

    def _session_requests(self) -> Requests:
        if not self.active or self.requests is None:
            raise ConflictError("当前没有正在运行的真机回合", code="NO_ROBOT_SESSION")
        return self.requests

    def begin(self) -> dict[str, Any]:
        with self.lock:
            self._session_requests()
            if self.record.status != "READY":
                raise ConflictError("模型和相机尚未就绪", code="ROBOT_NOT_READY")
            self.begin_event.set()
        return self.status()

    def take_over(self) -> dict[str, Any]:
        self._session_requests().take_over()
        return self.status()

    def hand_back(self) -> dict[str, Any]:
        self._session_requests().hand_back()
        return self.status()

    def finish(self, outcome: str) -> dict[str, Any]:
        if outcome not in ("success", "failure", "stopped"):
            raise ValueError("outcome must be success, failure or stopped")
        with self.lock:
            requests = self._session_requests()
            if outcome == "success" and self.record.action_count < success_confirm_steps():
                raise ConflictError(f"至少执行 {success_confirm_steps()} 步后才能标记成功", code="EPISODE_TOO_SHORT")
            requests.finish(outcome)
            self.begin_event.set()  # also leaves READY without moving
        return self.status()

    def _run(self, record: SimulationSession, controller, lease) -> None:
        manager, config, client, cameras = self.manager, self.config, self.client, self.cameras
        requests, recorder = self.requests, RobotRecorder(control_hz=float(config.hz))
        step_times: list[float] = []
        started = time.monotonic()

        def phase(name: str, message: str) -> None:
            with manager.lock:
                record.preparation_phase, record.preparation_message = name, message
                record.preparation_timing[f"{name}_at_seconds"] = time.monotonic() - started
                manager._persist_manifest(record)

        def observe(state: dict[str, Any]) -> dict[str, np.ndarray]:
            self.robot_state = state
            return policy_observation(state, cameras.latest(), config.raw["proprioception"])

        def on_step(owner: str, value: RobotRecorder) -> None:
            with manager.lock:
                record.control_owner = owner
                record.current_step = record.action_count = value.action_count
                record.state_count = value.state_count
                record.human_action_count = value.human_action_count
                record.policy_queries = len(value.inference_query_steps)

        try:
            phase("loading_model", "加载策略模型")
            cached = manager.provider.loaded
            manager.provider.load(record.open_loop_steps, record.policy_id,
                                  expected_content_sha256=record.policy_content_sha256)
            record.preparation_timing["model_load_seconds"] = time.monotonic() - started
            record.preparation_timing["model_cache_hit"] = float(cached)
            recorder.policy_action_codec = manager.provider.metadata().get("recording_action_codec", "vla_adapter_v1")
            controller.arm(record.id, record.manual_translation_gain, record.manual_rotation_gain,
                           control_frame=record.manual_control_frame)
            phase("waiting_operator", "已就绪，等待操作员开始")
            record.preparation_timing["total_seconds"] = time.monotonic() - started
            manager._set_status(record, "READY")
            while not self.begin_event.wait(0.05) and not record.stop_event.is_set():
                pass
            if requests.outcome is not None:
                record.stopped_reason = "cancelled"
                return
            record.preparation_phase, record.preparation_message = "complete", None
            client.enable()
            manager._set_status(record, "RUNNING")
            scale = [config.limits.translation_scale] * 3 + [config.limits.rotation_scale] * 3
            result = run_shared_control(
                robot=client, requests=requests, recorder=recorder, observe=observe,
                operator=SpaceMouseOperator(controller, record.id, scale=scale,
                                            threshold=config.raw["takeover"]["motion_threshold"]),
                policy=lambda observation: manager.provider.predict(observation, record.task_prompt, ()),
                process_action=manager.provider.process_action, max_steps=record.max_steps,
                open_loop_steps=record.open_loop_steps, hz=config.hz, on_step=on_step)
            step_times, record.stopped_reason = result.step_times, result.reason
            record.robot["takeovers"] = result.takeovers
            client.disable()
            if result.reason == "success" and not recorder.mark_success(success_confirm_steps()):
                raise ValueError("The episode is shorter than the success confirmation")
        except Exception as exc:
            record.error = str(exc) if isinstance(exc, RobotError) else f"{type(exc).__name__}: {exc}"
            record.stopped_reason = "error"
            LOGGER.exception("Robot session %s failed", record.id)
        finally:
            try:
                client.disable()
            except Exception as exc:  # the server disables motion itself when the platform is gone
                LOGGER.warning("Could not disable the arm after session %s: %s", record.id, exc)
            try:
                controller.disarm(record.id)
            except Exception as exc:
                LOGGER.warning("SpaceMouse cleanup after session %s failed: %s", record.id, exc)
            try:
                self._save(record, recorder, step_times)
            finally:
                record.resource_owned = False
                with manager.lock:
                    if manager.active_session_id == record.id:
                        manager.active_session_id = None
                if lease is not None:
                    lease.close()
                    manager.work_queue._wake_training_queue()

    def _save(self, record: SimulationSession, recorder: RobotRecorder, step_times: list[float]) -> None:
        import sim.env as direct

        manager, hz = self.manager, self.config.hz
        timing = direct.summarize_control_timing(step_times, hz)
        with manager.lock:
            record.control_owner = None
            record.success_confirm_steps = success_confirm_steps()
            record.success_confirmed_step = confirmed_success_step(recorder.dones, record.success_confirm_steps)
            record.success = any(recorder.dones)
            record.current_step = record.action_count = recorder.action_count
            record.state_count, record.human_action_count = recorder.state_count, recorder.human_action_count
            record.handoff_steps = recorder.handoff_steps
            record.policy_queries = len(recorder.inference_query_steps)
            record.measured_control_hz = timing["measured_control_hz"]
            record.simulated_duration_seconds = recorder.action_count / hz
            record.preparation_phase, record.preparation_message = "postprocessing", "保存轨迹与视频"
            manager._set_status(record, "POSTPROCESSING")
        record.completed_at = utc_now()
        if recorder.action_count:
            try:
                paths = manager.recorder_factory.save(recorder, record.episode_dir / "trajectory",
                                                      self._metadata(record, timing), save_observations=True,
                                                      create_plot=False, save_metadata_json=False)
                record.trajectory = paths["trajectory"]
                self._save_videos(record.episode_dir, recorder, hz)
            except Exception as exc:
                record.error = record.error or f"{type(exc).__name__}: persistence failed: {exc}"
                record.stopped_reason = "error"
                LOGGER.exception("Robot session %s could not be saved", record.id)
        if record.robot["simulated"] and record.trajectory and self.datasets is not None:
            # Labelled before it is complete, so mocked hardware never looks like training data.
            self.datasets.set_test(record.id, True)
        with manager.lock:
            record.status = "ERROR" if record.error else "COMPLETED"
            record.preparation_phase = "failed" if record.error else "completed"
            record.preparation_message = record.error
            atomic_write_json(record.output_dir / "summary.json", manager._summary(record, timing, None, {
                "type": "spacemouse", "translation_gain": record.manual_translation_gain,
                "rotation_gain": record.manual_rotation_gain, "control_frame": record.manual_control_frame}))
            manager._persist_manifest(record)

    @staticmethod
    def _metadata(record: SimulationSession, timing: dict[str, Any]) -> dict[str, Any]:
        public = record.public()
        keys = ("platform", "robot", "human_action_count", "control_mode", "task_id", "task", "task_name", "level",
                "policy_id", "policy_label", "policy_family", "policy_base_checkpoint", "policy_overlay",
                "policy_compatibility_sha256", "policy_content_sha256", "manual_source", "manual_translation_gain",
                "manual_rotation_gain", "manual_control_frame", "open_loop_steps", "policy_queries", "success",
                "success_confirmed", "success_confirmed_step", "success_confirm_steps", "stopped_reason", "error",
                "created_at", "completed_at", "training_chunk_count", "training_chunk_count_rule", "root_session_id")
        return {"session_id": record.id, **{key: public[key] for key in keys}, "target_total_steps": record.max_steps,
                "trajectory_segments": record.trajectory_segments, "handoff_steps": record.handoff_steps,
                "realtime_control": True, "proprioception_frame": "LIBERO-X world (see robot.proprioception)", **timing}

    @staticmethod
    def _save_videos(directory: Path, recorder: RobotRecorder, hz: int) -> None:
        """Upright camera recordings under the names every record page looks for."""
        import imageio.v2 as imageio

        with imageio.get_writer(directory / "agentview.mp4", fps=hz) as main, \
                imageio.get_writer(directory / "vla_views.mp4", fps=hz) as both:
            for agentview, wrist in zip(recorder.agentview_images, recorder.wrist_images):
                main.append_data(agentview[::-1])
                both.append_data(np.concatenate([agentview, wrist], axis=1)[::-1])
