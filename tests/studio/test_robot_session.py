"""Shared control and robot sessions: takeover, hand-back, saving and training preparation."""
from __future__ import annotations

import itertools
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.data import load_manifest, prepare_dataset
from sim.recording import load_trajectory
from studio.api import robot as robot_api
from studio.exceptions import ConflictError
from studio.recording.episode_recorder import EpisodeRecorderFactory
from studio.robot.client import RobotClient
from studio.robot.control import Requests, SpaceMouseOperator, run_shared_control
from studio.robot.drivers import MockArm
from studio.robot.observation import policy_observation
from studio.robot.recorder import RobotRecorder
from studio.robot.server import ArmController, RobotServer
from studio.robot.session import RobotSessionService
from studio.robot.tasks import add_real_task, load_real_tasks, remove_real_task
from studio.services.training_dataset_service import TrainingDatasetService
from studio.workers.simulation_worker import SimulationManager
from test_replay import _stats
from test_robot_motion_server import robot_config
from train.replay import ActionDataset

FRAMES = {"agentview": np.zeros((256, 256, 3), np.uint8), "wrist": np.zeros((256, 256, 3), np.uint8)}


def snapshot(axes=(0.0,) * 6, gripper=-1.0, frame="world"):
    moving = any(axes)
    return SimpleNamespace(stale=not moving, corrected_axes=tuple(axes), control_frame=frame,
                           action=(*[0.3 * value for value in axes], gripper))


class FakeSpaceMouse:
    """The controller service as seen by a session."""

    def __init__(self):
        self.value, self.state, self.gripper, self.calls = snapshot(), "READY", -1.0, []

    def push(self, axes=(1.0, 0, 0, 0, 0, 0), gripper=None):
        self.value = snapshot(axes, self.gripper if gripper is None else gripper)

    def status(self):
        return {"state": self.state}

    def arm(self, session_id, translation_gain, rotation_gain, **_):
        self.calls.append(("arm", translation_gain, rotation_gain))
        self.state = "ARMED"

    def engage(self, session_id, gripper):
        self.calls.append(("engage", gripper))
        self.gripper = gripper
        self.value = snapshot(self.value.corrected_axes, gripper)

    def snapshot(self, session_id):
        return self.value

    def disarm(self, session_id):
        self.calls.append(("disarm",))
        self.state = "READY"


class DirectRobot:
    """The motion controller without a network, advanced by a fake clock."""

    def __init__(self):
        self.config = robot_config()
        self.arm = MockArm(self.config)
        self.controller = ArmController(self.config, self.arm, clock=lambda: 0.0)
        self.controller.enable()

    def hold(self):
        self.controller.hold()
        return {key: np.asarray(value) if isinstance(value, list) else value for key, value in self.controller.state().items()}

    def command(self, action):
        answer = self.controller.command(action)
        return np.asarray(answer["executed"], np.float32), answer["limited"], self.hold()


def shared(script, policy, *, max_steps=40, open_loop_steps=4, process=lambda action: np.clip(action, -1, 1)):
    """Run the loop on virtual time; ``script(tick, requests, mouse, recorder)`` acts as the operator."""
    robot, mouse, requests, recorder = DirectRobot(), FakeSpaceMouse(), Requests(), RobotRecorder(control_hz=20)
    now, ticks = [0.0], [0]

    def sleep(seconds):
        now[0] += seconds
        ticks[0] += 1
        time.sleep(0.001)  # let the inference thread run
        script(ticks[0], requests, mouse, recorder)

    owners = []
    result = run_shared_control(
        robot=robot, requests=requests, recorder=recorder, policy=policy, process_action=process,
        operator=SpaceMouseOperator(mouse, "run", threshold=0.2, scale=[0.05] * 3 + [0.5] * 3),
        observe=lambda state: policy_observation(state, FRAMES, robot.config.raw["proprioception"]),
        max_steps=max_steps, open_loop_steps=open_loop_steps, hz=20,
        on_step=lambda owner, _: owners.append(owner), clock=lambda: now[0], sleep=sleep)
    return result, recorder, mouse, robot, owners


def chunk(value=0.1, gripper=0.9, steps=10):
    return np.tile(np.r_[value, np.zeros(5), gripper], (steps, 1)).astype(np.float32)


def test_pushing_the_spacemouse_takes_over_and_only_an_explicit_request_returns_control():
    def operator(tick, requests, mouse, recorder):
        if recorder.action_count == 6 and recorder.human_action_count == 0:
            mouse.push((0, 1.0, 0, 0, 0, 0))
        if recorder.human_action_count == 3:
            mouse.push((0,) * 6)  # letting go is not a hand-back
        if recorder.human_action_count == 8:
            requests.hand_back()
        if recorder.action_count >= 22:
            requests.finish("success")

    result, recorder, mouse, robot, _ = shared(operator, lambda _: chunk())
    sources = recorder.action_sources
    assert result.reason == "success" and result.takeovers == 1
    # The action already sent when the operator reacts still counts; the next one is theirs.
    assert sources[:7] == ["policy"] * 7 and sources[7:16] == ["human"] * 9 and set(sources[16:]) == {"policy"}
    assert recorder.handoff_steps == [7, 16]
    # The gripper the policy closed stays closed when the human takes over.
    assert ("engage", 1.0) in mouse.calls and robot.arm.closed
    assert {action[6] for action in recorder.env_actions[7:16]} == {1.0}
    # The remaining steps of the interrupted chunk are dropped; the policy infers again at the hand-back.
    assert recorder.inference_query_steps[:3] == [0, 4, 16]
    arrays = recorder.arrays()
    assert "sim_state" not in arrays and len(arrays["action_limited"]) == recorder.action_count
    steps = np.linalg.norm(np.diff(arrays["robot_target_position"], axis=0), axis=1)
    assert steps.max() <= robot.config.limits.translation_step + 1e-9  # no jump at either hand-over


def test_takeover_does_not_wait_for_inference_and_discards_its_result():
    release, queries = threading.Event(), []

    def slow_policy(_):
        queries.append(len(queries))
        if len(queries) == 1:
            release.wait(5)
        return chunk(value=-0.1)

    def operator(tick, requests, mouse, recorder):
        if tick == 5:
            assert recorder.action_count == 0  # holding while the policy infers
            requests.take_over()
        if recorder.human_action_count == 5:
            release.set()
        if recorder.action_count == 10:
            requests.finish("failure")

    result, recorder, _, _, _ = shared(operator, slow_policy)
    assert result.reason == "failure" and recorder.action_sources == ["human"] * 11
    assert recorder.inference_query_steps == [] and result.policy_queries == 0
    assert not any(recorder.dones)


def test_a_hand_still_on_the_cap_does_not_cancel_the_hand_back():
    def operator(tick, requests, mouse, recorder):
        if recorder.action_count == 2 and not recorder.human_action_count:
            mouse.push()
        if recorder.human_action_count == 3 and recorder.action_sources[-1] == "human":
            requests.hand_back()  # the cap is still deflected
        if recorder.action_count == 12:
            mouse.push((0,) * 6)
        if recorder.action_count == 15:
            mouse.push()
        if recorder.action_count == 20:
            requests.finish("stopped")

    result, recorder, _, _, _ = shared(operator, lambda _: chunk())
    runs = [list(group) for _, group in itertools.groupby(recorder.action_sources)]
    # The second takeover meets a chunk boundary: nothing is in flight, so it acts at once.
    assert [(run[0], len(run)) for run in runs] == [("policy", 3), ("human", 4), ("policy", 8), ("human", 6)]
    assert result.takeovers == 2 and result.reason == "stopped"


def test_recorded_actions_are_what_the_arm_executed():
    def operator(tick, requests, mouse, recorder):
        pass

    result, recorder, _, robot, _ = shared(operator, lambda _: chunk(value=1.4), max_steps=8)
    assert result.reason == "max_steps" and recorder.limited == [True] * 8
    np.testing.assert_allclose([action[0] for action in recorder.env_actions], 0.3, atol=1e-6)  # 1.5 cm of 5 cm
    np.testing.assert_allclose([action[0] for action in recorder.raw_actions], 1.4, atol=1e-6)
    assert [float(action[6]) for action in recorder.env_actions] == pytest.approx([0.9] * 8)


def test_tool_frame_commands_follow_the_gripper():
    mouse = FakeSpaceMouse()
    operator = SpaceMouseOperator(mouse, "run", threshold=0.2, scale=[0.05] * 3 + [0.5] * 3)
    mouse.value = snapshot((0, 0, 1.0, 0, 0, 0), frame="tool")  # operator up = away from the tool tip
    np.testing.assert_allclose(operator.action({"rotation": np.diag([1.0, -1.0, -1.0])})[:3], [0, 0, 0.3], atol=1e-6)
    mouse.value = snapshot((1.0, 0, 0, 0, 0, 0), frame="tool")  # operator forward = robot forward, gripper down
    np.testing.assert_allclose(operator.action({"rotation": np.diag([1.0, -1.0, -1.0])})[:3], [0.3, 0, 0], atol=1e-6)


# Sessions over a real connection ------------------------------------------------------------


class FakeProvider:
    loaded = False

    def __init__(self):
        self.calls = []

    def load(self, steps, policy_id, *, expected_content_sha256=None):
        self.calls.append((steps, policy_id, expected_content_sha256))

    def metadata(self):
        return {"recording_action_codec": "libero_env_v1"}

    def predict(self, observation, prompt, cameras):
        assert observation["agentview_image"].shape == (256, 256, 3) and prompt == "put the cube away"
        return chunk(value=0.4)

    def process_action(self, action):
        return np.clip(action, -1, 1)


def wait_for(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def platform(tmp_path):
    config = robot_config()
    server = RobotServer(config, ArmController(config, MockArm(config)), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    manager = object.__new__(SimulationManager)
    output = tmp_path / "projects" / "libero_x_vla" / "runs"
    output.mkdir(parents=True)
    manager.ui_config = SimpleNamespace(output_root=output, scan_roots=(), project_id="libero_x_vla",
                                        workspace_root=tmp_path, jpeg_quality=85)
    manager.eval_config = SimpleNamespace(control_hz=20, seed=0)
    manager.lock, manager._frame_lock = threading.RLock(), threading.Lock()
    manager.sessions, manager.legacy_sessions, manager._trajectory_cache = {}, {}, {}
    manager.draft = manager.active_session_id = manager.factr_controller = manager.factr_config_error = None
    manager.recorder_factory, manager.provider = EpisodeRecorderFactory(), FakeProvider()
    manager.controller, manager.spacemouse_config = FakeSpaceMouse(), SimpleNamespace(control_frame="world")
    manager._policy_entry = lambda policy_id: SimpleNamespace(
        policy_id=policy_id, label="π₀.₅", family="pi05", base_checkpoint="base", manifest=None, stats_key="libero",
        compatibility_sha256=None, content_sha256="a" * 64, resolve_open_loop_steps=lambda value: value or 5)
    manager.controller_status = lambda name="spacemouse": manager.controller.status()
    labels = {}
    tasks_file = tmp_path / "local" / "real_robot.yaml"
    tasks_file.parent.mkdir()
    tasks_file.write_text("schema_version: 1\ntasks: [{task_id: 'REAL::cube', label: 方块, prompt: put the cube away}]\n")
    robot = RobotSessionService(manager, datasets=SimpleNamespace(set_test=labels.__setitem__),
                                load_config=lambda: config, tasks_file=tasks_file,
                                client_factory=lambda value: RobotClient(value, *server.address))
    yield SimpleNamespace(robot=robot, manager=manager, server=server, labels=labels, output=output)
    robot.close()
    server.close()
    thread.join(timeout=2)


REQUEST = {"task_id": "REAL::cube", "policy_id": "pi", "max_steps": 400}


def test_a_session_records_policy_and_human_in_one_trainable_episode(platform, configured, tmp_path):
    robot, manager, mouse = platform.robot, platform.manager, platform.manager.controller
    with pytest.raises(ConflictError, match="先连接"):
        robot.start(**REQUEST)
    assert robot.connect()["connected"]
    record = robot.start(**REQUEST)
    session = manager.sessions[record["id"]]
    wait_for(lambda: session.status == "READY")
    assert not platform.server.controller.enabled  # the arm waits for the operator
    with pytest.raises(ConflictError, match="正在运行"):
        robot.operate("home")
    robot.begin()
    wait_for(lambda: session.action_count >= 7)
    mouse.push((0, 0, 1.0, 0, 0, 0))
    wait_for(lambda: session.human_action_count >= 6)
    assert robot.status()["session"]["control_owner"] == "human"
    mouse.push((0,) * 6)
    robot.hand_back()
    count = session.action_count
    wait_for(lambda: session.action_count >= count + 8 and session.control_owner == "policy")
    robot.take_over()
    wait_for(lambda: session.control_owner == "human" and session.human_action_count >= 12)
    robot.finish("success")
    wait_for(lambda: session.status in ("COMPLETED", "ERROR"), 30)
    assert session.error is None and not platform.server.controller.enabled
    assert platform.labels == {session.id: True}  # mocked hardware is labelled as a test

    public = manager.get_public(session.id)
    assert public["platform"] == "real" and not public["branchable"] and public["success_confirmed"]
    assert TrainingDatasetService.classify(public)[:3] == ("manual", "success", True)
    with pytest.raises(ValueError, match="不能回溯"):
        manager.create_branch(session.id, 0, "manual", 1)
    trajectory, metadata = load_trajectory(Path(session.trajectory))
    assert metadata["platform"] == "real" and metadata["robot"]["takeovers"] == 2
    assert metadata["robot"]["cameras"]["wrist"]["model"] == "D405" and "serial" not in metadata["robot"]["cameras"]["wrist"]
    assert len(metadata["handoff_steps"]) == 3 and trajectory["done"].sum() == 5
    assert np.diff(trajectory["wall_time_seconds"]).min() > 0.03
    assert {"agentview.mp4", "vla_views.mp4"} <= {path.name for path in session.episode_dir.iterdir()}
    assert manager.frame_state(session.id, 3)["eef_position_m"] and manager.render_frame(session.id, 3)[:2] == b"\xff\xd8"

    # After a restart the record is still listed with its real task and cannot be branched.
    manager.sessions.clear()
    manager.refresh_history()
    reloaded = manager.get_public(session.id)
    assert (reloaded["platform"], reloaded["task_id"], reloaded["branchable"]) == ("real", "REAL::cube", False)
    assert TrainingDatasetService.classify(reloaded)[:3] == ("manual", "success", True)

    raw = configured.raw
    raw["paths"]["dataset_sources"] = [str(platform.output)]
    raw["data"].update(task_ids=["REAL::cube"], validation_fraction=0.0, allow_no_success=False)
    prepare_dataset(configured)
    episode = load_manifest(configured)["episodes"][0]
    count, handoffs = len(trajectory["env_action"]), metadata["handoff_steps"]
    assert episode["success"] and episode["recorded_action_count"] == count
    assert [segment["action_source"] for segment in episode["recorded_action_source_segments"]] == [
        "policy", "human", "policy", "human"]
    assert set(handoffs) <= {chunk["start"] for chunk in episode["chunks"]}
    dataset = ActionDataset(configured, _stats(7), _stats(8))
    ends = {start: dataset.transition_end(item, start) for item, _, start in dataset.items}
    assert all(not start < step < end for start, end in ends.items() for step in handoffs)
    assert dataset[0]["action_source"] == "policy" and dataset[0]["agent_image"].shape == (256, 256, 3)


def test_nothing_moves_when_the_operator_cancels_before_starting(platform):
    robot = platform.robot
    robot.connect()
    session = platform.manager.sessions[robot.start(**REQUEST)["id"]]
    wait_for(lambda: session.status == "READY")
    robot.finish("stopped")
    wait_for(lambda: session.status == "COMPLETED")
    assert session.action_count == 0 and session.trajectory is None and session.stopped_reason == "cancelled"
    assert platform.server.controller.driver.commands == []
    wait_for(lambda: platform.manager.active_session_id is None)
    assert platform.manager.controller.state == "READY"


def test_an_arm_fault_keeps_the_recording_but_not_as_training_data(platform):
    robot = platform.robot
    robot.connect()
    session = platform.manager.sessions[robot.start(**REQUEST)["id"]]
    wait_for(lambda: session.status == "READY")
    with pytest.raises(ConflictError, match="至少执行"):
        robot.finish("success")
    robot.begin()
    wait_for(lambda: session.action_count >= 6)
    platform.server.controller.driver.fault = "joint_reflex"
    wait_for(lambda: session.status == "ERROR", 30)
    assert session.error == "机械臂已停机：joint_reflex"
    trajectory, _ = load_trajectory(Path(session.trajectory))
    assert len(trajectory["env_action"]) == session.action_count >= 6
    assert TrainingDatasetService.classify(platform.manager.get_public(session.id))[2] is False
    assert "joint_reflex" in robot.status()["state"]["fault"]
    assert robot.operate("recover")["state"]["fault"] is None


def test_a_session_needs_the_takeover_device_and_a_known_task(platform):
    robot = platform.robot
    robot.connect()
    with pytest.raises(ValueError, match="Unknown real-robot task"):
        robot.start(**{**REQUEST, "task_id": "LEVEL1::pick"})
    platform.manager.controller.state = "UNCALIBRATED"
    with pytest.raises(ConflictError, match="SpaceMouse"):
        robot.start(**REQUEST)
    assert not list(platform.output.rglob("run.json"))


def test_tasks_are_defined_from_a_prompt(tmp_path):
    path = tmp_path / "local" / "tasks.yaml"
    assert load_real_tasks(path) == {}
    assert add_real_task("  Pick up the\n red cube. ", path=path) == "REAL::pick_up_the_red_cube"
    assert add_real_task("pick up the red cube.", "左侧起点", path) == "REAL::pick_up_the_red_cube_2"
    chinese = add_real_task("把方块放进碗里", path=path)
    assert chinese.startswith("REAL::task_")
    long = add_real_task("a" * 59 + " b" * 70, path=path)
    assert long == "REAL::" + "a" * 59
    tasks = load_real_tasks(path)
    assert [(task["family_label"], task["prompt"]) for task in tasks.values()][:3] == [
        ("Pick up the red cube.", "Pick up the red cube."), ("左侧起点", "pick up the red cube."),
        ("把方块放进碗里", "把方块放进碗里")]
    assert tasks[long]["family_label"] == "a" * 59 + " b" * 10 and tasks[long]["platform"] == "real"
    with pytest.raises(ValueError, match="已有名为"):  # the shortened default name counts too
        add_real_task("a" * 59 + " b" * 60, path=path)
    for prompt, label, message in (("  ", "", "请填写"), ("x", "左侧起点", "已有名为"), ("x" * 201, "", "最多 200"),
                                   ("x", "y" * 81, "最多 80")):
        with pytest.raises(ValueError, match=message):
            add_real_task(prompt, label, path)
    remove_real_task(chinese, path)
    assert list(load_real_tasks(path)) == [key for key in tasks if key != chinese]
    with pytest.raises(ValueError, match="没有这个"):
        remove_real_task(chinese, path)


def test_a_task_id_is_never_reused_for_another_prompt(tmp_path):
    path, recorded = tmp_path / "tasks.yaml", {"REAL::open_the_drawer": {"open the drawer"}}
    assert add_real_task("Open the drawer!", path=path, recorded=recorded) == "REAL::open_the_drawer_2"
    # The same prompt finds its recordings again, for example after the file was lost.
    assert add_real_task("open the drawer", path=path, recorded=recorded) == "REAL::open_the_drawer"


@pytest.mark.parametrize("content, message", [
    ("schema_version: 1\ntasks: [{task_id: 'LEVEL1::x', label: a, prompt: b}]\n", "REAL::"),
    ("schema_version: 1\ntasks:\n  - task_id: REAL::a\n   label: x\n", "无法解析，第 4 行"),
    ("schema_version: 1\ntasks: 3\n", "tasks 列表"),
    ("schema_version: 1\ntasks: [{task_id: 'REAL::a', prompt: b}]\n", "label"),
])
def test_a_broken_task_file_is_reported_and_never_overwritten(platform, content, message):
    path = platform.robot.tasks_file
    path.write_text(content)
    assert platform.robot.tasks() == []  # the rest of the platform still starts
    for action in (platform.robot.task_list, lambda: platform.robot.create_task("open the drawer")):
        with pytest.raises(ValueError, match=message):
            action()
    assert path.read_text() == content


def test_api_defines_tasks_and_keeps_those_with_recordings(platform):
    app = FastAPI()
    app.state.robot_service = platform.robot
    app.include_router(robot_api.router)
    with TestClient(app) as client:
        assert client.get("/api/robot/tasks").json() == [
            {"task_id": "REAL::cube", "label": "方块", "prompt": "put the cube away", "recordings": 0}]
        answer = client.post("/api/robot/tasks", json={"prompt": "open the drawer", "label": "开抽屉"})
        assert answer.status_code == 201 and [task["label"] for task in answer.json()] == ["方块", "开抽屉"]
        assert "REAL::open_the_drawer" in [task["task_id"] for task in platform.robot.tasks()]
        assert client.post("/api/robot/tasks", json={"prompt": "close it", "label": "开抽屉"}).status_code == 422
        assert client.post("/api/robot/tasks", json={"prompt": "close it", "task_id": "REAL::x"}).status_code == 422

        platform.robot.connect()
        session = platform.manager.sessions[platform.robot.start(**REQUEST)["id"]]
        refused = client.delete("/api/robot/tasks/REAL::cube")
        assert refused.status_code == 409 and "1 条记录" in refused.json()["detail"]["message"]
        wait_for(lambda: session.status == "READY")
        platform.robot.finish("stopped")
        wait_for(lambda: session.status == "COMPLETED")
        assert client.get("/api/robot/tasks").json()[0]["recordings"] == 1
        assert [task["task_id"] for task in client.delete("/api/robot/tasks/REAL%3A%3Aopen_the_drawer").json()] == ["REAL::cube"]


def test_api_runs_one_episode_with_explicit_operator_decisions(platform):
    app = FastAPI()
    app.state.robot_service = platform.robot
    app.include_router(robot_api.router)
    with TestClient(app) as client:
        assert client.get("/api/robot").json()["connected"] is False
        assert client.post("/api/robot/session", json=REQUEST).status_code == 409
        assert client.post("/api/robot/connect").json()["connected"] is True
        assert client.post("/api/robot/operate", json={"operation": "enable"}).status_code == 422  # only by a session
        assert client.post("/api/robot/operate", json={"operation": "home"}).json()["state"]["homing"]
        assert client.post("/api/robot/session", json=REQUEST).status_code == 409
        assert client.post("/api/robot/operate", json={"operation": "disable"}).status_code == 200
        wait_for(lambda: not client.get("/api/robot").json()["state"]["homing"])
        assert client.post("/api/robot/session", json={**REQUEST, "gamma": 1}).status_code == 422
        started = client.post("/api/robot/session", json=REQUEST)
        assert started.status_code == 201, started.text
        wait_for(lambda: client.get("/api/robot").json()["session"]["status"] == "READY")
        assert client.post("/api/robot/session/begin").status_code == 200
        wait_for(lambda: client.get("/api/robot").json()["session"]["action_count"] >= 6)
        assert client.post("/api/robot/session/takeover").status_code == 200
        wait_for(lambda: client.get("/api/robot").json()["session"]["control_owner"] == "human")
        assert client.post("/api/robot/disconnect").status_code == 409
        assert client.post("/api/robot/session/handback").status_code == 200
        assert client.post("/api/robot/session/finish", json={"outcome": "maybe"}).status_code == 422
        assert client.post("/api/robot/session/finish", json={"outcome": "failure"}).status_code == 200
        wait_for(lambda: client.get("/api/robot").json()["session"]["status"] == "COMPLETED", 30)
        session = client.get("/api/robot").json()["session"]
        assert session["stopped_reason"] == "failure" and not session["success"] and session["human_action_count"] >= 1
        assert client.post("/api/robot/session/takeover").status_code == 409
        assert client.post("/api/robot/disconnect").json()["connected"] is False
