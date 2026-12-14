"""Motion limits, watchdog, enable state and connection rules of the robot motion server."""
from __future__ import annotations

import copy
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from studio.robot.cameras import CameraPair, find_realsense, square
from studio.robot.client import RobotClient, RobotError
from studio.robot.config import CONFIG, load_robot_config, validate
from studio.robot.drivers import ArmFault, FrankyDriver, MockArm
from studio.robot.motion import (next_target, quaternion_from_rotation, rotation_from_quaternion,
                                 rotation_from_rotvec, rotvec_from_rotation)
from studio.robot.observation import policy_observation
from studio.robot.server import ArmController, RobotServer


def robot_config(**server):
    raw = yaml.safe_load(CONFIG.read_text())
    raw["driver"] = raw["cameras"]["agentview"]["driver"] = raw["cameras"]["wrist"]["driver"] = "mock"
    raw["server"].update(server)
    return validate(raw)


POSE = np.array([0.45, 0.0, 0.25]), np.diag([1.0, -1.0, -1.0])
LIMITS = robot_config().limits


def test_rotation_helpers_match_scipy_near_the_half_turn():
    rng = np.random.default_rng(0)
    for vector in [*rng.normal(size=(50, 3)), np.array([np.pi - 1e-4, 0, 0]), np.zeros(3)]:
        matrix = Rotation.from_rotvec(vector).as_matrix()
        np.testing.assert_allclose(rotation_from_rotvec(vector), matrix, atol=1e-9)
        np.testing.assert_allclose(rotation_from_quaternion(quaternion_from_rotation(matrix)), matrix, atol=1e-9)
        np.testing.assert_allclose(Rotation.from_rotvec(rotvec_from_rotation(matrix)).as_matrix(), matrix, atol=1e-7)


def test_small_actions_run_unchanged_in_simulation_units():
    action = np.array([0.2, -0.1, 0.0, 0.0, 0.0, 0.08, 0.97])
    (position, rotation), executed, limited = next_target(action, POSE, POSE, LIMITS)
    assert not limited
    np.testing.assert_array_equal(executed, action)
    np.testing.assert_allclose(position - POSE[0], [0.01, -0.005, 0.0], atol=1e-12)
    np.testing.assert_allclose(rotation, Rotation.from_rotvec([0, 0, 0.04]).as_matrix() @ POSE[1], atol=1e-12)


def test_full_scale_actions_are_shortened_and_report_what_was_executed():
    action = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0])
    (position, rotation), executed, limited = next_target(action, POSE, POSE, LIMITS)
    assert limited
    moved = position - POSE[0]
    assert np.linalg.norm(moved) == pytest.approx(LIMITS.translation_step)
    assert moved[0] == pytest.approx(moved[1]) and moved[2] == 0  # direction is kept
    np.testing.assert_allclose(executed[:3] * LIMITS.translation_scale, moved, atol=1e-12)
    turned = rotvec_from_rotation(rotation @ POSE[1].T)
    np.testing.assert_allclose(turned, [0, LIMITS.rotation_step, 0], atol=1e-9)
    np.testing.assert_allclose(executed[3:6] * LIMITS.rotation_scale, turned, atol=1e-9)


def test_targets_stay_in_the_workspace_and_never_jump_back_into_it():
    edge = np.array([LIMITS.workspace_max[0] - 0.002, 0.0, 0.25]), POSE[1]
    (position, _), executed, limited = next_target([0.3, 0, 0, 0, 0, 0, -1], edge, edge, LIMITS)
    assert position[0] == pytest.approx(LIMITS.workspace_max[0]) and limited
    assert executed[0] == pytest.approx(0.002 / LIMITS.translation_scale)
    outside = np.array([0.80, 0.0, 0.25]), POSE[1]
    (position, _), _, _ = next_target(np.r_[np.zeros(6), -1], outside, outside, LIMITS)
    np.testing.assert_array_equal(position, outside[0])
    (position, _), _, _ = next_target([0.3, 0, 0, 0, 0, 0, -1], outside, outside, LIMITS)
    assert position[0] == 0.80
    (position, _), _, _ = next_target([-0.2, 0, 0, 0, 0, 0, -1], outside, outside, LIMITS)
    assert position[0] == pytest.approx(0.79)


def test_pushing_against_contact_cannot_wind_up_the_target():
    target = POSE
    for _ in range(40):
        previous = target[0]
        target, executed, _ = next_target([0, 0, -0.3, 0, 0, 0, 1], target, POSE, LIMITS)
        assert np.linalg.norm(target[0] - previous) <= LIMITS.translation_step + 1e-12
        assert np.abs(executed).max() <= 1
    assert np.linalg.norm(target[0] - POSE[0]) == pytest.approx(LIMITS.translation_lead)


@pytest.mark.parametrize("action", [[2, 0, 0, 0, 0, 0, 0], [float("nan")] * 7, [0.0] * 6])
def test_invalid_actions_are_refused(action):
    with pytest.raises(ValueError):
        next_target(action, POSE, POSE, LIMITS)


@pytest.mark.parametrize("path,value", [
    (("limits", "translation_step"), 0.03), (("dynamics", "translation", "velocity"), 1.8),
    (("dynamics", "rotation", "velocity"), 2.6), (("control", "hz"), 10),
    (("limits", "workspace_min"), [0.8, -0.4, 0.0]), (("limits", "watchdog_ms"), 5000),
    (("server", "token"), 123), (("cameras", "wrist", "crop"), [400, 0, 480]),
    (("cameras", "agentview", "fps"), 15), (("cameras", "wrist", "serial"), 128422270000),
])
def test_configuration_beyond_the_arm_or_the_recording_rate_is_refused(path, value):
    raw = copy.deepcopy(robot_config().raw)
    node = raw
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        validate(raw)


def test_local_settings_override_known_values_only(tmp_path):
    local = tmp_path / "franka.yaml"
    local.write_text("server: {robot_ip: 192.0.2.1}\nlimits: {translation_step: 0.01}\n")
    config = load_robot_config(local=local)
    assert config.raw["server"]["robot_ip"] == "192.0.2.1" and config.limits.translation_step == 0.01
    assert not config.simulated
    local.write_text("limits: {translation_stepp: 0.01}\n")
    with pytest.raises(ValueError, match="translation_stepp"):
        load_robot_config(local=local)


def test_observation_uses_simulation_conventions():
    frames = {"agentview": np.zeros((256, 256, 3), np.uint8), "wrist": np.zeros((256, 256, 3), np.uint8)}
    frames["agentview"][0] = 200  # the top row of the upright image
    # Start posture of LIBERO-X: simulation reports (-0.2085, 0, 1.1733) for the same joints.
    state = {"position": np.array([0.4511, 0.0, 0.2544]), "rotation": np.diag([1.0, -1.0, -1.0]), "gripper_width": 0.078}
    value = policy_observation(state, frames, robot_config().raw["proprioception"])
    np.testing.assert_allclose(value["robot0_eef_pos"], [-0.2089, 0.0, 1.1734], atol=1e-3)
    np.testing.assert_allclose(value["robot0_eef_quat"], [1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(value["robot0_gripper_qpos"], [0.039, -0.039])
    assert value["agentview_image"][-1].min() == 200 and value["agentview_image"][0].max() == 0
    # Past the half turn the quaternion keeps its branch, so the axis-angle input does not flip.
    for angle in (-0.05, 0.05):
        tilted = {**state, "rotation": rotation_from_rotvec([angle, 0, 0]) @ state["rotation"]}
        assert policy_observation(tilted, frames, robot_config().raw["proprioception"])["robot0_eef_quat"][0] > 0.99


CONNECTED = [("Intel RealSense D405", "111"), ("Intel RealSense D435I", "222")]


def test_default_cameras_are_a_d435_view_and_a_d405_wrist_found_by_model():
    cameras = load_robot_config(local=None).raw["cameras"]
    assert (cameras["agentview"]["model"], cameras["wrist"]["model"]) == ("D435", "D405")
    assert find_realsense(CONNECTED, cameras["agentview"]) == "222"
    assert find_realsense(CONNECTED, cameras["wrist"]) == "111"
    with pytest.raises(RuntimeError, match="没有找到相机 D435"):
        find_realsense(CONNECTED, {**cameras["agentview"], "serial": "111"})  # serials swapped
    two = [*CONNECTED, ("Intel RealSense D435", "333")]
    with pytest.raises(RuntimeError, match="填写序列号"):
        find_realsense(two, cameras["agentview"])
    assert find_realsense(two, {**cameras["agentview"], "serial": "333"}) == "333"


def test_each_view_has_its_own_crop_and_mount():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:100, :100] = 255  # top left of the sensor image
    settings = {"rotate_180": False, "crop": None}
    assert square(frame, 256, settings).shape == (256, 256, 3)
    assert square(frame, 256, {**settings, "crop": [0, 0, 100]}).min() == 255
    assert square(frame, 256, {**settings, "crop": [100, 0, 200]}).max() == 0
    # An upside-down mount is corrected first: the crop is given in the upright image.
    assert square(frame, 256, {"rotate_180": True, "crop": [540, 380, 100]}).min() == 255


def test_a_silent_camera_is_an_error_not_an_old_image():
    settings = robot_config().raw["cameras"]
    pair = CameraPair(settings)
    try:
        pair.wait_ready()
        assert {name: image.shape for name, image in pair.latest().items()} == {
            "agentview": (256, 256, 3), "wrist": (256, 256, 3)}
        pair.clock = lambda: time.monotonic() + 10
        with pytest.raises(RuntimeError, match="没有新画面"):
            pair.latest()
    finally:
        pair.close()


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def test_motion_needs_enabling_and_stops_when_commands_stop():
    clock, config = Clock(), robot_config()
    arm = MockArm(config)
    controller = ArmController(config, arm, clock)
    with pytest.raises(RuntimeError, match="使能"):
        controller.command([0.1, 0, 0, 0, 0, 0, -1])
    controller.enable()
    controller.command([0.1, 0, 0, 0, 0, 0, -1])
    for _ in range(20):  # holding during inference keeps the session alive without moving
        clock.now += 0.15
        controller.hold()
    assert len(arm.commands) == 1
    clock.now += config.watchdog_seconds + 0.01
    controller.check_watchdog()
    assert not controller.enabled
    with pytest.raises(RuntimeError, match="没有收到指令"):
        controller.command([0.1, 0, 0, 0, 0, 0, -1])
    assert len(arm.commands) == 1
    controller.enable()
    assert controller.state()["enabled"]


def test_an_arm_fault_disables_motion_until_recovered():
    config = robot_config()
    arm = MockArm(config)
    controller = ArmController(config, arm)
    controller.enable()
    arm.fault = "cartesian_reflex"
    with pytest.raises(RuntimeError, match="cartesian_reflex"):
        controller.command([0.1, 0, 0, 0, 0, 0, -1])
    state = controller.state()
    assert not state["enabled"] and "cartesian_reflex" in state["fault"]
    with pytest.raises(RuntimeError, match="先恢复"):
        controller.enable()
    controller.recover()
    assert not controller.state()["enabled"]  # recovery never moves the arm by itself
    controller.enable()


def test_only_the_gripper_sign_matters_and_zero_keeps_it():
    config = robot_config()
    arm = MockArm(config)
    controller = ArmController(config, arm)
    controller.enable()
    assert controller.command([0, 0, 0, 0, 0, 0, 0.97])["executed"][6] == 0.97
    assert arm.closed
    controller.command([0.0] * 7)
    assert arm.closed and controller.gripper == 1.0
    controller.command([0, 0, 0, 0, 0, 0, -0.4])
    assert not arm.closed


@pytest.fixture
def running_server():
    config = robot_config(token="secret")
    arm = MockArm(config)
    server = RobotServer(config, ArmController(config, arm), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield config, server, arm
    server.close()
    thread.join(timeout=2)


def wait_for(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_one_authenticated_platform_controls_the_arm(running_server):
    config, server, arm = running_server
    client = RobotClient(config, *server.address)
    with pytest.raises(RobotError, match="另一个平台"):
        RobotClient(config, *server.address)
    assert not client.state()["enabled"]
    client.enable()
    executed, limited, state = client.command([0.1, 0, 0, 0, 0, 0, -1])
    np.testing.assert_allclose(executed, [0.1, 0, 0, 0, 0, 0, -1])
    assert not limited and state["position"].shape == (3,) and state["rotation"].shape == (3, 3)
    client.close()  # a lost platform leaves the arm disabled at its last target
    wait_for(lambda: not server.controller.enabled)
    wait_for(lambda: not server.busy.locked())
    with pytest.raises(RobotError, match="口令"):
        RobotClient(robot_config(token="wrong"), *server.address)
    RobotClient(config, *server.address).close()


def test_the_watchdog_runs_without_the_platform(running_server):
    config, server, arm = running_server
    client = RobotClient(config, *server.address)
    client.enable()
    time.sleep(config.watchdog_seconds + 0.15)
    with pytest.raises(RobotError, match="没有收到指令"):
        client.command([0.1, 0, 0, 0, 0, 0, -1])
    assert not arm.commands
    client.close()


def test_a_fault_is_reported_the_same_way_for_commands_and_holds(running_server):
    config, server, arm = running_server
    client = RobotClient(config, *server.address)
    for operation in (lambda: client.command([0.0] * 7), client.hold):
        client.enable()
        arm.fault = "cartesian_reflex"
        with pytest.raises(RobotError, match="^机械臂已停机：cartesian_reflex$"):
            operation()
        client.recover()
    client.close()


def test_mismatched_limits_between_the_machines_are_refused(running_server):
    config, server, _ = running_server
    raw = copy.deepcopy(config.raw)
    raw["limits"]["translation_step"] = 0.01
    with pytest.raises(RobotError, match="配置不一致"):
        RobotClient(validate(raw), *server.address)


def test_homing_blocks_motion_and_ends_disabled(running_server):
    config, server, arm = running_server
    arm.home_seconds = 0.3
    client = RobotClient(config, *server.address)
    assert client.home()["homing"]
    for operation in (client.enable, client.recover, client.home):
        with pytest.raises(RobotError, match="回初始位"):
            operation()
    wait_for(lambda: not client.state()["homing"])
    state = client.state()
    assert not state["enabled"] and "已到初始位" in state["reason"]
    client.enable()
    client.close()


@pytest.mark.parametrize("lost", [False, True])
def test_homing_stops_on_request_and_when_the_platform_is_lost(running_server, lost):
    config, server, arm = running_server
    arm.home_seconds = 60
    client = RobotClient(config, *server.address)
    client.home()
    client.close() if lost else client.disable()
    wait_for(lambda: not server.controller.homing)
    assert server.controller.reason == "回初始位已中断" and server.controller.fault is None
    client.close()


class FakeFrankyRobot:
    """The documented behavior of franky's asynchronous motions, without an arm."""

    def __init__(self, address):
        self.motions, self.remaining, self.error, self.factors = [], 0, None, []

    def __getattr__(self, name):
        if not name.endswith("_limit"):
            raise AttributeError(name)
        limits = self.__dict__.setdefault("limits", {})
        return SimpleNamespace(set=lambda value: limits.__setitem__(name, value))

    def __setattr__(self, name, value):
        if name == "relative_dynamics_factor":
            self.factors.append(value)
        super().__setattr__(name, value)

    def move(self, motion, asynchronous=False):
        assert asynchronous
        if self.remaining and self.motions[-1][0][:5] != motion[0][:5]:
            raise RuntimeError("The type of motion cannot change during runtime")
        self.motions.append(motion)
        self.remaining = {"JointMotion": 1000, "JointStopMotion": 1, "CartesianMotion": 2}[motion[0]]

    def join_motion(self, timeout=None):
        if self.error:
            error, self.error, self.remaining = self.error, None, 0
            raise RuntimeError(error)
        if timeout:  # a long wait lets a short motion finish
            self.remaining = max(0, self.remaining - round(timeout / 0.05))
        return self.remaining == 0

    def poll_motion(self):
        return self.join_motion(0)


@pytest.fixture
def franky_driver(monkeypatch):
    motion = lambda name: lambda *args: (name, *args)
    monkeypatch.setitem(sys.modules, "franky", SimpleNamespace(
        Robot=FakeFrankyRobot, Gripper=lambda address: SimpleNamespace(width=0.08), Affine=motion("Affine"),
        CartesianMotion=motion("CartesianMotion"), JointMotion=motion("JointMotion"),
        JointStopMotion=motion("JointStopMotion")))
    raw = copy.deepcopy(robot_config().raw)
    raw["server"]["robot_ip"] = "192.0.2.1"
    driver = FrankyDriver(validate(raw))
    yield driver
    driver.hand.close()


def test_the_franka_driver_homes_slowly_and_brakes_when_cancelled(franky_driver):
    robot = franky_driver.robot
    assert robot.limits["translation_velocity_limit"] <= 1.7 and len(robot.limits["joint_velocity_limit"]) == 7
    franky_driver.move_to(np.zeros(3), np.eye(3))
    cancelled = threading.Event()
    cancelled.set()
    franky_driver.home(cancelled)
    assert [motion[0] for motion in robot.motions] == ["CartesianMotion", "JointMotion", "JointStopMotion"]
    assert robot.factors[-2:] == [franky_driver.config.raw["home"]["relative_speed"], 1.0]
    robot.motions.clear()
    franky_driver.home(threading.Event())
    assert [motion[0] for motion in robot.motions] == ["JointMotion"]


def test_the_franka_driver_reports_a_reflex_as_a_fault(franky_driver):
    for call in (franky_driver.state, lambda: franky_driver.home(threading.Event())):
        franky_driver.robot.error = "cartesian_reflex"
        with pytest.raises(ArmFault, match="cartesian_reflex"):
            call()
    assert franky_driver.robot.relative_dynamics_factor == 1.0


def test_the_control_machine_needs_only_numpy_and_yaml():
    code = ("import sys; import studio.robot.server; "
            "print([name for name in ('torch', 'cv2', 'scipy', 'fastapi', 'pydantic', 'core', 'sim', 'franky') "
            "if name in sys.modules])")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            cwd=CONFIG.parents[2])
    assert result.stdout.strip() == "[]"
