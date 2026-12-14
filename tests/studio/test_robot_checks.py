"""Connection checks of the 真机测试 tool: each link is reported on its own and nothing moves."""
from __future__ import annotations

import base64
import copy
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from studio.robot.cameras import DRIVERS, MockCamera
from studio.robot.checks import check_arm, check_cameras
from studio.robot.client import RobotClient
from studio.robot.config import validate
from studio.robot.drivers import MockArm
from studio.robot.server import ArmController, RobotServer
from studio.robot.session import RobotSessionService
from test_robot_motion_server import robot_config


@pytest.fixture
def motion_server():
    config = robot_config(token="secret")
    arm = MockArm(config)
    server = RobotServer(config, ArmController(config, arm), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield SimpleNamespace(config=config, arm=arm, server=server,
                          client=lambda config: RobotClient(config, *server.address))
    server.close()
    thread.join(timeout=2)


def levels(items):
    return {item["name"]: item["level"] for item in items}


def test_the_arm_check_reads_every_link_without_enabling_motion(motion_server):
    enabled = []
    motion_server.server.controller.enable = lambda: enabled.append(True)
    items = check_arm(motion_server.config, motion_server.client, reads=3)
    assert levels(items) == {"平台 → 控制服务": "ok", "控制服务 → 机械臂": "ok", "夹爪": "ok"}
    assert "往返" in items[0]["detail"] and "0.451" in items[1]["detail"] and "80 mm" in items[2]["detail"]
    assert not enabled and not motion_server.arm.commands


def test_the_arm_check_names_the_link_that_failed(motion_server):
    config = motion_server.config
    check = lambda value=config: check_arm(value, motion_server.client, reads=2)
    motion_server.arm.fault = "cartesian_reflex"
    items = check()
    assert levels(items) == {"平台 → 控制服务": "ok", "控制服务 → 机械臂": "error"}
    assert "cartesian_reflex" in items[1]["detail"]
    motion_server.server.controller.recover()
    raw = copy.deepcopy(config.raw)
    raw["server"]["token"] = "other"
    assert levels(check(validate(raw))) == {"平台 → 控制服务": "error"}
    motion_server.arm.position = np.array([0.1, 0.0, 0.3])
    motion_server.arm.target = motion_server.arm.position, motion_server.arm.rotation
    assert levels(check())["控制服务 → 机械臂"] == "warning"  # readable, but outside the workspace


def test_a_slow_link_is_a_warning(motion_server, monkeypatch):
    read = RobotClient.state
    monkeypatch.setattr(RobotClient, "state", lambda self: (time.sleep(0.06), read(self))[1])
    items = check_arm(motion_server.config, motion_server.client, reads=2)
    assert items[0]["level"] == "warning" and "控制周期" in items[0]["detail"]


def test_both_cameras_are_measured_and_shown_as_the_policy_sees_them():
    import cv2

    items = check_cameras(robot_config(), seconds=0.3)
    assert [item["name"] for item in items] == ["第三视角", "腕部"]
    for item in items:
        assert "帧/秒" in item["detail"] and item["level"] != "error"
        encoded = base64.b64decode(item["image"].removeprefix("data:image/jpeg;base64,"))
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (256, 256, 3) and image[0].mean() < image[-1].mean()  # upright


def test_one_failing_camera_does_not_hide_the_other(monkeypatch):
    class Camera(MockCamera):
        closed = []

        def __init__(self, settings):
            if settings["model"] == "D435":
                raise RuntimeError("没有找到相机 D435；已连接：无")
            super().__init__(settings)

        def close(self):
            self.closed.append(self.settings["model"])

    monkeypatch.setitem(DRIVERS, "mock", Camera)
    front, wrist = check_cameras(robot_config(), seconds=0.2)
    assert front["level"] == "error" and "没有找到相机" in front["detail"] and "image" not in front
    assert wrist["level"] != "error" and wrist["image"]
    assert Camera.closed == ["D405"]


def test_a_stalling_camera_fails_like_an_episode_would(monkeypatch):
    class Camera(MockCamera):
        def read(self):
            time.sleep(0.2)
            return super().read()

    monkeypatch.setitem(DRIVERS, "mock", Camera)
    assert {item["level"] for item in check_cameras(robot_config(), seconds=0.3)} == {"error"}


def test_a_missing_camera_library_names_the_install_role(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    raw = copy.deepcopy(robot_config().raw)
    raw["cameras"]["wrist"]["driver"] = "realsense"
    items = check_cameras(validate(raw), seconds=0.1)
    assert "--role robot" in items[1]["detail"]


def test_the_service_refuses_a_check_while_the_robot_is_in_use(motion_server, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from studio.api import robot as robot_api

    service = RobotSessionService(SimpleNamespace(), load_config=lambda: motion_server.config,
                                  client_factory=motion_server.client)
    monkeypatch.setattr("studio.robot.session.check_cameras", lambda config: check_cameras(config, seconds=0.1))
    app = FastAPI()
    app.state.robot_service = service
    app.include_router(robot_api.router)
    with TestClient(app) as client:
        for part in ("arm", "cameras"):
            result = client.post("/api/robot/check", json={"part": part}).json()
            assert result["ok"] and result["simulated"] and result["part"] == part
        assert client.post("/api/robot/check", json={"part": "gripper"}).status_code == 422
        service.connect()
        answer = client.post("/api/robot/check", json={"part": "arm"})
        assert answer.status_code == 409 and "请先断开" in answer.json()["detail"]["message"]
        # Losing the arm leaves the cameras open; the check takes both over.
        cameras = service.cameras
        service.client.close()
        assert client.post("/api/robot/check", json={"part": "cameras"}).json()["ok"]
        assert service.cameras is None and not any(thread.is_alive() for thread in cameras._threads)
    service.close()
