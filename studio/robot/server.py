#!/usr/bin/env python3
"""Motion server on the control machine: ``python -m studio.robot.server``.

One platform connects over the local network and sends normalized end-effector actions at
20 Hz. This process owns the arm and applies every limit itself, so a fault in the platform or
the network can only leave the arm resting at its last target. It is no substitute for the
hardware emergency stop, which must stay within the operator's reach.

Messages are JSON lines. Only the standard library, NumPy, PyYAML and franky are imported.
"""
from __future__ import annotations

import argparse
import hmac
import json
import logging
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from studio.robot.config import CONFIG, LOCAL_CONFIG, RobotConfig, load_robot_config
from studio.robot.drivers import ArmDriver, ArmFault, FrankyDriver, MockArm
from studio.robot.motion import next_target

LOG = logging.getLogger("robot-server")
PROTOCOL = 1
MAX_MESSAGE = 65536


class ArmController:
    """Commanded pose, limits, watchdog and enable state. Every call holds one lock."""

    def __init__(self, config: RobotConfig, driver: ArmDriver, clock=time.monotonic):
        self.config, self.driver, self.clock = config, driver, clock
        self.lock = threading.RLock()
        self.enabled = False
        self.homing = False
        self.homing_cancelled = threading.Event()
        self.reason: str | None = "尚未使能"
        self.fault: str | None = None
        self.target: tuple[np.ndarray, np.ndarray] | None = None
        self.gripper = -1.0
        self.last_command = 0.0

    def _disable(self, reason: str) -> None:
        if self.enabled:
            LOG.warning("Motion disabled: %s", reason)
        self.enabled, self.reason = False, reason

    def _measured(self) -> dict[str, Any]:
        try:
            return self.driver.state()
        except ArmFault as exc:
            self.fault = str(exc)
            self._disable("机械臂已停机，需要人工恢复")
            raise

    def check_watchdog(self) -> None:
        with self.lock:
            if self.enabled and self.clock() - self.last_command > self.config.watchdog_seconds:
                self._disable("超过时限没有收到指令，已停在当前目标")

    def state(self) -> dict[str, Any]:
        with self.lock:
            status = {"enabled": self.enabled, "homing": self.homing, "gripper": self.gripper}
            if not self.homing and self.fault is None:
                try:
                    measured = self._measured()
                    status.update({key: value.tolist() if isinstance(value, np.ndarray) else value
                                   for key, value in measured.items()})
                    if self.target is not None:
                        status["target_position"] = self.target[0].tolist()
                        status["target_rotation"] = self.target[1].tolist()
                except ArmFault:
                    pass
            return {**status, "enabled": self.enabled, "reason": self.reason, "fault": self.fault}

    def enable(self) -> None:
        with self.lock:
            if self.homing:
                raise RuntimeError("机械臂正在回初始位")
            if self.fault is not None:
                raise RuntimeError(f"机械臂已停机，请先恢复：{self.fault}")
            measured = self._measured()
            self.target = measured["position"].copy(), measured["rotation"].copy()
            self.enabled, self.reason, self.last_command = True, None, self.clock()

    def _require_enabled(self) -> None:
        self.check_watchdog()
        if not self.enabled:
            raise RuntimeError(self.reason or "机械臂未使能")

    def command(self, action) -> dict[str, Any]:
        with self.lock:
            self._require_enabled()
            measured = self._measured()
            target, executed, limited = next_target(
                action, self.target, (measured["position"], measured["rotation"]), self.config.limits)
            try:
                self.driver.move_to(*target)
            except ArmFault as exc:
                self.fault = str(exc)
                self._disable("机械臂已停机，需要人工恢复")
                raise
            self.target, self.last_command = target, self.clock()
            # As in simulation, only the sign moves the gripper; the value is recorded unchanged.
            gripper = float(np.sign(executed[6])) or self.gripper
            if gripper != self.gripper:
                self.driver.set_gripper(gripper > 0)
                self.gripper = gripper
            return {"executed": executed.tolist(), "limited": limited}

    def hold(self) -> None:
        """Keep the current target (policy inference, hand-over) without tripping the watchdog."""
        with self.lock:
            self._require_enabled()
            self.last_command = self.clock()

    def disable(self, reason: str = "已停止") -> None:
        """Stop accepting commands; a homing motion slows down where it is."""
        with self.lock:
            self._disable(reason)
            self.homing_cancelled.set()

    def recover(self) -> None:
        with self.lock:
            if self.homing:
                raise RuntimeError("机械臂正在回初始位")
            self._disable("已恢复，等待使能")
            self.driver.recover()
            self.fault, self.reason = None, "已恢复，等待使能"

    def home(self) -> None:
        with self.lock:
            if self.homing:
                raise RuntimeError("机械臂正在回初始位")
            if self.fault is not None:
                raise RuntimeError(f"机械臂已停机，请先恢复：{self.fault}")
            self._disable("正在回初始位")
            self.homing, self.homing_cancelled = True, threading.Event()
            cancelled = self.homing_cancelled

        def run():
            error = None
            try:
                self.driver.set_gripper(False)
                self.driver.home(cancelled)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                LOG.exception("Homing failed")
            with self.lock:
                self.homing, self.target, self.gripper = False, None, -1.0
                self.fault = error
                self.reason = ("回初始位失败，需要人工恢复" if error else "回初始位已中断" if cancelled.is_set()
                               else "已到初始位，等待使能")

        threading.Thread(target=run, daemon=True, name="robot-home").start()


class RobotServer:
    def __init__(self, config: RobotConfig, controller: ArmController, host: str, port: int | None = None):
        self.config, self.controller = config, controller
        self.token = config.raw["server"]["token"]
        self.stopping = threading.Event()
        self.busy = threading.Lock()
        self.listener = socket.create_server((host, config.raw["server"]["port"] if port is None else port))
        self.listener.settimeout(0.2)
        self.address = self.listener.getsockname()[:2]

    def serve_forever(self) -> None:
        threading.Thread(target=self._watchdog, daemon=True, name="robot-watchdog").start()
        while not self.stopping.is_set():
            try:
                connection, peer = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._client, args=(connection, peer), daemon=True, name="robot-client").start()

    def _watchdog(self) -> None:
        while not self.stopping.wait(0.02):
            self.controller.check_watchdog()

    def close(self) -> None:
        self.stopping.set()
        self.listener.close()
        self.controller.disable("控制服务已关闭")

    def _client(self, connection: socket.socket, peer) -> None:
        with connection:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.settimeout(5)
            stream = connection.makefile("rwb")
            owner = False
            try:
                hello = self._read(stream)
                if hello is None:
                    return
                owner = self.busy.acquire(blocking=False)
                try:
                    if not owner:
                        raise RuntimeError("另一个平台正在使用机械臂")
                    self._authenticate(hello)
                except Exception as exc:
                    self._write(stream, {"error": str(exc)})
                    return
                LOG.info("Platform connected: %s", peer[0])
                self._write(stream, {"ok": True, "protocol": PROTOCOL, "hz": self.config.hz,
                                     "driver": self.config.raw["driver"], "limits": self.config.limits.public()})
                connection.settimeout(None)
                while not self.stopping.is_set():
                    request = self._read(stream)
                    if request is None:
                        break
                    try:
                        self._write(stream, {"ok": True, **self._handle(request)})
                    except Exception as exc:
                        self._write(stream, {"error": str(exc) or type(exc).__name__})
            except (OSError, ValueError) as exc:
                LOG.warning("Platform connection failed: %s", exc)
            finally:
                if owner:
                    self.controller.disable("平台已断开，停在当前目标")
                    self.busy.release()

    def _authenticate(self, hello: dict[str, Any]) -> None:
        if hello.get("op") != "hello" or hello.get("protocol") != PROTOCOL:
            raise RuntimeError("平台与控制服务的版本不一致")
        if self.token is not None and not hmac.compare_digest(str(hello.get("token") or ""), self.token):
            raise RuntimeError("访问口令不正确")

    def _handle(self, request: dict[str, Any]) -> dict[str, Any]:
        controller, operation = self.controller, request.get("op")
        if operation in ("command", "hold"):
            try:
                result = controller.command(request.get("action")) if operation == "command" else controller.hold() or {}
            except ArmFault:
                result = {}
            state = controller.state()
            if state["fault"] is not None:  # the arm stopped itself during this step or since the last one
                raise RuntimeError(f"机械臂已停机：{state['fault']}")
            return {**result, "state": state}
        if operation in ("enable", "disable", "recover", "home"):
            getattr(controller, operation)()
        elif operation != "state":
            raise RuntimeError(f"Unknown operation: {operation}")
        return {"state": controller.state()}

    @staticmethod
    def _read(stream) -> dict[str, Any] | None:
        line = stream.readline(MAX_MESSAGE + 1)
        if not line:
            return None
        if len(line) > MAX_MESSAGE or not line.endswith(b"\n"):
            raise ValueError("Message too long")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("Messages must be JSON objects")
        return value

    @staticmethod
    def _write(stream, value: dict[str, Any]) -> None:
        stream.write(json.dumps(value, allow_nan=False).encode("utf-8") + b"\n")
        stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--local-config", type=Path, default=LOCAL_CONFIG)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_robot_config(args.config, args.local_config)
    mock = config.raw["driver"] == "mock"
    host = config.raw["server"]["host"] or ("127.0.0.1" if mock else None)
    if host is None or (not mock and not config.raw["server"]["token"]):
        parser.error("Set server.host and server.token in configs/devices/local/franka.yaml")
    driver = MockArm(config) if mock else FrankyDriver(config)
    server = RobotServer(config, ArmController(config, driver), host)
    LOG.info("Listening on %s:%d (%s arm); motion stays disabled until the platform enables it",
             *server.address, config.raw["driver"])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
