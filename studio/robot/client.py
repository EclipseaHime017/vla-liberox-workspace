"""Platform side of the motion server connection."""
from __future__ import annotations

import json
import socket
import threading
from typing import Any

import numpy as np

from studio.robot.config import RobotConfig
from studio.robot.server import MAX_MESSAGE, PROTOCOL


class RobotError(RuntimeError):
    """The motion server refused a request or the connection was lost."""


def _arrays(state: dict[str, Any]) -> dict[str, Any]:
    return {key: np.asarray(value, dtype=np.float64) if isinstance(value, list) else value
            for key, value in state.items()}


class RobotClient:
    def __init__(self, config: RobotConfig, host: str | None = None, port: int | None = None, *, timeout: float = 1.0):
        server = config.raw["server"]
        host = host or server["host"] or ("127.0.0.1" if config.raw["driver"] == "mock" else None)
        if host is None:
            raise RobotError("请在 configs/devices/local/franka.yaml 设置 server.host")
        self._lock = threading.Lock()
        try:
            self._socket = socket.create_connection((host, port or server["port"]), timeout=timeout)
        except OSError as exc:
            raise RobotError(f"无法连接机械臂控制服务：{exc}") from exc
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._stream = self._socket.makefile("rwb")
        self.closed = False
        try:
            hello = self._request({"op": "hello", "protocol": PROTOCOL, "token": server["token"]})
            # Recorded actions are only meaningful with the units and limits both sides agree on.
            if hello["hz"] != config.hz or hello["limits"] != config.limits.public() or hello["driver"] != config.raw["driver"]:
                raise RobotError("控制机与平台的机械臂配置不一致，请同步 configs/devices/franka.yaml")
        except BaseException:
            self.close()
            raise
        self.limits = hello["limits"]

    def _request(self, value: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self.closed:
                raise RobotError("机械臂连接已关闭")
            try:
                self._stream.write(json.dumps(value, allow_nan=False).encode("utf-8") + b"\n")
                self._stream.flush()
                line = self._stream.readline(MAX_MESSAGE + 1)
                if not line.endswith(b"\n"):
                    raise OSError("connection closed")
                answer = json.loads(line)
            except (OSError, ValueError) as exc:
                # A late answer would be read as the answer to the next request.
                self._shut()
                raise RobotError(f"机械臂连接中断：{exc}") from exc
        if "error" in answer:
            raise RobotError(answer["error"])
        return answer

    def state(self) -> dict[str, Any]:
        return _arrays(self._request({"op": "state"})["state"])

    def command(self, action) -> tuple[np.ndarray, bool, dict[str, Any]]:
        """(executed action, whether a limit changed it, state after accepting the command)."""
        answer = self._request({"op": "command", "action": np.asarray(action, dtype=np.float64).tolist()})
        return np.asarray(answer["executed"], dtype=np.float32), bool(answer["limited"]), _arrays(answer["state"])

    def hold(self) -> dict[str, Any]:
        return _arrays(self._request({"op": "hold"})["state"])

    def enable(self): return _arrays(self._request({"op": "enable"})["state"])
    def disable(self): return _arrays(self._request({"op": "disable"})["state"])
    def recover(self): return _arrays(self._request({"op": "recover"})["state"])
    def home(self): return _arrays(self._request({"op": "home"})["state"])

    def _shut(self) -> None:
        self.closed = True
        for resource in (self._stream, self._socket):
            try:
                resource.close()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            self._shut()
