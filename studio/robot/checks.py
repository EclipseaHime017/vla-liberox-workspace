"""Connection checks of the real robot, one result per link. They only read: motion is never enabled."""
from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np

from studio.robot.cameras import DRIVERS, square
from studio.robot.client import RobotClient
from studio.robot.config import CAMERAS, RobotConfig

VIEWS = {"agentview": "第三视角", "wrist": "腕部"}


def _item(name: str, level: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "level": level, "detail": detail, **extra}


def check_arm(config: RobotConfig, client_factory: Callable[[RobotConfig], Any] = RobotClient,
              reads: int = 20) -> list[dict[str, Any]]:
    """Platform → control machine → arm, from state requests at the control rate."""
    service, arm, gripper = "平台 → 控制服务", "控制服务 → 机械臂", "夹爪"
    try:
        client = client_factory(config)
    except (RuntimeError, OSError) as exc:
        return [_item(service, "error", str(exc))]
    try:
        period, trips = 1 / config.hz, []
        for _ in range(reads):
            started = time.perf_counter()
            state = client.state()
            trips.append(time.perf_counter() - started)
            time.sleep(max(0.0, period - trips[-1]))
    except RuntimeError as exc:
        return [_item(service, "error", str(exc))]
    finally:
        client.close()
    slowest = max(trips)
    detail = f"往返 {np.median(trips) * 1000:.1f} ms，最长 {slowest * 1000:.1f} ms（{reads} 次）"
    late = slowest > period
    items = [_item(service, "warning" if late else "ok",
                   detail + (f"；超过 {period * 1000:.0f} ms 的控制周期，检查网线和交换机" if late else ""))]
    if state["fault"] is not None:
        return [*items, _item(arm, "error", f"机械臂已停机：{state['fault']}。排除原因后在「真机」页恢复")]
    if state["homing"]:
        return [*items, _item(arm, "warning", "机械臂正在运动，停下后再测试")]
    position = state["position"]
    outside = np.any(position < config.limits.workspace_min) or np.any(position > config.limits.workspace_max)
    items.append(_item(arm, "warning" if outside else "ok",
                       f"末端位置（{'，'.join(f'{value:.3f}' for value in position)}）m，基座坐标系"
                       + ("；在设定的工作空间之外" if outside else "")))
    items.append(_item(gripper, "error", state["gripper_error"]) if state["gripper_error"]
                 else _item(gripper, "ok", f"张开宽度 {state['gripper_width'] * 1000:.0f} mm"))
    return items


def _measure(camera, settings: dict[str, Any], resolution: int, max_age_ms: float, seconds: float) -> dict[str, Any]:
    import cv2

    deadline = time.monotonic() + 5
    while True:  # the stream needs a moment to start
        try:
            camera.read()
            break
        except RuntimeError:
            if time.monotonic() > deadline:
                raise
    stamps = [time.monotonic()]
    while stamps[-1] - stamps[0] < seconds:
        frame = camera.read()
        stamps.append(time.monotonic())
    rate, gap = (len(stamps) - 1) / (stamps[-1] - stamps[0]), max(np.diff(stamps)) * 1000
    level, note = "ok", ""
    if gap > max_age_ms:
        level, note = "error", f"；超过 {max_age_ms:.0f} ms，运行会因画面中断而停止"
    elif rate < 0.9 * settings["fps"]:
        level, note = "warning", f"；低于设定的 {settings['fps']} 帧/秒，检查 USB 接口和曝光"
    view = cv2.cvtColor(square(frame, resolution, settings), cv2.COLOR_RGB2BGR)
    jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    return {"level": level, "detail": f"{camera.description}；{rate:.1f} 帧/秒，最长间隔 {gap:.0f} ms{note}",
            "image": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode('ascii')}"}


def check_cameras(config: RobotConfig, seconds: float = 2.0) -> list[dict[str, Any]]:
    """Both views stream together, as in an episode, but one failing camera does not hide the other."""
    settings = config.raw["cameras"]
    cameras: dict[str, Any] = {}

    def run(name: str) -> dict[str, Any]:
        try:
            return _measure(cameras[name], settings[name], settings["resolution"], settings["max_age_ms"], seconds)
        except Exception as exc:
            return {"level": "error", "detail": f"{type(exc).__name__}: {exc}"}

    results: dict[str, Any] = {}
    try:
        for name in CAMERAS:
            try:
                cameras[name] = DRIVERS[settings[name]["driver"]](settings[name])
            except Exception as exc:
                results[name] = {"level": "error", "detail": str(exc) or type(exc).__name__}
        with ThreadPoolExecutor(len(CAMERAS)) as pool:
            results.update(zip(cameras, pool.map(run, list(cameras))))
    finally:
        for camera in cameras.values():
            camera.close()
    return [_item(VIEWS[name], **results[name]) for name in CAMERAS]
