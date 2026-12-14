"""Latest upright, square RGB frame of the two policy cameras."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import numpy as np

from studio.robot.config import CAMERAS


def square(frame: np.ndarray, size: int, settings: dict[str, Any]) -> np.ndarray:
    """The configured square of an RGB image, upright, resized for the policy."""
    import cv2

    if settings["rotate_180"]:
        frame = frame[::-1, ::-1]
    height, width = frame.shape[:2]
    side = min(height, width)
    left, top, side = settings["crop"] or ((width - side) // 2, (height - side) // 2, side)
    crop = np.ascontiguousarray(frame[top:top + side, left:left + side])
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def find_realsense(devices: list[tuple[str, str]], settings: dict[str, Any]) -> str:
    """Serial number of the configured camera among connected ``(name, serial)`` devices."""
    model, serial = settings["model"], settings["serial"]
    # "D435" also names a D435i: compare whole words without the sensor suffix.
    matches = [(name, number) for name, number in devices
               if (serial is None or number == serial)
               and (model is None or model.lower() in (word.lower().rstrip("i") for word in name.split())
                    or model.lower() in name.lower().split())]
    wanted = " ".join(filter(None, (model, serial and f"序列号 {serial}")))
    connected = "、".join(f"{name}（{number}）" for name, number in devices) or "无"
    if not matches:
        raise RuntimeError(f"没有找到相机 {wanted}；已连接：{connected}")
    if len(matches) > 1:
        raise RuntimeError(f"有多台相机符合 {wanted}，请在本机配置里填写序列号；已连接：{connected}")
    return matches[0][1]


class RealSenseCamera:
    def __init__(self, settings: dict[str, Any]):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("没有安装 RealSense 相机库，请运行 python envs/setup.py --role robot") from exc

        devices = [(device.get_info(rs.camera_info.name), device.get_info(rs.camera_info.serial_number))
                   for device in rs.context().query_devices()]
        self.pipeline, config = rs.pipeline(), rs.config()
        config.enable_device(find_realsense(devices, settings))
        config.enable_stream(rs.stream.color, settings["width"], settings["height"], rs.format.rgb8, settings["fps"])
        device = self.pipeline.start(config).get_device()
        info = rs.camera_info
        usb = device.get_info(info.usb_type_descriptor) if device.supports(info.usb_type_descriptor) else "未知"
        self.description = f"{device.get_info(info.name)}，序列号 {device.get_info(info.serial_number)}，USB {usb}"
        # The colour image comes from an RGB sensor or, on the D405, from the stereo module.
        sensor = next(item for item in device.query_sensors()
                      if any(profile.stream_type() == rs.stream.color for profile in item.get_stream_profiles()))
        if settings["exposure"] is None:
            sensor.set_option(rs.option.enable_auto_exposure, 1)
        else:
            sensor.set_option(rs.option.enable_auto_exposure, 0)
            sensor.set_option(rs.option.exposure, settings["exposure"])

    def read(self) -> np.ndarray:
        return np.asanyarray(self.pipeline.wait_for_frames(1000).get_color_frame().get_data()).copy()

    def close(self) -> None:
        self.pipeline.stop()


class MockCamera:
    """A moving test pattern whose top is dark, so a wrong orientation is visible."""

    def __init__(self, settings: dict[str, Any]):
        self.settings, self.count = settings, 0
        self.tint = 1 if settings["model"] == "D405" else 0
        self.description = f"模拟相机 {settings['model'] or ''}".strip()

    def read(self) -> np.ndarray:
        time.sleep(1 / self.settings["fps"])
        height, width = self.settings["height"], self.settings["width"]
        frame = np.zeros((height, width, 3), np.uint8)
        frame[..., self.tint] = np.linspace(20, 220, height, dtype=np.uint8)[:, None]
        self.count += 1
        frame[:, (self.count * 4) % width] = 255
        return frame

    def close(self) -> None:
        pass


DRIVERS = {"realsense": RealSenseCamera, "mock": MockCamera}


class CameraPair:
    """One reader thread per camera keeps only the newest frame."""

    def __init__(self, settings: dict[str, Any], *, clock: Callable[[], float] = time.monotonic):
        self.settings, self.clock = settings, clock
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._frames: dict[str, tuple[float, np.ndarray]] = {}
        self._errors: dict[str, str] = {}
        self._devices: dict[str, Any] = {}
        try:
            for name in CAMERAS:
                self._devices[name] = DRIVERS[settings[name]["driver"]](settings[name])
        except BaseException:
            self.close()
            raise
        self._threads = [threading.Thread(target=self._read, args=(name,), daemon=True, name=f"camera-{name}")
                         for name in CAMERAS]
        for thread in self._threads:
            thread.start()

    def _read(self, name: str) -> None:
        while not self._stop.is_set():
            try:
                frame = square(self._devices[name].read(), self.settings["resolution"], self.settings[name])
                with self._lock:
                    self._frames[name] = self.clock(), frame
                    self._errors.pop(name, None)
            except Exception as exc:
                with self._lock:
                    self._errors[name] = f"{type(exc).__name__}: {exc}"
                self._stop.wait(0.2)

    def latest(self) -> dict[str, np.ndarray]:
        """Both newest frames; a camera that stopped delivering is an error, never an old image."""
        now = self.clock()
        with self._lock:
            for name in CAMERAS:
                stamp = self._frames.get(name, (None, None))[0]
                if stamp is None or (now - stamp) * 1000 > self.settings["max_age_ms"]:
                    raise RuntimeError(f"相机 {name} 没有新画面" + (f"：{self._errors[name]}" if name in self._errors else ""))
            return {name: self._frames[name][1] for name in CAMERAS}

    def wait_ready(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.latest()
                return
            except RuntimeError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

    def close(self) -> None:
        self._stop.set()
        for thread in getattr(self, "_threads", ()):
            thread.join(timeout=2)
        for device in self._devices.values():
            device.close()
