"""Strict robot configuration, shared by the platform and the control machine.

Imports only the standard library, NumPy and PyYAML: the control machine has no platform
environment. ``configs/devices/local/franka.yaml`` (not versioned) overrides single values.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "devices" / "franka.yaml"
LOCAL_CONFIG = CONFIG.parent / "local" / CONFIG.name
CAMERAS = ("agentview", "wrist")
# Franka Emika Robot (Panda, FER) limits from the manufacturer's specification, SI units.
PANDA_LIMITS = {
    "translation": {"velocity": 1.7, "acceleration": 13.0, "jerk": 6500.0},
    "rotation": {"velocity": 2.5, "acceleration": 25.0, "jerk": 12500.0},
    "elbow": {"velocity": 2.175, "acceleration": 10.0, "jerk": 5000.0},
}


def _merge(base: dict, override: dict, path: str = "") -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key not in result:
            raise ValueError(f"Unknown robot setting: {path}{key}")
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Robot setting must be a mapping: {path}{key}")
            result[key] = _merge(result[key], value, f"{path}{key}.")
        else:
            result[key] = copy.deepcopy(value)
    return result


def _number(value: Any, name: str, low: float, high: float) -> float:
    if type(value) not in (int, float) or not np.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Robot setting {name} must be a number in [{low}, {high}]")
    return float(value)


def _vector(value: Any, name: str, size: int, bound: float) -> np.ndarray:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"Robot setting {name} must list {size} numbers")
    return np.asarray([_number(item, name, -bound, bound) for item in value])


@dataclass(frozen=True)
class Limits:
    translation_scale: float
    rotation_scale: float
    translation_step: float
    rotation_step: float
    translation_lead: float
    rotation_lead: float
    workspace_min: np.ndarray
    workspace_max: np.ndarray

    def public(self) -> dict[str, Any]:
        return {key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in vars(self).items()}


@dataclass(frozen=True)
class RobotConfig:
    raw: dict[str, Any]
    limits: Limits
    hz: int
    watchdog_seconds: float
    home_joints: np.ndarray

    @property
    def simulated(self) -> bool:
        """Any mocked part makes the recording a test, never training data."""
        return "mock" in (self.raw["driver"], *(self.raw["cameras"][name]["driver"] for name in CAMERAS))


def _validate_camera(camera: dict[str, Any], name: str) -> None:
    if camera["driver"] not in ("realsense", "mock"):
        raise ValueError(f"{name}.driver must be realsense or mock")
    for key in ("model", "serial"):
        if camera[key] is not None and (not isinstance(camera[key], str) or not camera[key].strip()):
            raise ValueError(f"{name}.{key} must be quoted text or null")
    if camera["driver"] == "realsense" and camera["model"] is None and camera["serial"] is None:
        raise ValueError(f"{name} needs a model or a serial number")
    for key, low, high in (("width", 256, 4096), ("height", 256, 4096), ("fps", 20, 120)):
        if type(camera[key]) is not int or not low <= camera[key] <= high:
            raise ValueError(f"{name}.{key} must be an integer in [{low}, {high}]")
    if type(camera["rotate_180"]) is not bool:
        raise ValueError(f"{name}.rotate_180 must be true or false")
    if camera["crop"] is not None:
        crop = camera["crop"]
        if (not isinstance(crop, list) or len(crop) != 3 or any(type(value) is not int or value < 0 for value in crop)
                or crop[2] < 64 or crop[0] + crop[2] > camera["width"] or crop[1] + crop[2] > camera["height"]):
            raise ValueError(f"{name}.crop must be [left, top, side] inside the image")
    if camera["exposure"] is not None:
        _number(camera["exposure"], f"{name}.exposure", 1, 200000)


def validate(raw: dict[str, Any]) -> RobotConfig:
    if raw.get("schema_version") != 1 or raw["driver"] not in ("franka", "mock"):
        raise ValueError("Robot configuration needs schema_version 1 and driver franka or mock")
    hz = raw["control"]["hz"]
    if type(hz) is not int or hz != 20:
        raise ValueError("control.hz must be 20, the rate of the recordings and policies")
    control, values = raw["control"], raw["limits"]
    for group, maxima in PANDA_LIMITS.items():
        if raw["dynamics"][group].keys() != maxima.keys():
            raise ValueError(f"dynamics.{group} needs {sorted(maxima)}")
        for name, maximum in maxima.items():
            _number(raw["dynamics"][group][name], f"dynamics.{group}.{name}", 1e-3, maximum)
    limits = Limits(
        translation_scale=_number(control["translation_scale"], "control.translation_scale", 1e-4, 0.2),
        rotation_scale=_number(control["rotation_scale"], "control.rotation_scale", 1e-3, 1.0),
        translation_step=_number(values["translation_step"], "limits.translation_step", 1e-4, 0.05),
        rotation_step=_number(values["rotation_step"], "limits.rotation_step", 1e-3, 0.125),
        translation_lead=_number(values["translation_lead"], "limits.translation_lead", 1e-3, 0.10),
        rotation_lead=_number(values["rotation_lead"], "limits.rotation_lead", 1e-2, 0.8),
        workspace_min=_vector(values["workspace_min"], "limits.workspace_min", 3, 1.2),
        workspace_max=_vector(values["workspace_max"], "limits.workspace_max", 3, 1.2),
    )
    if np.any(limits.workspace_min >= limits.workspace_max):
        raise ValueError("limits.workspace_min must be below workspace_max on every axis")
    for group, step in (("translation", limits.translation_step), ("rotation", limits.rotation_step)):
        if step * hz > raw["dynamics"][group]["velocity"]:
            raise ValueError(f"limits.{group}_step needs {step * hz:g}/s, above dynamics.{group}.velocity")
        if step > getattr(limits, f"{group}_scale"):
            raise ValueError(f"limits.{group}_step exceeds one action unit")
    server = raw["server"]
    if type(server["port"]) is not int or not 1024 <= server["port"] <= 65535:
        raise ValueError("server.port must be in [1024, 65535]")
    if any(value is not None and not isinstance(value, str) for value in
           (server["host"], server["token"], server["robot_ip"])):
        raise ValueError("server.host, server.token and server.robot_ip must be text")
    home, gripper, cameras = raw["home"], raw["gripper"], raw["cameras"]
    _number(home["relative_speed"], "home.relative_speed", 0.01, 0.3)
    _number(gripper["open_width"], "gripper.open_width", 0.01, 0.08)
    _number(gripper["speed"], "gripper.speed", 0.01, 0.2)
    _number(gripper["force"], "gripper.force", 1, 70)
    _number(raw["takeover"]["motion_threshold"], "takeover.motion_threshold", 0.05, 0.9)
    for name in ("translation_gain", "rotation_gain"):
        _number(raw["takeover"][name], f"takeover.{name}", 0.05, 1.0)
    _vector(raw["proprioception"]["base_position"], "proprioception.base_position", 3, 5)
    _vector(raw["proprioception"]["tool_offset"], "proprioception.tool_offset", 3, 0.3)
    if cameras["resolution"] != 256:
        raise ValueError("cameras.resolution must be 256, the size of recordings and policy inputs")
    _number(cameras["max_age_ms"], "cameras.max_age_ms", 20, 1000)
    for name in CAMERAS:
        _validate_camera(cameras[name], f"cameras.{name}")
    return RobotConfig(raw=raw, limits=limits, hz=hz,
                       watchdog_seconds=_number(values["watchdog_ms"], "limits.watchdog_ms", 100, 1000) / 1000,
                       home_joints=_vector(home["joints"], "home.joints", 7, 3.8))


def load_robot_config(path: Path = CONFIG, local: Path | None = LOCAL_CONFIG) -> RobotConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if local is not None and Path(local).is_file():
        raw = _merge(raw, yaml.safe_load(Path(local).read_text(encoding="utf-8")) or {})
    return validate(raw)
