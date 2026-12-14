"""Real-robot tasks: a prompt without BDDL, initial states or a simulator."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

from core.paths import CONFIGS
from studio.storage.files import atomic_write_yaml

TASKS = CONFIGS / "tasks" / "local" / "real_robot.yaml"  # written by the 真机任务 tool, not versioned
PROMPT_LIMIT, LABEL_LIMIT = 200, 80


def load_real_tasks(path: Path = TASKS) -> dict[str, dict[str, Any]]:
    """The defined tasks in file order; a missing file means none."""
    if not path.exists():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        mark = getattr(exc, "problem_mark", None)
        where = "" if mark is None else f"，第 {mark.line + 1} 行附近有语法错误"
        raise ValueError(f"真机任务文件无法解析{where}（{path}）") from exc
    if (not isinstance(raw, dict) or raw.keys() != {"schema_version", "tasks"} or raw["schema_version"] != 1
            or not isinstance(raw["tasks"], list)):
        raise ValueError(f"真机任务文件只能包含 schema_version: 1 和 tasks 列表（{path}）")
    result: dict[str, dict[str, Any]] = {}
    for task in raw["tasks"]:
        if not isinstance(task, dict) or task.keys() != {"task_id", "label", "prompt"}:
            raise ValueError(f"每个真机任务需要且只能有 task_id、label 和 prompt（{path}）")
        identifier = task["task_id"]
        if not isinstance(identifier, str) or re.fullmatch(r"REAL::[a-z0-9][a-z0-9_]{0,80}", identifier) is None:
            raise ValueError(f"真机任务 ID 应为 REAL:: 加小写字母、数字或下划线，不能是 {identifier!r}（{path}）")
        if identifier in result or any(not isinstance(task[key], str) or not task[key].strip() for key in ("label", "prompt")):
            raise ValueError(f"真机任务重复或内容为空：{identifier}（{path}）")
        name = identifier.removeprefix("REAL::")
        result[identifier] = {
            "task_id": identifier, "level": "REAL", "task_name": f"real_{name}", "prompt": task["prompt"].strip(),
            "family_id": identifier, "family_label": task["label"].strip(), "prompt_variant": None,
            "scene_level": "REAL", "platform": "real", "available": True,
            "init_state_count": 1, "init_state_index_min": 0, "init_state_index_max": 0,
        }
    return result


def _save(tasks: dict[str, dict[str, Any]], path: Path) -> None:
    atomic_write_yaml(path, {"schema_version": 1, "tasks": [
        {"task_id": task["task_id"], "label": task["family_label"], "prompt": task["prompt"]} for task in tasks.values()]})


def add_real_task(prompt: str, label: str = "", path: Path = TASKS,
                  recorded: Mapping[str, set[str]] = MappingProxyType({})) -> str:
    """Define a task and return its ID, which follows the prompt.

    ``recorded`` maps task IDs to the prompts of their recordings: an ID is never reused for another prompt.
    """
    prompt = " ".join(prompt.split())
    label = " ".join(label.split()) or prompt[:LABEL_LIMIT].strip()
    if not prompt:
        raise ValueError("请填写提示词")
    for name, value, limit in (("提示词", prompt, PROMPT_LIMIT), ("名称", label, LABEL_LIMIT)):
        if len(value) > limit:
            raise ValueError(f"{name}最多 {limit} 个字符，现在有 {len(value)} 个")
    tasks = load_real_tasks(path)
    if any(task["family_label"] == label for task in tasks.values()):
        raise ValueError(f"已有名为「{label}」的任务，请换一个名称")
    base = (re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:60].strip("_")
            or f"task_{hashlib.sha256(prompt.encode()).hexdigest()[:8]}")
    identifier, number = f"REAL::{base}", 2
    while identifier in tasks or recorded.get(identifier, {prompt}) != {prompt}:
        identifier, number = f"REAL::{base}_{number}", number + 1
    _save({**tasks, identifier: {"task_id": identifier, "family_label": label, "prompt": prompt}}, path)
    return identifier


def remove_real_task(identifier: str, path: Path = TASKS) -> None:
    tasks = load_real_tasks(path)
    if tasks.pop(identifier, None) is None:
        raise ValueError(f"没有这个真机任务：{identifier}")
    _save(tasks, path)
