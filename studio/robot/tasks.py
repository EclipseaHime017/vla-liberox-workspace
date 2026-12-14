"""Real-robot tasks: a prompt without BDDL, initial states or a simulator."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from core.paths import CONFIGS

TASKS = CONFIGS / "tasks" / "real_robot.yaml"


def load_real_tasks(path: Path = TASKS) -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.keys() != {"schema_version", "tasks"} or raw["schema_version"] != 1:
        raise ValueError(f"Invalid real-robot task file: {path}")
    result: dict[str, dict[str, Any]] = {}
    for task in raw["tasks"] or []:
        if not isinstance(task, dict) or task.keys() != {"task_id", "label", "prompt"}:
            raise ValueError("A real-robot task needs exactly task_id, label and prompt")
        identifier = task["task_id"]
        if not isinstance(identifier, str) or re.fullmatch(r"REAL::[a-z0-9][a-z0-9_]{0,80}", identifier) is None:
            raise ValueError(f"Real-robot task IDs look like REAL::pick_and_place, not {identifier!r}")
        if identifier in result or any(not isinstance(task[key], str) or not task[key].strip() for key in ("label", "prompt")):
            raise ValueError(f"Duplicate or incomplete real-robot task: {identifier}")
        name = identifier.removeprefix("REAL::")
        result[identifier] = {
            "task_id": identifier, "level": "REAL", "task_name": f"real_{name}", "prompt": task["prompt"].strip(),
            "family_id": identifier, "family_label": task["label"].strip(), "prompt_variant": None,
            "scene_level": "REAL", "platform": "real", "available": True,
            "init_state_count": 1, "init_state_index_min": 0, "init_state_index_max": 0,
        }
    return result
