"""Task goals shared by Direct and Agentic policies."""

import json
from pathlib import Path


TASKS_PATH = Path(__file__).resolve().parents[1] / "config" / "tasks.json"


def load_tasks(path):
    tasks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError(f"{path} must map task names to prompts")
    for name, prompt in tasks.items():
        if not name.isidentifier() or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Invalid task name or empty prompt in {path}: {name!r}")
    return tasks


TASK_PROMPTS = load_tasks(TASKS_PATH)
