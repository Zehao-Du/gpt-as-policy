"""Read HexaShell episode records without connecting to the policy or robot."""

import json
import re

RUN = re.compile(r"[A-Za-z0-9_-]+")
IMAGE = re.compile(r"(?:pictures/[0-9]+_[a-zA-Z0-9_-]+|frames/cell[0-9]+_(?:head|left_wrist|right_wrist))\.jpg")


def _read(path):
    if path.is_symlink():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""


def _object(text):
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def _rows(path):
    # The last JSONL record can be partially written during a refresh.
    return [row for line in _read(path).splitlines() if (row := _object(line))]


def _turn_pictures(run, replies, images):
    # Compaction can remove earlier turns. Never infer alignment from file times.
    try:
        messages = json.loads(_read(run / "transcript.json"))
    except ValueError:
        return {}
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return {}
    if sum(m.get("role") == "assistant" for m in messages) != len(replies):
        return {}
    by_turn = {}
    turn = 0
    for message in messages:
        if message.get("role") == "assistant":
            turn += 1
        parts = message.get("content")
        if turn and message.get("role") == "user" and isinstance(parts, list):
            for part in parts:
                if isinstance(part, dict) and part.get("type") == "picture" and part.get("file") in images:
                    by_turn.setdefault(turn, []).append(part["file"])
    return by_turn


class EpisodeStore:
    def __init__(self, directory):
        self.directory = directory / "agentic"

    def _run(self, name):
        if self.directory.is_symlink() or not RUN.fullmatch(name):
            return None
        path = self.directory / name
        return path if path.is_dir() and not path.is_symlink() else None

    def runs(self):
        items = []
        if self.directory.is_dir() and not self.directory.is_symlink():
            for path in self.directory.iterdir():
                if not self._run(path.name):
                    continue
                try:
                    revision = max(p.lstat().st_mtime_ns for p in path.iterdir()
                                   if p.name in ("events.jsonl", "cells.jsonl", "states.jsonl",
                                                 "prompt.md", "result.json", "transcript.json", "frames", "pictures"))
                except (OSError, ValueError):
                    continue
                items.append(dict(id=path.name, revision=str(revision)))
        return sorted(items, key=lambda r: int(r["revision"]), reverse=True)

    def image(self, name, relative):
        run = self._run(name)
        if not run or not IMAGE.fullmatch(relative):
            return None
        path = run / relative
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return None
        return path

    def episode(self, name):
        run = self._run(name)
        if not run:
            return None
        events = _rows(run / "events.jsonl")
        start = next((e for e in events if e.get("kind") == "start"), {})
        result = _object(_read(run / "result.json"))
        settings = result.get("settings") or start.get("settings") or {}
        prompt = _read(run / "prompt.md")
        card = prompt.partition("# Task card")[2].strip()
        robot = next((_object(line) for line in card.splitlines()
                      if line.startswith("{") and '"execution_enabled"' in line), {})
        images = []
        for folder in ("frames", "pictures"):
            if (run / folder).is_symlink():
                continue
            for path in sorted((run / folder).glob("*.jpg")):
                relative = path.relative_to(run).as_posix()
                if self.image(name, relative):
                    images.append(relative)
        replies = [e for e in events if e.get("kind") == "reply"]
        return dict(id=name, task=result.get("task") or (start.get("card") or {}).get("task"),
                    instruction=result.get("instruction") or card.partition("\n")[0],
                    model=settings.get("model"), effort=settings.get("reasoning_effort"),
                    execute=robot.get("execution_enabled"), prompt=prompt,
                    end=result.get("end"), finish=result.get("finish"), errors=result.get("errors"),
                    tokens=result.get("tokens"), seconds=result.get("seconds"),
                    replies=replies, turn_images=_turn_pictures(run, replies, set(images)),
                    cells=_rows(run / "cells.jsonl"), states=_rows(run / "states.jsonl"),
                    images=images)


def preview_episode(events):
    parts = events[0]["input"]["input"][0]["content"]
    photos = [p["image_url"] for p in parts if p["type"] == "input_image"][:3]
    return dict(id="demo", task="red_cube_bowl", instruction="将红色小方块放到碗里",
                model="Codex CLI", effort="medium", execute=False, end="finish",
                finish=dict(status="keep_partial", summary="仅预览了抓取路径。"),
                replies=[dict(turn=1, text="Check the approach path.", seconds=3.2, calls=["python"]),
                         dict(turn=2, text="Preview complete.", seconds=1.4, calls=["finish"])],
                cells=[dict(cell=1, turn=1, step_before=0, step_after=0, seconds=.1,
                            code="print(robot.goto('right', by=(0,0,.01), dry_run=True))",
                            output="Preview only", calls=[dict(name="goto", s=.1,
                            args="'right', by=(0,0,.01), dry_run=True")])],
                states=[dict(step=0, arms=dict(right=dict(xyz=[.31,.15,.22], gripper_mm=45)))],
                images=photos)
