"""Local, read-only dashboard for ALOHA GPT request and response traces."""

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid

from ..tools.configuration import default_trace_dir


def summarize_event(event):
    """Derive a display summary from the exact GPT request and response."""
    summary = dict(event)
    response = event.get("output")
    if not isinstance(response, dict):
        return summary
    usage = response.get("usage") or {}
    try:
        cost = Decimal(str(usage["cost"]))
        if cost.is_finite() and cost >= 0:
            summary["cost_usd"] = str(cost)
    except (KeyError, InvalidOperation, TypeError):
        pass
    try:
        messages = event["input"]["input"]
        user = next(item for item in messages if item.get("role") == "user")
        input_text = next(part["text"] for part in user["content"]
                          if part.get("type") == "input_text")
        request_data = json.loads(input_text)
        feedback = request_data["right_feedback"]
        output_text = next(part["text"] for item in response["output"]
                           for part in item.get("content", [])
                           if part.get("type") == "output_text")
        output = json.loads(output_text)
        if output.get("stop_reason") in ("task_complete", "no_safe_step"):
            summary["stop_reason"] = output["stop_reason"]
        if isinstance(output.get("action_reason"), str) and output["action_reason"].strip():
            summary["action_reason"] = output["action_reason"].strip()
        if output.get("grasp_status") in ("held", "missed_aligned", "missed_misaligned", "uncertain"):
            summary["grasp_status"] = output["grasp_status"]
        if output.get("fingertip_table_relation") in (
                "clearly_above", "near_table", "possible_contact", "unknown"):
            summary["fingertip_table_relation"] = output["fingertip_table_relation"]
        left = output.get("left_targets")
        if (isinstance(left, list) and left and all(
                isinstance(row, list) and len(row) == 7 and
                all(type(x) in (float, int) and math.isfinite(x) for x in row) for row in left)):
            summary["left_targets"] = left
        targets = output.get("right_targets")
        if targets is None:
            targets = [output["right_target"]]
        if request_data.get("output_mode") in ("abs_eef", "rel_eef"):
            eef_feedback = request_data.get("right_eef_feedback")
            if (isinstance(eef_feedback, list) and len(eef_feedback) == 7
                    and isinstance(targets, list) and targets
                    and all(isinstance(target, list) and len(target) == 7 for target in targets)
                    and all(type(value) in (int, float) and math.isfinite(value)
                            for value in eef_feedback + [v for target in targets for v in target])):
                summary["output_mode"] = request_data["output_mode"]
                summary["eef_feedback"] = eef_feedback
                summary["eef_targets"] = targets
            return summary
        if (len(feedback) == 7 and isinstance(targets, list) and targets
                and all(isinstance(target, list) and len(target) == 7 for target in targets)
                and all(type(value) in (int, float) and math.isfinite(value)
                        for value in feedback + [value for target in targets for value in target])):
            summary["right_feedback"] = feedback
            summary["right_targets"] = targets
            summary["right_deltas"] = [[t - f for t, f in zip(target, feedback)]
                                       for target in targets]
            if len(targets) == 1:
                summary["right_target"] = targets[0]
                summary["right_delta"] = summary["right_deltas"][0]
    except (KeyError, StopIteration, TypeError, ValueError, json.JSONDecodeError):
        pass
    return summary


class TraceStore:
    """Write one file per GPT call, without headers or credentials."""

    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else default_trace_dir()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.directory.chmod(0o700)
        self._lock = threading.Lock()

    def _write(self, event):
        path = self.directory / (event["id"] + ".json")
        temporary = self.directory / (event["id"] + ".tmp")
        data = json.dumps(event, ensure_ascii=False).encode("utf-8")
        with self._lock:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            os.replace(temporary, path)

    def begin(self, body):
        event = {"id": f"{time.time_ns()}-{uuid.uuid4().hex}",
                 "started_at": datetime.now(timezone.utc).isoformat(),
                 "status": "pending", "input": body}
        self._write(event)
        return event

    def finish(self, event, *, response=None, error=None, duration_s=None):
        event = dict(event)
        event["status"] = "error" if error is not None else "completed"
        event["duration_s"] = duration_s
        if error is not None:
            event["error"] = str(error)
        else:
            event["output"] = response
        self._write(event)

    def list_events(self):
        paths = sorted(self.directory.glob("*.json"), reverse=True)
        events = []
        for path in paths:
            try:
                events.append(summarize_event(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, json.JSONDecodeError):
                continue
        return events


def serve(*args, **kwargs):
    from ..tools.dashboard import serve as start
    return start(*args, **kwargs)


def main(argv=None):
    from ..tools.dashboard import main as start
    return start(argv)


if __name__ == "__main__":
    main()
