"""Shared Codex CLI process, event and response handling."""

from datetime import datetime
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time


LOGGER = logging.getLogger(__name__)


def _usage_summary(usage):
    if not isinstance(usage, dict):
        return "unavailable (no turn.completed usage)"
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    cached_tokens = usage.get("cached_input_tokens")
    if (type(input_tokens) is not int or input_tokens < 0 or
            type(output_tokens) is not int or output_tokens < 0):
        return "unavailable (incomplete token counts)"
    cached = f" cached_input={cached_tokens}" if type(cached_tokens) is int and cached_tokens >= 0 else ""
    return (f"input={input_tokens}{cached} output={output_tokens} "
            f"total={input_tokens + output_tokens}")


def output_json(response):
    if response.get("status") != "completed":
        raise ValueError(f"GPT response status: {response.get('status')}")
    pieces = [part["text"] for item in response.get("output", [])
              if item.get("type") == "message" for part in item.get("content", [])
              if part.get("type") == "output_text"]
    if len(pieces) != 1:
        raise ValueError("Expected one GPT JSON output")
    return json.loads(pieces[0])


class CodexTransport:
    """Adapt a Codex final JSON response to the existing policy response shape."""

    def __init__(self, codex_home, *, model=None, trace_store=None, timeout=180,
                 reasoning_effort="xhigh", http_proxy=None, all_proxy=None):
        self.home = Path(codex_home).expanduser().resolve()
        if not self.home.is_dir() or not (self.home / "config.toml").is_file():
            raise ValueError(f"Invalid CODEX_HOME: {self.home}")
        self.executable = shutil.which("codex")
        if self.executable is None:
            raise ValueError("codex CLI is not on PATH")
        self.trace_store = trace_store
        self.timeout = timeout
        if model is not None and not model.strip():
            raise ValueError("Expected a nonempty Codex model ID")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.http_proxy = http_proxy
        self.all_proxy = all_proxy
        self.round_number = 0

    @staticmethod
    def _prepare(body, directory):
        """Return schema path, image paths and prompt for a policy turn."""
        raise NotImplementedError

    def _command(self, directory):
        command = [self.executable, "exec", "-c",
                   f"model_reasoning_effort={self.reasoning_effort}",
                   "--sandbox", "read-only", "--cd", str(directory)]
        if self.model is not None:
            command.extend(["--model", self.model])
        return command

    def request(self, body):
        event = self.trace_store.begin(body) if self.trace_store is not None else None
        started = time.monotonic()
        process_started = None
        round_number = None
        state = {"thread_id": None, "thread_started": False,
                 "prompt_submitted": False, "conversation_started": None, "usage": None,
                 "errors": []}
        state_lock = threading.Lock()
        try:
            with tempfile.TemporaryDirectory(prefix="aloha-codex-") as temporary:
                directory = Path(temporary)
                schema_path, image_paths, prompt = self._prepare(body, directory)
                answer_path = directory / "answer.json"
                command = self._command(directory) + ["--skip-git-repo-check",
                           "--output-schema", str(schema_path),
                           "--output-last-message", str(answer_path), "--json"]
                for image_path in image_paths:
                    command += ["--image", str(image_path)]
                environment = os.environ.copy()
                environment["CODEX_HOME"] = str(self.home)
                if self.http_proxy is not None:
                    environment["http_proxy"] = self.http_proxy
                    environment["https_proxy"] = self.http_proxy
                    environment["HTTP_PROXY"] = self.http_proxy
                    environment["HTTPS_PROXY"] = self.http_proxy
                if self.all_proxy is not None:
                    environment["ALL_PROXY"] = self.all_proxy
                    environment["all_proxy"] = self.all_proxy
                process = subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, env=environment, start_new_session=True)
                self.round_number += 1
                round_number = self.round_number
                process_started = time.monotonic()
                stderr_tail = bytearray()

                def log_conversation_start():
                    if (state["thread_started"] and state["prompt_submitted"] and
                            state["conversation_started"] is None):
                        state["conversation_started"] = time.monotonic()
                        LOGGER.info("Codex round %d conversation started, prompt submitted at %s",
                                    round_number,
                                    datetime.now().astimezone().isoformat(timespec="milliseconds"))

                def read_events():
                    for line in process.stdout:
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(record, dict):
                            continue
                        if record.get("type") == "thread.started":
                            with state_lock:
                                state["thread_started"] = True
                                state["thread_id"] = record.get("thread_id")
                                log_conversation_start()
                        elif record.get("type") == "turn.completed" and isinstance(record.get("usage"), dict):
                            with state_lock:
                                state["usage"] = record["usage"]
                        elif record.get("type") in ("error", "turn.failed"):
                            error = record.get("error") or record.get("message") or record
                            message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
                            with state_lock:
                                state["errors"].append(message[:8192])
                                state["errors"] = state["errors"][-3:]

                def drain_stderr():
                    while chunk := process.stderr.read(65536):
                        stderr_tail.extend(chunk)
                        if len(stderr_tail) > 8192:
                            del stderr_tail[:-8192]

                output_thread = threading.Thread(target=read_events, daemon=True)
                error_thread = threading.Thread(target=drain_stderr, daemon=True)
                output_thread.start()
                error_thread.start()
                timed_out = False
                pipe_broken = False
                try:
                    try:
                        process.stdin.write(prompt.encode("utf-8"))
                        process.stdin.close()
                    except BrokenPipeError:
                        pipe_broken = True
                        try:
                            process.stdin.close()
                        except BrokenPipeError:
                            pass
                    if not pipe_broken:
                        with state_lock:
                            state["prompt_submitted"] = True
                            log_conversation_start()
                    remaining = max(0, self.timeout - (time.monotonic() - process_started))
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    process.wait()
                    output_thread.join()
                    error_thread.join()
                    process.stdout.close()
                    process.stderr.close()
                details = []
                if state["errors"]:
                    details.append("Codex events: " + " | ".join(state["errors"]))
                if stderr_tail.strip():
                    details.append("Codex stderr: " + stderr_tail.decode("utf-8", errors="replace").strip())
                detail = "\n" + "\n".join(details) if details else ""
                if timed_out:
                    raise TimeoutError(f"Codex decision exceeded {self.timeout:g} seconds{detail}")
                if pipe_broken:
                    raise RuntimeError(f"Codex closed its input before receiving the prompt (status {process.returncode}){detail}")
                if process.returncode != 0:
                    raise RuntimeError(f"Codex decision exited with status {process.returncode}{detail}")
                answer = json.loads(answer_path.read_text(encoding="utf-8"))
                if not isinstance(answer, dict):
                    raise ValueError("Codex decision must be a JSON object")
                response = {"status": "completed", "output": [{"type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(answer)}]}]}
                if state["thread_id"] is not None:
                    response["codex_thread_id"] = state["thread_id"]
                if state["usage"] is not None:
                    response["usage"] = state["usage"]
        except Exception as exc:
            if process_started is not None:
                reference = state["conversation_started"] or process_started
                LOGGER.warning("Codex round %d ended without a valid response after %.2f s: %s",
                               round_number, time.monotonic() - reference, exc)
                LOGGER.info("Codex round %d tokens: %s", round_number,
                            _usage_summary(state["usage"]))
            if event is not None:
                self.trace_store.finish(event, error=exc, duration_s=time.monotonic() - started)
            raise
        if state["conversation_started"] is None:
            LOGGER.warning("Codex round %d returned without a thread.started event", round_number)
        else:
            LOGGER.info("Codex round %d returned %.2f s after conversation start",
                        round_number, time.monotonic() - state["conversation_started"])
        LOGGER.info("Codex round %d tokens: %s", round_number,
                    _usage_summary(state["usage"]))
        if event is not None:
            self.trace_store.finish(event, response=response, duration_s=time.monotonic() - started)
        return response
