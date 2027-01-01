"""Shared CLI configuration for ALOHA policies."""

import json
import os
from pathlib import Path
import tempfile

from .tasks import TASK_PROMPTS

DEFAULT_GPT_BASE_URL = "https://zenmux.ai/api/v1"
DEFAULT_GPT_MODEL = "openai/gpt-6-astra"
DEFAULT_GPT_PROXY = "http://127.0.0.1:7890"
DEFAULT_CODEX_HOME = "/home/agilex/users/yixuan/zehao/.codex"

AGENT_KEYS = {"max_joint_acceleration", "max_joint_jerk", "tcp_offset_z_mm",
              "budget_s", "step_limit", "tcp_speed", "images_max", "images_low",
              "images_bytes_max", "context_window", "compact_limit"}
COMMON_KEYS = {
    "prompt", "task_type", "steps", "ui_trace_dir", "key_file", "gpt_base_url", "gpt_model",
    "gpt_transport", "codex_model", "codex_home", "codex_http_proxy", "codex_all_proxy",
    "gpt_reasoning_effort", "gpt_proxy", "gpt_timeout", "camera_topic",
    "left_camera_topic", "right_camera_topic", "input_timeout", "hz",
    "waypoint_duration_s", "max_joint_speed",
    "max_gripper_speed", "execute", "action_chunk_steps", "output_mode",
    "max_eef_translation_step", "max_eef_rotation_step", "observation_history",
    "gpt_can_stop", "use_depth", "wrist_extrinsics_path", "clearance_source",
    "front_depth_topic", "left_depth_topic",
    "right_depth_topic", "depth_scale_m", "right_depth_near_m", "right_depth_far_m",
    "demonstration_path", "demonstration_depth",
}
SDK_KEYS = {
    "arms", "left_can_interface", "left_base_pose",
    "left_front_extrinsics_path", "base_extrinsics_path",
    "can_interface", "max_camera_age", "feedback_timeout", "max_joint_step",
    "max_gripper_step", "speed_percent", "check_inputs",
}
ROS_KEYS = {
    "mode", "host", "port", "max_state_age", "max_joint_step",
    "max_gripper_step", "max_gpt_correction", "max_direct_joint_step",
    "max_direct_gripper_step", "left_feedback_topic", "right_feedback_topic",
    "right_command_topic",
}


def default_trace_dir():
    return Path(tempfile.gettempdir()) / f"aloha-gpt-ui-{os.getuid()}"


def _read_object(path):
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read ALOHA config {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected a configuration object in {path}")
    return config


def load_config(path, *, policy=None, task_type=None):
    """Read shared defaults and only the selected policy, relative to the root file."""
    if path.is_dir():
        path = path / "default.json"
    config = _read_object(path)
    selected = policy or config.get("policy", "direct")
    if selected not in ("agentic", "direct"):
        raise ValueError("Unknown policy")
    if "policies" in config or "model" in config:
        profiles = config.get("policies", {})
        if isinstance(profiles, dict) and any(isinstance(v, str) for v in profiles.values()):
            if set(profiles) - {"direct", "agentic"} or not all(
                    isinstance(v, str) and v.strip() for v in profiles.values()):
                raise ValueError("Expected policy file paths for direct and agentic")
            if selected not in profiles:
                raise ValueError(f"Missing policy file for {selected}")
            settings = _read_object(path.parent / profiles[selected])
            if "tasks" in settings:
                if "tasks" in config:
                    raise ValueError("Define tasks in only one configuration file")
                config["tasks"] = settings.pop("tasks")
            config["policies"] = {selected: settings}
        config = resolve(config, selected, task_type)
    if selected == "agentic":
        # Even a legacy direct config must never enable agent motion implicitly.
        common = config.setdefault("common", {})
        if not isinstance(common, dict):
            raise ValueError("Expected common settings")
        common["execute"] = False
        if common.get("steps") is None:
            common["steps"] = 100
    if set(config) - {"arm_backend", "common", "sdk", "ros"}:
        raise ValueError("ALOHA config must contain only arm_backend, common, sdk, and ros")
    if config.get("arm_backend", "sdk") not in ("sdk", "ros"):
        raise ValueError("arm_backend must be sdk or ros")
    for section, allowed in (("common", COMMON_KEYS | AGENT_KEYS if selected == "agentic" else COMMON_KEYS), ("sdk", SDK_KEYS), ("ros", ROS_KEYS)):
        values = config.get(section, {})
        if not isinstance(values, dict) or set(values) - allowed:
            raise ValueError(f"Invalid {section} section or unknown keys: {set(values) - allowed if isinstance(values, dict) else values}")
        for key, value in values.items():
            if key == "left_base_pose" and value is not None:
                if not isinstance(value, list) or len(value) != 6 or any(type(x) not in (int, float) for x in value):
                    raise ValueError("left_base_pose requires [x,y,z,roll,pitch,yaw]")
                continue
            if value is not None and not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"{section}.{key} must be a scalar or null")
            if isinstance(value, bool) and key not in ("execute", "check_inputs", "gpt_can_stop", "use_depth", "demonstration_depth"):
                raise ValueError(f"{section}.{key} cannot be a boolean")
            if key in ("execute", "check_inputs", "gpt_can_stop", "use_depth", "demonstration_depth") and not isinstance(value, bool):
                raise ValueError(f"{section}.{key} must be a boolean")
    if config.get("common", {}).get("task_type", "red_cube_frame") not in TASK_PROMPTS:
        raise ValueError(f"common.task_type must be one of {', '.join(TASK_PROMPTS)}")
    for key in ("left_front_extrinsics_path", "base_extrinsics_path"):
        value = config.get("sdk", {}).get(key)
        if value:
            config["sdk"][key] = str((path.parent / value).resolve())
    return dict(config, policy=selected)


def configured_arguments(config, backend, cli):
    supplied = {arg.split("=", 1)[0].removeprefix("--no-").removeprefix("--").replace("-", "_")
                for arg in cli if arg.startswith("--")}
    values = {**config.get("common", {}), **config.get(backend, {})}
    result = []
    for key, value in values.items():
        if value is None or key in supplied:
            continue
        flag = "--" + key.replace("_", "-")
        if key == "left_base_pose":
            result.extend([flag, *map(str, value)])
        elif isinstance(value, bool):
            result.append(flag if value else "--no-" + key.replace("_", "-"))
        else:
            result.extend((flag, str(value)))
    return result + cli


def resolve(data, policy, task_type):
    """Resolve layered settings into the legacy backend argument sections."""

    def section(parent, name, keys):
        values = parent.get(name, {})
        if not isinstance(values, dict) or set(values) - set(keys):
            raise ValueError(f"Invalid {name} settings or unknown keys")
        return values

    if set(data) - {"policy", "arm_backend", "model", "task", "cameras", "motion",
                    "policies", "backends", "tasks"}:
        raise ValueError("Unknown top-level settings")
    task = section(data, "task", ("task_type", "prompt"))
    name = task_type or task.get("task_type", "red_cube_frame")
    tasks = section(data, "tasks", TASK_PROMPTS)
    profiles = section(data, "policies", ("agentic", "direct"))
    backends = section(data, "backends", ("sdk", "ros"))
    motion = {"hz", "waypoint_duration_s", "max_joint_speed", "max_gripper_speed",
              "max_eef_translation_step", "max_eef_rotation_step"}
    model = {k for k in COMMON_KEYS if k.startswith(("gpt_", "codex_"))} - {"gpt_can_stop"}
    model.add("key_file")
    cameras = {k for k in COMMON_KEYS if "depth" in k or "camera" in k} - {"demonstration_depth"}
    cameras.update(("input_timeout", "wrist_extrinsics_path", "clearance_source"))
    direct = section(profiles, "direct", motion | {"steps", "execute", "gpt_can_stop",
                     "action_chunk_steps", "output_mode", "observation_history", "ui_trace_dir"})
    agentic = section(profiles, "agentic", motion | AGENT_KEYS | {"steps", "ui_trace_dir"})
    common = {**section(data, "model", model), **section(data, "cameras", cameras),
              **section(data, "motion", motion | {"tcp_offset_z_mm"}), **task, "task_type": name,
              **(direct if policy == "direct" else agentic)}
    if policy == "direct":
        common.pop("tcp_offset_z_mm", None)
    for key in tasks:
        values = section(tasks, key, ("prompt", "demonstration_path", "demonstration_depth"))
        if key == name:
            common.update(values if policy == "direct" else
                          {k: v for k, v in values.items() if k == "prompt"})
    return {"arm_backend": data.get("arm_backend", "sdk"), "common": common, **backends}
