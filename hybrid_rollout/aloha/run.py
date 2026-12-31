"""Run from any directory after loading ROS 2 and the aloha environment:

    python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/run.py
    python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/run.py --check-inputs

Defaults come from config/default.json and the selected policy file. CLI arguments override it.
"""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "hybrid_rollout.aloha"


from .tools.configuration import configured_arguments, load_config

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "default.json"


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--arm-backend", choices=("sdk", "ros"))
    parser.add_argument("--policy", choices=("direct", "agentic"))
    parser.add_argument("--task-type")
    selected, remaining = parser.parse_known_args(args)
    try:
        config = load_config(selected.config, policy=selected.policy, task_type=selected.task_type)
    except ValueError as exc:
        parser.error(str(exc))
    if selected.task_type is not None:
        remaining.extend(["--task-type", selected.task_type])
    cli_mode = any(arg == "--mode" or arg.startswith("--mode=") for arg in remaining)
    backend = selected.arm_backend or ("ros" if cli_mode else config.get("arm_backend", "sdk"))
    if config["policy"] == "agentic":
        if backend != "sdk" or cli_mode:
            parser.error("Agentic policy requires the SDK backend")
        remaining.append("--policy=agentic")
    if backend == "ros":
        from .tools.run_ros import main as run_arm
    else:
        from .tools.run_sdk import main as run_arm
    if backend == "sdk":
        arm_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        arm_parser.add_argument("--arms", default=config.get("sdk", {}).get("arms", "right"))
        mode, _ = arm_parser.parse_known_args(remaining)
        if mode.arms == "both":
            # Never inherit the right-only Direct profile's implicit authorization.
            config["common"]["execute"] = False
    return run_arm(configured_arguments(config, backend, remaining))


if __name__ == "__main__":
    main()
