"""Render Direct Policy Markdown sections for the current observation."""

from functools import lru_cache
from pathlib import Path

from ..tools.tasks import TASK_PROMPTS


@lru_cache(maxsize=None)
def read_prompt(name):
    return (Path(__file__).with_name("prompts") / (name + ".md")).read_text(encoding="utf-8").strip()


def condition(name, enabled):
    positive, negative = read_prompt("conditions/" + name).split("\n\n---\n\n")
    return positive if enabled else negative


def direct_instructions(*, output_mode, action_chunk_steps, control_hz,
                        max_joint_step, max_gripper_step,
                        max_eef_translation_step, max_eef_rotation_step,
                        observation_count, gpt_can_stop=True,
                        has_left_camera=False, has_depth=False,
                        waypoint_duration_s=0.1,
                        right_depth_near_m=0.05, right_depth_far_m=0.45,
                        dual=False, shared_frame=False, assess_grasp=False, has_candidate_clearance=False,
                        task_type="red_cube_frame"):
    """Compose embodiment, observation, action, timing, and horizon instructions."""
    if output_mode not in ("abs_joint", "abs_eef", "rel_eef"):
        raise ValueError("Invalid ALOHA output mode")
    if task_type not in TASK_PROMPTS:
        raise ValueError("Invalid ALOHA task type")
    auto = action_chunk_steps is None
    horizon = (read_prompt("actions/horizon") if auto else
               f"Return exactly {action_chunk_steps} consecutive targets for this request.")
    holds = {
        "abs_joint": "copy the measured joint angles and gripper opening into every target",
        "abs_eef": "copy right_eef_feedback into every target",
        "rel_eef": "use six zeros and the measured gripper opening in every target",
    }
    action = read_prompt("actions/" + output_mode)
    if output_mode != "abs_joint":
        action += " " + read_prompt("actions/eef_limits")
    action = action.format(max_joint_step=max_joint_step, max_gripper_step=max_gripper_step,
                           max_eef_translation_step=max_eef_translation_step,
                           max_eef_rotation_step=max_eef_rotation_step)
    stop = read_prompt("actions/stop" if gpt_can_stop else "actions/continue").format(hold=holds[output_mode])
    depth = ""
    if has_depth:
        depth = " " + read_prompt("actions/depth").format(
            right_depth_near_m=right_depth_near_m, right_depth_far_m=right_depth_far_m)
    rgb_order = ("fixed front RGB, left wrist RGB, right wrist RGB"
                 if has_left_camera else "fixed front RGB, right wrist RGB")
    comparison_views = ("the front and both wrist RGB views" if has_left_camera
                        else "the front and right wrist RGB views")
    if has_depth:
        comparison_views += " and their separate depth views"

    try:
        task_rules = read_prompt("tasks/" + task_type)
    except FileNotFoundError:
        task_rules = read_prompt("generic")
    approach, verify, assess = task_rules.split("\n\n---\n\n")
    blocks = [
        read_prompt("01_rules"),
        read_prompt("02_observation").format(observation_count=observation_count, rgb_order=rgb_order, depth=depth),
        read_prompt("03_frames").format(calibration=condition("calibration", has_candidate_clearance)),
        approach.format(approach_targets="using 3 to 5 successive targets" if auto else "across the configured targets",
                        final_targets="over 1 or 2 targets" if auto else "across the configured targets",
                        comparison_views=comparison_views),
        read_prompt("04_height").format(side_view=condition("side_view", has_left_camera) + " "),
        assess if assess_grasp else verify,
        read_prompt("05_clearance").format(estimate=condition("estimate", has_candidate_clearance) + " ")
        if has_depth else "",
        read_prompt("06_action").format(output_mode=output_mode, action=action),
        read_prompt("07_timing").format(control_hz=control_hz, waypoint_duration_s=waypoint_duration_s),
        read_prompt("08_output").format(heading="OUTPUT AND STOP" if gpt_can_stop else "OUTPUT AND CONTINUATION",
                                        horizon=horizon, stop=stop),
    ]
    if dual:
        frames = ("Both absolute flange poses use the right base. left_base_in_right transforms local "
                  "left-base points to the right base." if shared_frame else
                  "Each absolute flange pose uses that arm's local base_link. The transform between "
                  "bases is unknown. Do not compare their XYZ values or copy points between arms.")
        hold = holds[output_mode].replace("right_eef_feedback", "the corresponding side's eef_feedback")
        blocks[0] = read_prompt("dual").format(hold=hold, frames=frames)
        blocks[-1] = ("OUTPUT\n" + horizon + " Return action_reason explaining both arms' roles. "
                      + (read_prompt("actions/stop").format(hold=hold) if gpt_can_stop else
                         "There is no done or stop_reason field."))
    return "\n\n".join(block for block in blocks if block)
