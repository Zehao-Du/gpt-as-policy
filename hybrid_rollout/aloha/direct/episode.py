"""Direct policy setup, shared decisions and SDK episode loop."""

import itertools
import logging
import time

import numpy as np

from .policy import GPTDirectPolicy
from .ui import TraceStore


def build_policy(args, *, max_joint_step, max_gripper_step):
    trace_store = TraceStore(args.ui_trace_dir)
    policy = GPTDirectPolicy(args.key_file, model=args.gpt_model,
        dual=getattr(args, "arms", "right") == "both", left_base_pose=getattr(args, "left_base_pose", None),
        base_url=args.gpt_base_url, proxy_url=args.gpt_proxy, trace_store=trace_store,
        timeout=args.gpt_timeout,
        max_joint_step=max_joint_step,
        max_gripper_step=max_gripper_step,
        reasoning_effort=args.gpt_reasoning_effort, action_chunk_steps=args.action_chunk_steps,
        output_mode=args.output_mode, max_eef_translation_step=args.max_eef_translation_step,
        max_eef_rotation_step=args.max_eef_rotation_step, control_hz=args.hz,
        waypoint_duration_s=args.waypoint_duration_s,
        observation_history=args.observation_history, gpt_can_stop=args.gpt_can_stop,
        use_depth=args.use_depth, task_type=args.task_type,
        transport_mode=args.gpt_transport, codex_home=args.codex_home, codex_model=args.codex_model,
        codex_http_proxy=args.codex_http_proxy, codex_all_proxy=args.codex_all_proxy,
        right_depth_near_m=args.right_depth_near_m,
        right_depth_far_m=args.right_depth_far_m,
        demonstration_path=args.demonstration_path,
        demonstration_depth=args.demonstration_depth)
    if policy.reference_demonstration is not None:
        reference, images, _ = policy.reference_demonstration
        logging.info("Reference demonstration loaded: %d keyframes, %d images, depth=%s",
                     len(reference["keyframes_oldest_to_newest"]), len(images), args.demonstration_depth)
    return policy


def decide(policy, args, node, clearance_estimator, measured,
           front, left, wrist, front_depth, left_depth, wrist_depth):
    left_feedback = None
    if getattr(args, "arms", "right") == "both":
        left_feedback, measured = measured[:7], measured[7:]
    depth_clearance = None
    if clearance_estimator is not None:
        try:
            depth_clearance = clearance_estimator.estimate(
                measured[:6], measured[6], depth_scale_m=args.depth_scale_m,
                **node.geometry_inputs())
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            logging.warning("Candidate depth clearance unavailable: %s", exc)
        if depth_clearance and depth_clearance["status"] == "candidate_only":
            logging.info("Candidate fingertip/table clearance %.1f ± %.1f cm",
                         depth_clearance["estimated_clearance_m"] * 100,
                         depth_clearance["uncertainty_m"] * 100)
    targets, done = policy.infer(front, wrist, measured, args.prompt,
                                 left=left, left_feedback=left_feedback, front_depth=front_depth,
                                 left_depth=left_depth, wrist_depth=wrist_depth,
                                 depth_clearance=depth_clearance)
    logging.info("GPT note: %s", policy.last_action_reason)
    if policy.last_table_relation is not None:
        logging.info("GPT fingertip/table visual relation: %s", policy.last_table_relation)
    if policy.last_grasp_status is not None:
        logging.info("GPT grasp assessment: %s", policy.last_grasp_status)
    return targets, done


def run_episode(controller, clearance_estimator, policy):
    robot, node, args = controller.robot, controller.node, controller.args
    for step in itertools.count():
        if args.steps is not None and step >= args.steps:
            break
        images = node.snapshot()
        if images is None:
            raise RuntimeError("Camera inputs disappeared")
        front, left, wrist, front_depth, left_depth, wrist_depth = images
        if args.arms == "both":
            from ..tools.dual import read_arms
            states = read_arms(robot)
            measured = np.r_[states["left"], states["right"]]
        else:
            state = robot.read_state()["right"]
            measured = np.r_[state.joints, state.width]
        decision_feedback = measured.copy()
        targets, done = decide(policy, args, node, clearance_estimator, measured,
                               front, left, wrist, front_depth, left_depth, wrist_depth)
        if done:
            logging.info("GPT stopped at step %d: %s; no action chunk was sent",
                         step, policy.last_stop_reason)
            break
        if not args.gpt_can_stop and np.allclose(targets, measured, atol=1e-4, rtol=0):
            logging.info("GPT proposed a hold chunk at step %d; no commands sent, observing again", step)
            continue
        if args.arms == "both":
            controller.dual.apply_chunk(targets, states)
        else:
            controller.apply(targets, step)
        if not args.execute:
            continue
        if policy.record_executed_chunk(decision_feedback, targets):
            time.sleep(0.7)  # Observe after the gripper has had time to respond.
