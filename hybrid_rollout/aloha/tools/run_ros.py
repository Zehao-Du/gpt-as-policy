"""ROS 2 ALOHA GPT direct control; read-only unless --execute is set."""

import argparse
import itertools
import logging
import threading
import time

import numpy as np

from .configuration import (DEFAULT_CODEX_HOME, DEFAULT_GPT_BASE_URL, DEFAULT_GPT_MODEL,
                            DEFAULT_GPT_PROXY, default_trace_dir)
from .images import ros_depth_image, ros_rgb_image
from .actions import checked_target, interpolated_targets, limited_target
from ..direct.episode import build_policy, decide
from ..direct.policy import GPTReviewer, observation
from ..direct.ui import TraceStore
from .ros_arm import ROSRightArm
from .tasks import TASK_PROMPTS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("direct", "hybrid"), default="direct")
    parser.add_argument("--host", help="OpenPI WebSocket server host, required for hybrid mode")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--task-type", choices=tuple(TASK_PROMPTS), default="red_cube_frame")
    parser.add_argument("--prompt", help="Override the selected task's goal text")
    parser.add_argument("--key-file", default="/home/agilex/users/zehao/tools/api")
    parser.add_argument("--gpt-transport", choices=("codex", "api"), default="codex")
    parser.add_argument("--codex-model", help="Codex model ID, defaults to CODEX_HOME")
    parser.add_argument("--codex-home", default=DEFAULT_CODEX_HOME,
                        help="CODEX_HOME used for a fresh Codex conversation per decision")
    parser.add_argument("--codex-http-proxy", default=None)
    parser.add_argument("--codex-all-proxy", default=None)
    parser.add_argument("--gpt-base-url", default=DEFAULT_GPT_BASE_URL)
    parser.add_argument("--gpt-model", default=DEFAULT_GPT_MODEL)
    parser.add_argument("--gpt-reasoning-effort", default="xhigh")
    parser.add_argument("--gpt-can-stop", action=argparse.BooleanOptionalAction, default=True,
                        help="Allow GPT to end the task autonomously in direct mode")
    parser.add_argument("--action-chunk-steps", type=int,
                        help="Exact number of targets per GPT direct decision; omitted lets GPT choose 1-15")
    parser.add_argument("--output-mode", choices=("abs_joint", "abs_eef", "rel_eef"), default="abs_joint")
    parser.add_argument("--max-eef-translation-step", type=float, default=0.005)
    parser.add_argument("--max-eef-rotation-step", type=float, default=0.05)
    parser.add_argument("--observation-history", type=int, default=1)
    parser.add_argument("--demonstration-path", help="Annotated demonstration_selected.json for direct mode")
    parser.add_argument("--demonstration-depth", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use-depth", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wrist-extrinsics-path")
    parser.add_argument("--clearance-source", choices=("legacy", "new"), default="legacy")
    parser.add_argument("--front-depth-topic", default="/camera_f/depth/image_rect_raw")
    parser.add_argument("--left-depth-topic", default="/camera_l/depth/image_rect_raw")
    parser.add_argument("--right-depth-topic", default="/camera_r/depth/image_rect_raw")
    parser.add_argument("--depth-scale-m", type=float, default=0.001)
    parser.add_argument("--right-depth-near-m", type=float, default=0.05)
    parser.add_argument("--right-depth-far-m", type=float, default=0.45)
    parser.add_argument("--gpt-proxy", default=DEFAULT_GPT_PROXY,
                        help="HTTP proxy for GPT; empty string uses the environment or direct network")
    parser.add_argument("--gpt-timeout", type=float, default=60)
    parser.add_argument("--steps", type=int, help="Maximum GPT decisions; default: unlimited")
    parser.add_argument("--ui-trace-dir", default=default_trace_dir(),
                        help="Local directory for GPT input/output shown by the UI")
    parser.add_argument("--hz", type=float, default=30, help="Maximum publication frequency")
    parser.add_argument("--waypoint-duration-s", type=float, default=0.1,
                        help="Minimum command time per GPT direct waypoint")
    parser.add_argument("--max-state-age", type=float, default=0.5)
    parser.add_argument("--input-timeout", type=float, default=15)
    parser.add_argument("--max-joint-step", type=float, default=0.15)
    parser.add_argument("--max-gripper-step", type=float, default=0.11)
    parser.add_argument("--max-joint-speed", type=float, default=0.2)
    parser.add_argument("--max-gripper-speed", type=float, default=0.02)
    parser.add_argument("--max-gpt-correction", type=float, default=0.05)
    parser.add_argument("--max-direct-joint-step", type=float, default=0.05)
    parser.add_argument("--max-direct-gripper-step", type=float, default=0.01)
    parser.add_argument("--camera-topic", default="/camera_f/color/image_raw")
    parser.add_argument("--left-camera-topic", default="/camera_l/color/image_raw")
    parser.add_argument("--right-camera-topic", default="/camera_r/color/image_raw")
    parser.add_argument("--left-feedback-topic", default="/puppet/joint_left")
    parser.add_argument("--right-feedback-topic", default="/puppet/joint_right")
    parser.add_argument("--right-command-topic", default="/joint_right_states")
    parser.add_argument("--execute", action=argparse.BooleanOptionalAction,
                        help="Publish bounded right-arm commands")
    args = parser.parse_args(argv)
    if args.prompt is None:
        args.prompt = TASK_PROMPTS[args.task_type]
    if not args.prompt.strip():
        parser.error("--prompt must be nonempty")
    if args.mode != "direct" and args.demonstration_path:
        parser.error("--demonstration-path is supported only in direct mode")
    if args.demonstration_depth and (not args.demonstration_path or not args.use_depth):
        parser.error("--demonstration-depth requires --demonstration-path and --use-depth")
    if (args.steps is not None and args.steps < 1) or (args.action_chunk_steps is not None and args.action_chunk_steps < 1) or args.observation_history < 1 or args.port < 1 or min(args.hz, args.waypoint_duration_s, args.max_state_age, args.input_timeout,
        args.gpt_timeout, args.max_joint_step, args.max_gripper_step,
        args.max_joint_speed, args.max_gripper_speed, args.max_gpt_correction,
        args.max_direct_joint_step, args.max_direct_gripper_step,
        args.max_eef_translation_step, args.max_eef_rotation_step,
        args.depth_scale_m, args.right_depth_near_m) <= 0 or args.right_depth_far_m <= args.right_depth_near_m:
        parser.error("Steps, port, timeouts, rates, and limits must be positive")
    if args.mode == "hybrid" and not args.host:
        parser.error("--host is required for hybrid mode")
    if args.clearance_source == "new" and not args.wrist_extrinsics_path:
        parser.error("--clearance-source new requires --wrist-extrinsics-path")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import (qos_profile_sensor_data, QoSProfile,
                                DurabilityPolicy, ReliabilityPolicy)
        from sensor_msgs.msg import CameraInfo, Image, JointState
        from realsense2_camera_msgs.msg import Extrinsics
    except ImportError as exc:
        raise SystemExit("Requires ROS 2 in the active Python environment") from exc

    class AlohaNode(Node):
        def __init__(self):
            super().__init__("gpt_pi05_aloha")
            self.lock = threading.Lock()
            self.latest = {}
            self._input_subscriptions = [
                self.create_subscription(Image, args.camera_topic,
                    lambda msg: self.receive("front", msg), qos_profile_sensor_data),
                self.create_subscription(Image, args.left_camera_topic,
                    lambda msg: self.receive("left_rgb", msg), qos_profile_sensor_data),
                self.create_subscription(Image, args.right_camera_topic,
                    lambda msg: self.receive("wrist", msg), qos_profile_sensor_data),
            ]
            if args.use_depth:
                for key, topic in (("front_depth", args.front_depth_topic),
                                   ("left_depth", args.left_depth_topic),
                                   ("right_depth", args.right_depth_topic)):
                    self._input_subscriptions.append(self.create_subscription(
                        Image, topic, lambda msg, key=key: self.receive(key, msg),
                        qos_profile_sensor_data))
                latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                     reliability=ReliabilityPolicy.RELIABLE)
                for key, topic, kind, qos in (
                        ("front_info", "/camera_f/depth/camera_info", CameraInfo, qos_profile_sensor_data),
                        ("right_info", "/camera_r/depth/camera_info", CameraInfo, qos_profile_sensor_data),
                        ("front_depth_to_color", "/camera_f/extrinsics/depth_to_color", Extrinsics, latched),
                        ("right_depth_to_color", "/camera_r/extrinsics/depth_to_color", Extrinsics, latched)):
                    self._input_subscriptions.append(self.create_subscription(
                        kind, topic, lambda msg, key=key: self.receive(key, msg), qos))
            self.arm = ROSRightArm(self, args.right_feedback_topic, args.right_command_topic,
                                   qos_profile_sensor_data, max_age=args.max_state_age)
            if args.mode == "hybrid":
                self._input_subscriptions.append(self.create_subscription(JointState, args.left_feedback_topic,
                    lambda msg: self.receive("left", msg), qos_profile_sensor_data))

        def receive(self, key, msg):
            with self.lock:
                self.latest[key] = msg, time.monotonic()

        def snapshot(self, *, decode_images=True):
            with self.lock:
                data = self.latest.copy()
            required = ("front", "left_rgb", "wrist")
            if args.mode == "hybrid":
                required += ("left",)
            if args.use_depth:
                required += ("front_depth", "left_depth", "right_depth")
            if not set(required) <= data.keys():
                return None
            right = self.arm.read()
            if right is None:
                return None
            stale = [key for key in required
                     if time.monotonic() - data[key][1] > args.max_state_age]
            if stale:
                raise RuntimeError("Stale ROS inputs: " + ", ".join(stale))
            left = np.asarray(data["left"][0].position, dtype=np.float64) if args.mode == "hybrid" else None
            if (left is not None and (
                left.size < 7 or not np.isfinite(left[:7]).all())):
                raise ValueError("Invalid Piper joint feedback")
            if decode_images:
                front = ros_rgb_image(data["front"][0])
                wrist = ros_rgb_image(data["wrist"][0])
                left_rgb = ros_rgb_image(data["left_rgb"][0])
                depths = (ros_depth_image(data["front_depth"][0], scale_m=args.depth_scale_m),
                          ros_depth_image(data["left_depth"][0], scale_m=args.depth_scale_m),
                          ros_depth_image(data["right_depth"][0], scale_m=args.depth_scale_m,
                                          near_m=args.right_depth_near_m, far_m=args.right_depth_far_m)
                          if args.use_depth else (None, None, None))
            else:
                front = wrist = left_rgb = None
                depths = (None, None, None)
            return (front, wrist, left[:7] if left is not None else None, right,
                    depths[2], left_rgb, depths[0], depths[1])

        def missing_inputs(self):
            topics = {"front": args.camera_topic, "wrist": args.right_camera_topic,
                      "right": args.right_feedback_topic}
            if args.mode == "hybrid":
                topics["left"] = args.left_feedback_topic
            topics["left_rgb"] = args.left_camera_topic
            if args.use_depth:
                topics.update({"front_depth": args.front_depth_topic,
                               "left_depth": args.left_depth_topic,
                               "right_depth": args.right_depth_topic})
            with self.lock:
                received = set(self.latest)
            if self.arm.latest is not None:
                received.add("right")
            return [topic for key, topic in topics.items() if key not in received]

        def geometry_inputs(self):
            with self.lock:
                data = self.latest.copy()
            return {key: data[key][0] if key in data else None for key in (
                "front_depth", "front_info", "front_depth_to_color",
                "right_depth", "right_info", "right_depth_to_color")}

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from .depth_geometry import CandidateClearanceEstimator
    clearance_estimator = (CandidateClearanceEstimator(
                           wrist_path=args.wrist_extrinsics_path if args.clearance_source == "new" else None)
                           if args.use_depth and args.mode == "direct" else None)
    if args.mode == "hybrid":
        try:
            from openpi_client import action_chunk_broker, websocket_client_policy
        except ImportError as exc:
            raise SystemExit("Hybrid mode requires openpi-client") from exc
        client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
        policy = action_chunk_broker.ActionChunkBroker(client, action_horizon=1)
        reviewer = GPTReviewer(args.key_file, model=args.gpt_model,
                               base_url=args.gpt_base_url, proxy_url=args.gpt_proxy,
                               trace_store=TraceStore(args.ui_trace_dir), timeout=args.gpt_timeout,
                               max_correction=args.max_gpt_correction,
                               reasoning_effort=args.gpt_reasoning_effort,
                               right_depth_near_m=args.right_depth_near_m,
                               right_depth_far_m=args.right_depth_far_m,
                               transport_mode=args.gpt_transport, codex_home=args.codex_home, codex_model=args.codex_model,
                               codex_http_proxy=args.codex_http_proxy,
                               codex_all_proxy=args.codex_all_proxy)
        logging.info("Policy server metadata: %s", client.get_server_metadata())
    else:
        policy = build_policy(args, max_joint_step=args.max_direct_joint_step,
                              max_gripper_step=args.max_direct_gripper_step)
    rclpy.init()
    node = AlohaNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + args.input_timeout
        while node.snapshot() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("No messages received on required ROS topics: " +
                                   ", ".join(node.missing_inputs()))
            time.sleep(0.1)
        previous_command = None
        previous_publish = None
        for step in itertools.count():
            if args.steps is not None and step >= args.steps:
                break
            snapshot = node.snapshot()
            if snapshot is None:
                raise RuntimeError("ROS camera or arm inputs disappeared")
            front, wrist, left, right, wrist_depth, left_rgb, front_depth, left_depth = snapshot
            if args.mode == "direct":
                decision_feedback = right.copy()
                targets, done = decide(policy, args, node, clearance_estimator, right,
                                       front, left_rgb, wrist, front_depth, left_depth, wrist_depth)
                if done:
                    logging.info("GPT stopped at step %d: %s; no action chunk was published",
                                 step, policy.last_stop_reason)
                    break
                if not args.gpt_can_stop and np.allclose(targets, right, atol=1e-4, rtol=0):
                    logging.info("GPT proposed a hold chunk at step %d; no commands published, observing again", step)
                    continue
                decision = "direct"
            else:
                proposal = np.asarray(policy.infer(observation(front, wrist, left, right, args.prompt))["actions"])
                if proposal.shape != (14,) or not np.isfinite(proposal).all():
                    raise ValueError("pi05 returned an invalid 14-D action")
                proposed = proposal[7:14]
                reviewed, decision = reviewer.review(front, wrist, right, proposed, args.prompt,
                    left=left_rgb, front_depth=front_depth, left_depth=left_depth,
                    wrist_depth=wrist_depth)
                if np.max(np.abs(reviewed - proposed)) > args.max_gpt_correction:
                    raise ValueError("GPT correction exceeds configured limit")
                targets = np.asarray([reviewed])
            if not args.execute:
                latest = node.snapshot(decode_images=False)
                if latest is None:
                    raise RuntimeError("ROS inputs disappeared")
                joint_limit = (args.max_direct_joint_step if args.mode == "direct"
                               else args.max_joint_step)
                gripper_limit = (args.max_direct_gripper_step if args.mode == "direct"
                                 else args.max_gripper_step)
                checked_target(targets[0], latest[3], max_joint_step=joint_limit,
                               max_gripper_step=gripper_limit)
                for index, target in enumerate(targets):
                    logging.info("Chunk %d GPT %s preview target %d/%d: %s", step,
                                 decision, index + 1, len(targets), np.round(target, 4).tolist())
                continue
            for index, desired in enumerate(targets):
                latest = node.snapshot(decode_images=False)
                if latest is None:
                    raise RuntimeError("ROS inputs disappeared")
                measured = latest[3]
                joint_limit = (args.max_direct_joint_step if args.mode == "direct"
                               else args.max_joint_step)
                gripper_limit = (args.max_direct_gripper_step if args.mode == "direct"
                                 else args.max_gripper_step)
                target = checked_target(desired, measured, max_joint_step=joint_limit,
                                        max_gripper_step=gripper_limit)
                if args.mode == "direct":
                    start = measured if previous_command is None else previous_command
                    path = interpolated_targets(start, target,
                        duration_s=args.waypoint_duration_s, hz=args.hz,
                        max_joint_speed=args.max_joint_speed,
                        max_gripper_speed=args.max_gripper_speed)
                    if previous_publish is None:
                        previous_publish = time.monotonic()
                else:
                    path = [target]
                for sub_index, waypoint in enumerate(path):
                    if previous_publish is not None:
                        time.sleep(max(0, 1 / args.hz - (time.monotonic() - previous_publish)))
                    latest = node.snapshot(decode_images=False)
                    if latest is None:
                        raise RuntimeError("ROS inputs disappeared during interpolation")
                    measured = latest[3]
                    previous = measured if previous_command is None else previous_command
                    bounded = limited_target(previous, waypoint, hz=args.hz,
                        max_joint_speed=args.max_joint_speed, max_gripper_speed=args.max_gripper_speed)
                    checked_target(bounded, measured, max_joint_step=joint_limit,
                                   max_gripper_step=gripper_limit)
                    node.arm.publish(bounded)
                    previous_command = bounded
                    previous_publish = time.monotonic()
                    logging.info("Chunk %d GPT %s waypoint %d/%d interpolation %d/%d sent %s",
                        step, decision, index + 1, len(targets), sub_index + 1,
                        len(path), np.round(bounded, 4).tolist())
            if args.mode == "direct" and policy.record_executed_chunk(decision_feedback, targets):
                time.sleep(0.7)
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
