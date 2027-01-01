"""Direct and agentic ALOHA control through a copied AgileX SDK adapter.

The default run reads the cameras and CAN feedback but does not enable or move
the arm. Physical commands require --execute.
"""

import argparse
import logging
import threading
import time

import numpy as np

from .configuration import (DEFAULT_CODEX_HOME, DEFAULT_GPT_BASE_URL, DEFAULT_GPT_MODEL,
                            DEFAULT_GPT_PROXY, default_trace_dir)
from .images import StaleCameraInputs, ros_depth_image, ros_rgb_image
from .depth_geometry import EXTRINSICS
from .frame_calibration import configure_frames
from .sdk_control import SDKController, checked_sdk_command  # re-export for existing callers
from .sdk_robot import PiperXRobot
from .tasks import TASK_PROMPTS


def wait_for_feedback(robot, timeout):
    """Wait for all three joint CAN groups and gripper feedback after connect."""
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            return robot.read_state()["right"]
        except ValueError as exc:
            last_error = exc
        time.sleep(0.05)
    raise TimeoutError(f"Right-arm CAN feedback incomplete after {timeout:g}s: {last_error}")


def check_initial_pose(robot, states):
    """Reject measured starting joints outside the connected SDK profiles, without motion."""
    from .sdk_robot import SIDES

    lower, upper = robot.sdk_bounds()
    errors = []
    for side, state in states.items():
        joints = np.asarray(state.joints, dtype=float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError(f"{side} 起始姿态反馈无效，须为六个有限关节角")
        offset = 7 * SIDES.index(side)
        for index, angle in enumerate(joints):
            lo, hi = lower[offset + index], upper[offset + index]
            if lo <= angle <= hi:
                continue
            excess = lo - angle if angle < lo else angle - hi
            errors.append(
                f"{side} J{index + 1} ({side}_joint_{index}): "
                f"实测 {np.degrees(angle):.6f}° ({angle:.9f} rad)，"
                f"允许 [{np.degrees(lo):.6f}°, {np.degrees(hi):.6f}°] "
                f"([{lo:.9f}, {hi:.9f}] rad)，超出 {np.degrees(excess):.6f}°")
    if errors:
        raise ValueError("起始姿态超出 SDK 关节限位，停止启动：\n" + "\n".join(errors))


def compare_extrinsics(node, robot, legacy, new, args):
    """Compare both wrist calibrations on the same live depth frames; no GPT or motion."""
    rows = []
    deadline = time.monotonic() + args.input_timeout
    while len(rows) < 10 and time.monotonic() < deadline:
        if node.snapshot(decode_images=False) is None:
            time.sleep(0.1)
            continue
        state = robot.read_state()["right"]
        inputs = node.geometry_inputs()
        values = (state.joints, state.width)
        old_result = legacy.estimate(*values, depth_scale_m=args.depth_scale_m,
                                     fixed_table_base_z_m=None, **inputs)
        new_result = new.estimate(*values, depth_scale_m=args.depth_scale_m,
                                  fixed_table_base_z_m=None, **inputs)
        old_front = old_result.get("front_plane")
        old_right = old_result.get("right_plane")
        new_right = new_result.get("right_plane")
        if old_front and old_right and new_right:
            front_z = old_front["table_base_z_m"]
            old_z = old_right["table_base_z_m"]
            new_z = new_right["table_base_z_m"]
            rows.append((front_z, old_z, new_z))
            logging.info("Extrinsics comparison %d/10: front %.3f m, right old %.3f m "
                         "(delta %+.1f cm), right new %.3f m (delta %+.1f cm)",
                         len(rows), front_z, old_z, (old_z - front_z) * 100,
                         new_z, (new_z - front_z) * 100)
        else:
            logging.info("Waiting for table planes: old=%s new=%s",
                         old_result["status"], new_result["status"])
        time.sleep(0.1)
    if not rows:
        raise RuntimeError("Could not compare extrinsics: both front and right table planes are required")
    samples = np.asarray(rows)
    old_error = np.abs(samples[:, 1] - samples[:, 0])
    new_error = np.abs(samples[:, 2] - samples[:, 0])
    logging.info("Extrinsics comparison summary (%d same-frame samples): "
                 "median |right-front| old %.1f cm, new %.1f cm; "
                 "median right-table shift %+.1f cm. No GPT call or arm commands.",
                 len(samples), np.median(old_error) * 100,
                 np.median(new_error) * 100,
                 np.median(samples[:, 2] - samples[:, 1]) * 100)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--policy", choices=("direct", "agentic"), default="direct")
    parser.add_argument("--task-type", choices=tuple(TASK_PROMPTS), default="red_cube_frame")
    parser.add_argument("--prompt", help="Override the selected task's goal text")
    parser.add_argument("--steps", type=int, help="Reply cap (Direct unlimited, Agentic 100)")
    parser.add_argument("--ui-trace-dir", default=default_trace_dir(),
                        help="Local directory for GPT input/output shown by the UI")
    parser.add_argument("--key-file", default="/home/agilex/users/zehao/tools/api")
    parser.add_argument("--gpt-transport", choices=("codex", "api"), default="codex")
    parser.add_argument("--codex-model", help="Codex model ID, defaults to CODEX_HOME")
    parser.add_argument("--codex-home", default=DEFAULT_CODEX_HOME,
                        help="CODEX_HOME used by Codex CLI")
    parser.add_argument("--codex-http-proxy", default=None)
    parser.add_argument("--codex-all-proxy", default=None)
    parser.add_argument("--gpt-base-url", default=DEFAULT_GPT_BASE_URL)
    parser.add_argument("--gpt-model", default=DEFAULT_GPT_MODEL)
    parser.add_argument("--gpt-reasoning-effort", default="xhigh")
    parser.add_argument("--gpt-can-stop", action=argparse.BooleanOptionalAction, default=True,
                        help="Allow GPT to end the task autonomously")
    parser.add_argument("--action-chunk-steps", type=int,
                        help="Exact number of targets per GPT decision; omitted lets GPT choose 1-15")
    parser.add_argument("--output-mode", choices=("abs_joint", "abs_eef", "rel_eef"), default="abs_joint")
    parser.add_argument("--max-eef-translation-step", type=float, default=0.005)
    parser.add_argument("--max-eef-rotation-step", type=float, default=0.05)
    parser.add_argument("--observation-history", type=int, default=1)
    parser.add_argument("--demonstration-path", help="Annotated demonstration_selected.json for reference")
    parser.add_argument("--demonstration-depth", action=argparse.BooleanOptionalAction, default=False,
                        help="Also attach reference depth images; default sends reference RGB only")
    parser.add_argument("--use-depth", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wrist-extrinsics-path")
    parser.add_argument("--clearance-source", choices=("legacy", "new"), default="legacy")
    parser.add_argument("--compare-extrinsics", action="store_true",
                        help="Read-only comparison of old/new wrist extrinsics; no GPT or motion")
    parser.add_argument("--front-depth-topic", default="/camera_f/depth/image_rect_raw")
    parser.add_argument("--left-depth-topic", default="/camera_l/depth/image_rect_raw")
    parser.add_argument("--right-depth-topic", default="/camera_r/depth/image_rect_raw")
    parser.add_argument("--depth-scale-m", type=float, default=0.001,
                        help="Metres per 16UC1 depth count")
    parser.add_argument("--right-depth-near-m", type=float, default=0.05)
    parser.add_argument("--right-depth-far-m", type=float, default=0.45)
    parser.add_argument("--gpt-proxy", default=DEFAULT_GPT_PROXY,
                        help="HTTP proxy for GPT; empty string uses the environment or direct network")
    parser.add_argument("--gpt-timeout", type=float, default=60)
    parser.add_argument("--arms", choices=("right", "both"), default="right")
    parser.add_argument("--left-can-interface", default="can2")
    parser.add_argument("--left-base-pose", type=float, nargs=6, metavar=("X","Y","Z","ROLL","PITCH","YAW"))
    parser.add_argument("--left-front-extrinsics-path",
                        help="Shared-board result; compose both bases and load its embedded left hand-eye")
    parser.add_argument("--base-extrinsics-path", default=str(EXTRINSICS),
                        help="Existing right-base/front-camera and legacy right-wrist calibration")
    parser.add_argument("--can-interface", default="can1", help="Right arm CAN interface")
    parser.add_argument("--camera-topic", default="/camera_f/color/image_raw")
    parser.add_argument("--left-camera-topic", default="/camera_l/color/image_raw")
    parser.add_argument("--right-camera-topic", default="/camera_r/color/image_raw")
    parser.add_argument("--input-timeout", type=float, default=15)
    parser.add_argument("--max-camera-age", type=float, default=0.55)
    parser.add_argument("--feedback-timeout", type=float, default=0.25)
    parser.add_argument("--hz", type=float, default=30)
    parser.add_argument("--waypoint-duration-s", type=float, default=0.1,
                        help="Minimum command time per GPT waypoint, with interpolation")
    parser.add_argument("--max-joint-step", type=float, default=0.05)
    parser.add_argument("--max-gripper-step", type=float, default=0.01)
    parser.add_argument("--max-joint-speed", type=float, default=0.2)
    parser.add_argument("--max-gripper-speed", type=float, default=0.02)
    parser.add_argument("--speed-percent", type=int, default=3)
    parser.add_argument("--execute", action=argparse.BooleanOptionalAction)
    parser.add_argument("--check-inputs", action=argparse.BooleanOptionalAction,
                        help="Check cameras and CAN feedback, then exit without calling GPT")
    agent = parser.add_argument_group("HexaShell")
    agent.add_argument("--script", default="", help="Run # %% cells in place of Codex")
    agent.add_argument("--step-limit", type=int, help="Motion budget in 40 ms steps")
    agent.add_argument("--budget-s", type=float, default=5400)
    agent.add_argument("--max-joint-acceleration", type=float, default=.5)
    agent.add_argument("--max-joint-jerk", type=float, default=2.)
    agent.add_argument("--tcp-speed", type=float, default=.12)
    agent.add_argument("--tcp-offset-z-mm", type=lambda v: None if v == "auto" else float(v),
                       help="Agentic link6 +Z offset in mm, or auto for the fingertip midpoint")
    agent.add_argument("--images-max", type=int, default=90)
    agent.add_argument("--images-low", type=int, default=60)
    agent.add_argument("--images-bytes-max", type=int, default=10_000_000)
    agent.add_argument("--context-window", type=int, default=262144)
    agent.add_argument("--compact-limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.arms == "both" and args.can_interface == args.left_can_interface:
        parser.error("Dual mode needs distinct CAN interfaces")
    if args.left_base_pose is not None and not np.isfinite(args.left_base_pose).all():
        parser.error("Expected finite left-base pose")
    if args.script and args.policy != "agentic":
        parser.error("--script requires --policy agentic")
    if args.policy == "agentic":
        if args.gpt_transport != "codex":
            parser.error("Agentic policy requires Codex")
        if args.steps is None:
            args.steps = 100
        if (min(args.budget_s, args.tcp_speed, args.max_joint_acceleration,
                args.max_joint_jerk, args.images_max, args.images_bytes_max) <= 0
                or not 0 <= args.images_low <= args.images_max
                or min(args.context_window, args.compact_limit) < 0
                or (args.step_limit is not None and args.step_limit < 1)):
            parser.error("Invalid HexaShell limits")
        if any(isinstance(v, float) and not np.isfinite(v) for v in vars(args).values()):
            parser.error("Expected finite parameters")
    if (args.steps is not None and args.steps < 1) or (args.action_chunk_steps is not None and args.action_chunk_steps < 1) or args.observation_history < 1 or not 1 <= args.speed_percent <= 100 or min(args.gpt_timeout,
        args.input_timeout, args.max_camera_age, args.feedback_timeout, args.hz,
        args.waypoint_duration_s,
        args.max_joint_step, args.max_gripper_step, args.max_joint_speed,
        args.max_gripper_speed, args.max_eef_translation_step,
        args.max_eef_rotation_step, args.depth_scale_m, args.right_depth_near_m) <= 0 or args.right_depth_far_m <= args.right_depth_near_m:
        parser.error("Invalid step count, timeouts, speed, or limits")
    if args.prompt is None:
        args.prompt = TASK_PROMPTS[args.task_type]
    if not args.prompt.strip():
        parser.error("--prompt must be nonempty")
    if args.clearance_source == "new" and not args.wrist_extrinsics_path:
        parser.error("--clearance-source new requires --wrist-extrinsics-path")
    if args.demonstration_depth and (not args.demonstration_path or not args.use_depth):
        parser.error("--demonstration-depth requires --demonstration-path and --use-depth")
    if args.compare_extrinsics and (not args.use_depth or not args.wrist_extrinsics_path or args.check_inputs):
        parser.error("--compare-extrinsics requires depth and a wrist calibration path, without --check-inputs")
    try:
        configure_frames(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot load arm coordinate calibration: {exc}")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import (qos_profile_sensor_data, QoSProfile,
                                DurabilityPolicy, ReliabilityPolicy)
        from sensor_msgs.msg import CameraInfo, Image
        from realsense2_camera_msgs.msg import Extrinsics
    except ImportError as exc:
        raise SystemExit("ROS 2 Python packages are required for the cameras") from exc

    class CameraNode(Node):
        def __init__(self):
            super().__init__("gpt_aloha_sdk_cameras")
            self.lock = threading.Lock()
            self.latest = {}
            self._input_subscriptions = [
                self.create_subscription(Image, args.camera_topic,
                    lambda msg: self.receive("front", msg), qos_profile_sensor_data),
                self.create_subscription(Image, args.left_camera_topic,
                    lambda msg: self.receive("left", msg), qos_profile_sensor_data),
                self.create_subscription(Image, args.right_camera_topic,
                    lambda msg: self.receive("right", msg), qos_profile_sensor_data),
            ]
            if args.use_depth:
                for key, topic in (("front_depth", args.front_depth_topic),
                                   ("left_depth", args.left_depth_topic),
                                   ("right_depth", args.right_depth_topic)):
                    self._input_subscriptions.append(self.create_subscription(
                        Image, topic, lambda msg, key=key: self.receive(key, msg),
                        qos_profile_sensor_data))
                if args.policy == "agentic":
                    for key, topic in (("front_rgb_info", args.camera_topic),
                                       ("left_rgb_info", args.left_camera_topic),
                                       ("right_rgb_info", args.right_camera_topic)):
                        self._input_subscriptions.append(self.create_subscription(
                            CameraInfo, topic.rsplit("/", 1)[0] + "/camera_info",
                            lambda msg, key=key: self.receive(key, msg), qos_profile_sensor_data))
                latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                     reliability=ReliabilityPolicy.RELIABLE)
                for key, topic, kind, qos in (
                        ("front_info", "/camera_f/depth/camera_info", CameraInfo, qos_profile_sensor_data),
                        ("left_info", "/camera_l/depth/camera_info", CameraInfo, qos_profile_sensor_data),
                        ("right_info", "/camera_r/depth/camera_info", CameraInfo, qos_profile_sensor_data),
                        ("front_depth_to_color", "/camera_f/extrinsics/depth_to_color", Extrinsics, latched),
                        ("left_depth_to_color", "/camera_l/extrinsics/depth_to_color", Extrinsics, latched),
                        ("right_depth_to_color", "/camera_r/extrinsics/depth_to_color", Extrinsics, latched)):
                    self._input_subscriptions.append(self.create_subscription(
                        kind, topic, lambda msg, key=key: self.receive(key, msg), qos))

        def receive(self, key, msg):
            with self.lock:
                self.latest[key] = (msg, time.monotonic())

        def snapshot(self, *, decode_images=True, geometry=None):
            with self.lock:
                data = self.latest.copy()
            now = time.monotonic()
            depth_keys = ("front_depth", "left_depth", "right_depth")
            depth_status = {}
            for key in depth_keys:
                if not args.use_depth:
                    depth_status[key] = "Depth input is disabled"
                elif key not in data:
                    depth_status[key] = f"No depth received on {getattr(args, key + '_topic')}"
                elif now - data[key][1] > args.max_camera_age:
                    depth_status[key] = (f"Stale depth on {getattr(args, key + '_topic')}: "
                        f"last received {now - data[key][1]:.2f}s ago "
                        f"(limit {args.max_camera_age:g}s)")
            required = ("front", "left", "right")
            # Agentic can inspect RGB, use another camera or an explicit plane without depth.
            # Direct consumes six images; explicit input/calibration checks stay strict too.
            if args.use_depth and (args.policy != "agentic" or args.check_inputs or args.compare_extrinsics):
                required += depth_keys
            if not set(required) <= data.keys():
                return None
            stale = [key for key in required
                     if now - data[key][1] > args.max_camera_age]
            if stale:
                raise StaleCameraInputs("Stale camera inputs: " + ", ".join(
                    f"{key} (age {now - data[key][1]:.2f}s > {args.max_camera_age:g}s)" for key in stale))
            # Never project or display a depth frame that has already failed freshness checks.
            for key in depth_status:
                data.pop(key, None)
            if not decode_images:
                return True
            rgb = tuple(ros_rgb_image(data[key][0]) for key in ("front", "left", "right"))
            depths = (tuple(ros_depth_image(data[key][0], scale_m=args.depth_scale_m,
                            **(dict(near_m=args.right_depth_near_m, far_m=args.right_depth_far_m)
                               if key == "right_depth" else {})) if key in data else None
                            for key in depth_keys)
                      if args.use_depth else (None, None, None))
            if geometry is not None:
                geometry.update(self.geometry_inputs(data))
                geometry["depth_status"] = depth_status
                for key in ("front_rgb_info", "left_rgb_info", "right_rgb_info",
                            "left_depth", "left_info", "left_depth_to_color"):
                    if key in data:
                        geometry[key] = data[key][0]
            return rgb + depths

        def geometry_inputs(self, data=None):
            if data is None:
                with self.lock:
                    data = self.latest.copy()
            return {key: data[key][0] if key in data else None for key in (
                "front_depth", "front_info", "front_depth_to_color",
                "right_depth", "right_info", "right_depth_to_color")}

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.frame_calibration:
        logging.info("Shared right-base world: left_base_pose=%s calibration=%s",
                     args.left_base_pose, args.frame_calibration)
    from .depth_geometry import CandidateClearanceEstimator
    legacy_estimator = CandidateClearanceEstimator(args.base_extrinsics_path) if args.use_depth else None
    new_estimator = (CandidateClearanceEstimator(args.base_extrinsics_path, wrist_path=args.wrist_extrinsics_path)
                     if args.use_depth and args.wrist_extrinsics_path and
                     (args.compare_extrinsics or args.clearance_source == "new") else None)
    clearance_estimator = new_estimator if args.clearance_source == "new" else legacy_estimator
    interfaces = {"right": args.can_interface}
    if args.arms == "both":
        interfaces["left"] = args.left_can_interface
        if args.left_base_pose is None:
            logging.warning("Independent base frames. No left camera projection or inter-arm collision planner.")
    robot = PiperXRobot(interfaces, feedback_timeout_s=args.feedback_timeout, execute_side=args.arms)
    rclpy.init()
    node = CameraNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + args.input_timeout
        camera_topics = [args.camera_topic, args.left_camera_topic, args.right_camera_topic]
        if args.use_depth:
            camera_topics.extend((args.front_depth_topic, args.left_depth_topic,
                                  args.right_depth_topic))
        while node.snapshot() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("No camera messages on required topics: " +
                                   ", ".join(camera_topics))
            time.sleep(0.1)
        for side in interfaces:
            if (f"piper_{side}_ctrl_node" in node.get_node_names() or
                    node.get_publishers_info_by_topic(f"/puppet/joint_{side}")):
                raise RuntimeError(f"ROS {side}-arm controller is active; SDK and ROS must not share CAN")
        robot.start()
        wait_for_feedback(robot, args.input_timeout)
        initial_states = robot.read_state()
        check_initial_pose(robot, initial_states)
        for side, initial in initial_states.items():
            if args.policy == "agentic" or args.output_mode != "abs_joint" or args.arms == "both":
                from .kinematics import check_sdk_model
                check_sdk_model(initial.joints, robot.flange_pose(side, initial.joints))
            logging.info("%s CAN feedback ready: joints=%s gripper=%.4f m",
                         side, np.round(initial.joints, 4).tolist(), initial.width)
        if args.check_inputs:
            logging.info("Input check complete; no GPT call or arm enable")
            return
        if args.compare_extrinsics:
            compare_extrinsics(node, robot, legacy_estimator, new_estimator, args)
            return
        controller = SDKController(robot, node, args)
        if args.policy == "agentic":
            from ..agentic.episode import run_episode
            run_episode(controller, clearance_estimator)
            return
        from ..direct.episode import run_episode
        from ..direct.episode import build_policy
        policy = build_policy(args, max_joint_step=args.max_joint_step,
                              max_gripper_step=args.max_gripper_step)
        run_episode(controller, clearance_estimator, policy)
    finally:
        robot.stop()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
