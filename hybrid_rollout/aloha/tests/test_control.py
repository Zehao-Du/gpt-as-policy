"""Offline checks for the copied ROS and SDK control adapters."""

import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from builtin_interfaces.msg import Time

from ..tools.ros_arm import ROSRightArm
from ..tools.run_sdk import checked_sdk_command, wait_for_feedback, check_initial_pose
from ..tools.run_sdk import parse_args as parse_sdk_args
from ..tools.actions import interpolated_targets
from ..tools.sdk_robot import _firmware_version_from_frames, normalized_gripper_width
from .. import run


class FakePublisher:
    def __init__(self):
        self.messages = []
        self.subscribers = 1

    def get_subscription_count(self):
        return self.subscribers

    def publish(self, message):
        self.messages.append(message)


class FakeNode:
    def __init__(self):
        self.publisher = FakePublisher()

    def create_subscription(self, *_):
        return object()

    def create_publisher(self, *_):
        return self.publisher

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: Time()))

    def get_logger(self):
        return SimpleNamespace(warning=lambda *_: None)


class ControlTests(unittest.TestCase):
    def test_mirrored_piper_firmware_reply_is_deinterleaved(self):
        payload = bytearray(88)
        payload[:8] = b"H-V1.2-1"
        payload[32:42] = b"Piper_X_MC"
        payload[60:68] = b"S-V1.9-1"
        frames = [bytes(payload[index:index + 8]) for index in range(0, 88, 8)]
        mirrored = [frame for frame in frames for _ in range(2)]
        self.assertIsNone(_firmware_version_from_frames(mirrored[:11]))
        self.assertEqual(_firmware_version_from_frames(mirrored), "S-V1.9-1")
        self.assertEqual(_firmware_version_from_frames(frames), "S-V1.9-1")
        for missing in range(22):
            self.assertEqual(_firmware_version_from_frames(
                mirrored[:missing] + mirrored[missing + 1:]), "S-V1.9-1")
        alternate = frames.copy()
        alternate[9] = b"05\x00\x00\x00\x00\x00\x00"
        alternate[10] = b"\x0b\xc3\x00\x00\x00\x00\x00\x00"
        two_controllers = [part for pair in zip(frames, alternate) for part in pair]
        for missing in range(22):
            self.assertEqual(_firmware_version_from_frames(
                two_controllers[:missing] + two_controllers[missing + 1:]), "S-V1.9-1")
        self.assertEqual(_firmware_version_from_frames(two_controllers[:20]), "S-V1.9-1")
        self.assertEqual(_firmware_version_from_frames(mirrored[:20]), "S-V1.9-1")
        for first, second in ((0, 19), (7, 14), (16, 20), (20, 21)):
            self.assertEqual(_firmware_version_from_frames(
                [frame for index, frame in enumerate(mirrored)
                 if index not in (first, second)]), "S-V1.9-1")
        self.assertIsNone(_firmware_version_from_frames(mirrored[2:]))
        conflicting = bytearray(payload)
        conflicting[60:68] = b"S-V1.8-8"
        other = [bytes(conflicting[index:index + 8]) for index in range(0, 88, 8)]
        self.assertIsNone(_firmware_version_from_frames(
            [part for pair in zip(frames, other) for part in pair]))
        conflicting_mirrors = [part for pair in zip(frames, other) for part in pair]
        for count in (18, 19, 20, 21, 22):
            self.assertIsNone(_firmware_version_from_frames(conflicting_mirrors[:count]))
        # Captured from can1 after the SDK's firmware probe: three mirror
        # frames were absent, while the shared model and version survived.
        captured_19 = [bytes.fromhex(value) for value in (
            "482d56312e322d31", "482d56312e322d31",
            "0000000000000000", "0000000000000000",
            "3130000000000000", "3130000000000000",
            "0000000000000000",
            "50697065725f585f", "50697065725f585f",
            "4d43000000000000", "4d43000000000000",
            "3330414800000000",
            "00000000532d5631", "00000000532d5631",
            "2e392d3132363130",
            "3035000031350000", "3037000031350000",
            "6b20000000000000", "0bc3000000000000",
        )]
        self.assertEqual(_firmware_version_from_frames(captured_19), "S-V1.9-1")

    def test_sdk_gripper_feedback_zero_offset(self):
        self.assertEqual(normalized_gripper_width(-0.0012), 0.0)
        self.assertEqual(normalized_gripper_width(0.101), 0.1)
        with self.assertRaisesRegex(ValueError, "超出范围"):
            normalized_gripper_width(-0.01)

    def test_sdk_feedback_waits_for_complete_sample(self):
        sample = SimpleNamespace(joints=np.zeros(6), width=0.05)

        class DelayedRobot:
            calls = 0

            def read_state(self):
                self.calls += 1
                if self.calls < 3:
                    raise ValueError("missing CAN group")
                return {"right": sample}

        robot = DelayedRobot()
        self.assertIs(wait_for_feedback(robot, 0.5), sample)
        self.assertEqual(robot.calls, 3)

    def test_starting_pose_checks_all_connected_joints_and_reports_physical_numbers(self):
        from pyAgxArm.api.constants import ROBOT_JOINT_LIMIT_PRESET

        limits = ROBOT_JOINT_LIMIT_PRESET["piper_x"]
        bounds = np.array([limits[f"joint{i}"] for i in range(1,7)] + [[0,.1]])
        robot = Mock()
        robot.sdk_bounds.return_value = np.tile(bounds, (2,1)).T
        valid = np.array([0,1,-1,0,0,0.])
        states = {side: SimpleNamespace(joints=valid.copy()) for side in ("left","right")}
        states["left"].joints[3] = np.radians(89.442)
        states["right"].joints[3] = np.radians(89.748)
        with self.assertRaises(ValueError) as error:
            check_initial_pose(robot, states)
        for text in ("起始姿态超出 SDK", "left J4 (left_joint_3)", "right J4 (right_joint_3)",
                     "89.442000", "89.748000", "1.553344000", "允许", "超出"):
            self.assertIn(text, str(error.exception))
        for side in states:
            # Exact lower and upper boundaries are accepted; no angle clipping or tolerance.
            states[side].joints = bounds[:6,0].copy()
        check_initial_pose(robot, states)
        for side in states:
            states[side].joints = bounds[:6,1].copy()
        check_initial_pose(robot, states)
        states["right"].joints[2] = bounds[2,0] - .01
        with self.assertRaisesRegex(ValueError, "right J3"):
            check_initial_pose(robot, {"right":states["right"]})
        for joints in (np.zeros(5), [0,1,-1,float("nan"),0,0]):
            with self.assertRaisesRegex(ValueError, "反馈无效"):
                check_initial_pose(robot, {"right":SimpleNamespace(joints=joints)})
        robot.arm.assert_not_called()
        robot.send_joint_targets.assert_not_called()

    def test_main_entry_defaults_to_sdk_and_can_select_ros(self):
        with patch("hybrid_rollout.aloha.tools.run_sdk.main", return_value="sdk") as sdk:
            self.assertEqual(run.main(["--steps", "2"]), "sdk")
            args = parse_sdk_args(sdk.call_args.args[0])
            self.assertEqual(args.steps, 2)
            self.assertEqual(args.gpt_transport, "codex")
            self.assertEqual(args.codex_home, run.load_config(run.DEFAULT_CONFIG)["common"]["codex_home"])
            self.assertEqual(args.codex_http_proxy, "http://127.0.0.1:7890")
            self.assertEqual(args.codex_all_proxy, "socks5h://127.0.0.1:7890")
            self.assertEqual(args.clearance_source, "new")
            self.assertTrue(args.wrist_extrinsics_path.endswith("right_wrist_candidate.json"))
            self.assertIsNone(args.action_chunk_steps)
            self.assertEqual(args.execute, run.load_config(run.DEFAULT_CONFIG)["common"]["execute"])
            self.assertEqual(args.gpt_can_stop, run.load_config(run.DEFAULT_CONFIG)["common"]["gpt_can_stop"])
            self.assertAlmostEqual(args.max_joint_step,
                                   run.load_config(run.DEFAULT_CONFIG)["sdk"]["max_joint_step"])
            self.assertAlmostEqual(args.max_eef_translation_step, 0.05)
            self.assertAlmostEqual(args.max_eef_rotation_step, 0.5)
            self.assertAlmostEqual(args.waypoint_duration_s, 0.1)
            self.assertTrue(args.use_depth)
            self.assertEqual(args.left_camera_topic, "/camera_l/color/image_raw")
            self.assertEqual(args.front_depth_topic, "/camera_f/depth/image_rect_raw")
            self.assertEqual(args.left_depth_topic, "/camera_l/depth/image_rect_raw")
            self.assertEqual(args.right_depth_topic, "/camera_r/depth/image_rect_raw")
            self.assertEqual((args.right_depth_near_m, args.right_depth_far_m), (0.05, 0.45))
        with patch("hybrid_rollout.aloha.tools.run_ros.main", return_value="ros") as ros:
            self.assertEqual(run.main(["--arm-backend", "ros", "--steps", "3"]), "ros")
            self.assertIn("--mode", ros.call_args.args[0])

    def test_direct_sdk_preview_and_backend_limits(self):
        from ..direct.episode import build_policy, run_episode
        from ..tools.run_ros import parse_args as parse_ros_args

        sdk = parse_sdk_args(["--steps", "1", "--no-execute"])
        ros = parse_ros_args(["--no-execute"])
        for args, joint, grip in ((sdk, sdk.max_joint_step, sdk.max_gripper_step),
                                  (ros, ros.max_direct_joint_step, ros.max_direct_gripper_step)):
            with patch("hybrid_rollout.aloha.direct.episode.GPTDirectPolicy") as cls:
                cls.return_value.reference_demonstration = None
                build_policy(args, max_joint_step=joint, max_gripper_step=grip)
                self.assertEqual(cls.call_args.kwargs["max_joint_step"], joint)
                self.assertEqual(cls.call_args.kwargs["max_gripper_step"], grip)
        controller = Mock(args=sdk)
        controller.node.snapshot.return_value = (None,) * 6
        controller.robot.read_state.return_value = {"right": Mock(joints=np.zeros(6), width=.01)}
        policy = Mock()
        policy.infer.return_value = (np.zeros((1, 7)), False)
        run_episode(controller, None, policy)
        controller.apply.assert_called_once()
        policy.record_executed_chunk.assert_not_called()

    def test_split_config_loads_only_selected_file_relative_to_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "agentic").mkdir()
            (root / "agentic/default.json").write_text(json.dumps({"steps": 8, "max_joint_speed": .2}))
            (root / "default.json").write_text(json.dumps({
                "policy": "agentic", "motion": {"max_joint_speed": 2},
                "policies": {"direct": "direct/default.json", "agentic": "agentic/default.json"}}))
            config = run.load_config(root)
            self.assertEqual(config, run.load_config(root / "default.json"))
            self.assertEqual(config["common"]["steps"], 8)
            self.assertEqual(config["common"]["max_joint_speed"], .2)
            self.assertFalse(config["common"]["execute"])
            with self.assertRaisesRegex(ValueError, "direct/default.json"):
                run.load_config(root, policy="direct")

    def test_codex_model_and_effort_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for policy in ("direct", "agentic"):
                for model in ("local-test", None):
                    path.write_text(json.dumps({"model": {"codex_model": model,
                                                          "gpt_reasoning_effort": "low"}}))
                    cli = ["--config", str(path), "--policy", policy, "--no-execute"]
                    with patch("hybrid_rollout.aloha.tools.run_sdk.main", side_effect=parse_sdk_args):
                        args = run.main(cli)
                        self.assertEqual((args.codex_model, args.gpt_reasoning_effort), (model, "low"))
                        args = run.main(cli + ["--codex-model", "override", "--gpt-reasoning-effort=high"])
                        self.assertEqual((args.codex_model, args.gpt_reasoning_effort), ("override", "high"))

    def test_inline_policy_config_still_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"policies": {"direct": {"steps": 3, "execute": False}}}))
            self.assertEqual(run.load_config(path)["common"], {
                "steps": 3, "execute": False, "task_type": "red_cube_frame"})

    def test_config_override_and_boolean_command_line_override(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"arm_backend": "sdk", "common": {
                "gpt_model": "custom/model", "gpt_reasoning_effort": "low",
                "steps": 5, "execute": True, "action_chunk_steps": 4,
                "output_mode": "rel_eef", "gpt_can_stop": False},
                "sdk": {"can_interface": "can9"}}))
            with patch("hybrid_rollout.aloha.tools.run_sdk.main", return_value="sdk") as sdk:
                run.main(["--config", str(path), "--steps=2", "--no-execute", "--gpt-can-stop"])
            args = parse_sdk_args(sdk.call_args.args[0])
            self.assertEqual((args.steps, args.gpt_model, args.gpt_reasoning_effort,
                              args.action_chunk_steps, args.output_mode,
                              args.can_interface, args.execute, args.gpt_can_stop),
                             (2, "custom/model", "low", 4, "rel_eef", "can9", False, True))

    def test_ros_requires_feedback_and_subscriber(self):
        node = FakeNode()
        arm = ROSRightArm(node, "/puppet/joint_right", "/joint_right_states", 10, max_age=0.5)
        target = np.array([0.0] * 6 + [0.05])
        with self.assertRaisesRegex(RuntimeError, "feedback missing"):
            arm.publish(target)
        arm.receive(SimpleNamespace(position=target))
        node.publisher.subscribers = 0
        with self.assertRaisesRegex(RuntimeError, "No subscriber"):
            arm.publish(target)
        node.publisher.subscribers = 1
        arm.publish(target)
        self.assertEqual(list(node.publisher.messages[0].position), target.tolist())

    def test_sdk_command_right_only_and_bounds(self):
        class FakeRobot:
            def check_joint_targets(self, q):
                self.q = q.copy()
                if q[7] > 0.01:
                    raise ValueError("SDK limit")

        robot = FakeRobot()
        args = SimpleNamespace(max_joint_step=0.05, max_gripper_step=0.01,
                               hz=30, max_joint_speed=0.2, max_gripper_speed=0.02)
        measured = np.array([0.0] * 6 + [0.05])
        desired = measured + 0.01
        q = checked_sdk_command(robot, desired, measured, None, args)
        self.assertEqual(q.shape, (14,))
        self.assertTrue(np.array_equal(q[:7], np.zeros(7)))
        self.assertAlmostEqual(q[7], 0.2 / 30)
        self.assertAlmostEqual(q[13], 0.05 + 0.02 / 30)
        with self.assertRaisesRegex(ValueError, "too far"):
            checked_sdk_command(robot, measured + 0.06, measured, None, args)

    def test_sdk_interpolation_reaches_large_joint_waypoint_without_skipping(self):
        class FakeRobot:
            def check_joint_targets(self, q):
                self.last = q.copy()

        robot = FakeRobot()
        args = SimpleNamespace(max_joint_step=0.5, max_gripper_step=0.1,
                               hz=30, max_joint_speed=2, max_gripper_speed=3)
        measured = np.zeros(7)
        target = np.array([0.5] + [0] * 5 + [0.1])
        path = interpolated_targets(measured, target, duration_s=0.1, hz=args.hz,
                                    max_joint_speed=args.max_joint_speed,
                                    max_gripper_speed=args.max_gripper_speed)
        previous = None
        commands = []
        for waypoint in path:
            command = checked_sdk_command(robot, waypoint, measured, previous, args)
            previous = command[7:14].copy()
            commands.append(previous)
        self.assertEqual(len(commands), 8)
        np.testing.assert_allclose(commands[-1], target)


if __name__ == "__main__":
    unittest.main()
