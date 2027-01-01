"""Offline paired CAN, frame and policy checks."""

import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from .. import run
from ..agentic.episode import AlohaSession
from ..agentic.tools import SDKClient, SDKHost
from ..tools.run_sdk import SDKController, main as run_sdk, parse_args
from ..tools.dual import base_transform
from ..tools.frame_calibration import FRONT_FRAME, LEFT_FRAME
from ..tools.images import StaleCameraInputs
from ..agentic.vision import capture, capsules, align_depth, robot_pixels
from hexashell.kernel.host import CallFailed
from hexashell.runtime.card import system_prompt
from hexashell.errors import Refused


def arguments(policy="agentic", *options):
    with patch("hybrid_rollout.aloha.tools.run_sdk.main", side_effect=parse_args):
        return run.main(["--policy", policy, "--arms", "both", *options])


class DualTests(unittest.TestCase):
    def setUp(self):
        self.args = arguments("agentic", "--left-front-extrinsics-path", "")
        self.robot = Mock()
        from pyAgxArm.api.constants import ROBOT_JOINT_LIMIT_PRESET
        limits = ROBOT_JOINT_LIMIT_PRESET["piper_x"]
        bounds = [limits[f"joint{i}"] for i in range(1,7)] + [[0,.1]]
        self.robot.sdk_bounds.return_value = np.array(bounds * 2).T
        self.states = {s: SimpleNamespace(joints=np.array([x, 1., -1., 0., .4, 0.]), width=w)
                       for s, x, w in (("left", .1, .05), ("right", 0., .04))}
        self.robot.read_state.return_value = self.states
        self.node = Mock()
        self.node.snapshot.return_value = (np.zeros((8, 8, 3), dtype=np.uint8),) * 6
        self.control = SDKController(self.robot, self.node, self.args)
        self.client = SDKClient(self.control, None)
        self.host = SDKHost(self.client, "test", log=Mock(), attach=Mock(), record_state=Mock())

    def test_dual_config(self):
        for policy in ("agentic", "direct"):
            self.assertFalse(arguments(policy).execute)
            self.assertTrue(arguments(policy, "--execute").execute)
            calibrated = arguments(policy)
            self.assertIsNotNone(calibrated.left_base_pose)
            self.assertIsNotNone(calibrated.left_wrist_transform)
            self.assertFalse(calibrated.frame_calibration["independent_validation"])
        with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            arguments("agentic", "--left-can-interface", "can1")

    def test_paper_guide_only_on_dual_agentic_fold_card(self):
        for task, arms, expected in (("paper_fold_half", "both", True),
                                     ("paper_fold_half", "right", False),
                                     ("red_cube_bowl", "both", False)):
            with self.subTest(task=task, arms=arms):
                args = arguments("agentic", "--task-type", task, "--arms", arms)
                session = AlohaSession(SDKController(self.robot, self.node, args), None)
                session.open(None, Mock(), Mock())
                self.addCleanup(session.close)
                system = system_prompt(session.prompt_folder())
                self.assertIn("verify the new support before releasing", system)
                self.assertNotIn("Bimanual paper fold", system)
                card, metadata = session.card(None)
                self.assertEqual(metadata["task"], task)
                self.assertIn(args.prompt, card)
                self.assertEqual("Bimanual paper fold" in card, expected)
                if expected:
                    self.assertIn("Before opening the left gripper", card)
                    self.assertIn("Release the right hand last", card)

    def test_local_and_shared_frames(self):
        self.assertIsNone(self.client.model()["arms"]["left"]["base"])
        local = self.client.state()["arms"]
        self.args.left_base_pose = [.1,.6,0,0,0,90]
        client = SDKClient(self.control, None)
        shared = client.state()["arms"]
        self.assertEqual(local["right"], shared["right"])
        x,y,z = local["left"]["xyz"]
        np.testing.assert_allclose(shared["left"]["xyz"], [.1-y,.6+x,z])
        goal = np.array(shared["left"]["xyz"]) + [0,0,.005]
        plan = client.plan(None, {"left": dict(primitive="goto", motion="line",
                           xyz=goal, rpy_deg=shared["left"]["rpy_deg"])}, planning_only=True)
        np.testing.assert_allclose(plan["arms"]["left"]["xyz"][-1],goal,atol=.001)
        with self.assertRaises(CallFailed):
            client.execute(plan)
        self.robot.arm.assert_not_called()

    @patch("time.sleep")
    def test_single_side_and_paired_grippers(self, sleep):
        self.args.execute = True
        self.host.dispatch("gripper", ("left", .3), {})
        cmd = self.robot.send_joint_targets.call_args
        self.assertEqual(cmd.kwargs["only_side"], "left")
        self.assertAlmostEqual(cmd.args[0][6], .03)
        self.assertAlmostEqual(cmd.args[0][13], .04)
        self.host.dispatch("both", (), dict(left=dict(grip=.2), right=dict(grip=.6)))
        cmd = self.robot.send_joint_targets.call_args
        self.assertIsNone(cmd.kwargs["only_side"])
        np.testing.assert_allclose(cmd.args[0][[6,13]], [.02,.06])
        self.robot.arm.assert_called_once()

    @patch("time.sleep")
    def test_together_goto(self, sleep):
        self.args.execute = True
        self.host.dispatch("both", (), dict(left=dict(by=(0,0,.004)), right=dict(by=(0,0,.012)), together=True))
        samples = np.array([c.args[0] for c in self.robot.send_joint_targets.call_args_list])
        self.assertEqual(samples.shape[1], 14)
        for side in (samples[:,:6], samples[:,7:13]):
            self.assertGreater(np.max(abs(side[-1]-side[-2])), 0.)
            self.assertLessEqual(np.max(abs(np.diff(side,axis=0)))*self.args.hz, self.args.max_joint_speed)

    def test_refusal_and_feedback_change_send_nothing(self):
        self.args.execute = True
        with self.assertRaises(CallFailed):
            self.host.dispatch("both", (), dict(left=dict(grip=.3),right=dict(by=(.5,0,0))))
        plan = self.client.plan(None, {"right": dict(primitive="gripper",opening_mm=35)})
        self.states["left"].joints[0] += .1
        with self.assertRaises(CallFailed):
            self.client.execute(plan)
        self.robot.arm.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()

    def direct_policy(self, mode="abs_joint", *, pose=None):
        from ..direct.policy import GPTDirectPolicy
        return GPTDirectPolicy("unused", dual=True, left_base_pose=pose, output_mode=mode,
                               action_chunk_steps=None, max_gripper_step=.1,
                               observation_history=2, gpt_can_stop=False)

    def direct_reply(self, policy, **fields):
        import json
        def request(body):
            data = json.loads(body["input"][0]["content"][0]["text"])
            self.assertNotIn("Do not command the left", body["instructions"])
            self.assertIn("left_targets", body["instructions"])
            schema = body["text"]["format"]["schema"]
            self.assertIn("left_targets", schema["required"])
            self.assertEqual(data["observations_oldest_to_newest"][-1]["left_feedback"],
                             data["left_feedback"])
            values = {"action_reason": "Hold."}
            for side in ("left", "right"):
                row = data[side+"_feedback"]
                if policy.output_mode == "abs_eef":
                    row = data[side+"_eef_feedback"]
                if policy.output_mode == "rel_eef":
                    row = [0]*6 + [row[6]]
                values[side+"_targets"] = [row]
            values.update(fields)
            return {"status":"completed","output":[{"type":"message","content":[
                {"type":"output_text","text":json.dumps(values)}]}]}
        policy.transport.request = request
        img = self.node.snapshot.return_value[0]
        q = self.client.snapshot()
        return policy.infer(img, img, q["right"], "test", left=img, left_feedback=q["left"])

    def test_direct_modes_round_trip(self):
        for mode in ("abs_joint", "abs_eef", "rel_eef"):
            for pose in (None, [.2,.5,0,0,0,90]):
                with self.subTest(mode=mode, pose=pose):
                    policy = self.direct_policy(mode, pose=pose)
                    targets, done = self.direct_reply(policy)
                    self.assertFalse(done)
                    self.assertEqual(targets.shape, (1,14))
                    states = self.client.snapshot()
                    np.testing.assert_allclose(targets[0], np.r_[states["left"],states["right"]], atol=1e-6)

    def test_direct_shape_joint_bounds_and_grasp(self):
        policy = self.direct_policy()
        left = self.client.snapshot()["left"].tolist()
        with self.assertRaisesRegex(ValueError,"equal length"):
            self.direct_reply(policy,left_targets=[left,left])
        with self.assertRaises(ValueError):
            self.direct_reply(policy,left_targets=[[10]+left[1:]])
        start, _ = self.direct_reply(policy)
        left[6]=.01
        targets,_ = self.direct_reply(policy,left_targets=[left])
        self.assertTrue(policy.record_executed_chunk(start[0], targets))
        self.assertEqual(policy.left_hold,.01)
        self.assertIsNone(policy.gripper_hold_target_m)
        self.direct_reply(policy,left_grasp_status="held")
        self.assertIsNone(policy.left_attempt)

    @patch("time.sleep")
    def test_direct_sync_preview_and_idle_arm(self, sleep):
        args = arguments("direct")
        controller = SDKController(self.robot, self.node, args)
        args.max_joint_speed = .2
        states = self.client.snapshot()
        row = np.r_[states["left"],states["right"]]
        row[0] += .025
        row[7] += .005
        controller.dual.apply_chunk(row[None], states)
        self.robot.arm.assert_not_called()
        args.execute = True
        controller.dual.apply_chunk(row[None], states)
        samples = np.array([c.args[0] for c in self.robot.send_joint_targets.call_args_list])
        np.testing.assert_allclose(samples[-1],row)
        np.testing.assert_allclose((samples[:,0]-.1)/.025, samples[:,7]/.005)
        row[7] = 0
        controller.dual.apply_chunk(row[None], states)
        self.assertEqual(self.robot.send_joint_targets.call_args.kwargs["only_side"], "left")

    @patch("time.sleep")
    def test_dual_abort_latches_and_pauses(self, sleep):
        self.args.execute = True
        self.robot.send_joint_targets.side_effect = RuntimeError("CAN failure")
        plan = self.client.plan(None, {"left":dict(primitive="gripper",opening_mm=35)})
        with self.assertRaisesRegex(RuntimeError,"CAN failure"):
            self.client.execute(plan)
        self.robot.pause.assert_called_once()
        with self.assertRaises(CallFailed):
            self.client.execute(plan)
        self.robot.send_joint_targets.assert_called_once()

    @patch("time.sleep")
    def test_dual_camera_interruption_reads_both_arms_and_discards_old_path(self, sleep):
        self.args.execute = True
        states = self.client.snapshot()
        samples = np.tile(np.r_[states["left"], states["right"]], (3, 1))
        samples[:,0] += [.001, .002, .003]
        plan = dict(start=states, preview=False, targets=samples, active=("left",))
        self.node.snapshot.side_effect = [True, StaleCameraInputs("Stale camera inputs: right"), True]

        def send(command, **kwargs):
            self.states["left"].joints = np.asarray(command[:6]).copy()

        self.robot.send_joint_targets.side_effect = send
        with self.assertRaisesRegex(CallFailed, "replan from measured state"):
            self.host._execute(plan)
        self.robot.pause.assert_called_once()
        self.robot.send_joint_targets.assert_called_once()
        self.assertEqual(set(self.host.arms), {"left", "right"})
        np.testing.assert_allclose(self.host.arms["left"]["joints_deg"], np.degrees(samples[0,:6]))
        self.assertEqual(self.client.dual.previous, {})
        self.assertIsNone(self.client.dual.previous_send)
        self.assertIsNone(self.client.failure)
        self.assertFalse(self.host.over)
        for side in self.host.arms:
            self.assertEqual(self.host.aim[side], self.host.arms[side]["rpy_deg"])


class CalibratedDualTests(unittest.TestCase):
    """Synthetic noncommuting frames exercise pixels -> world -> left IK -> paired CAN."""

    def setUp(self):
        DualTests.setUp(self)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = base_transform([.1, .6, .02, 0, 0, 90])
        local = self.client.state()["arms"]["left"]
        self.goal = self.base[:3, :3] @ local["xyz"] + self.base[:3, 3] + [0, 0, .005]
        self.front = np.diag([1., -1., -1., 1.])
        self.front[:3, 3] = self.goal + [0, 0, .5]
        self.mount = base_transform([.01, -.07, .04, 15, -5, 2])
        self.left_path, self.right_path = self.root / "left.json", self.root / "right.json"
        self.left_data = dict(kind="aloha_left_front_shared_board_result_v1", arm="left",
            status="candidate_fit_only", independent_validation=False, validation_passed=None,
            frame_convention="p_left_base = T_left_base_camera @ p_camera; coordinates in meters",
            camera_frame_id=FRONT_FRAME, T_left_base_camera=(np.linalg.inv(self.base) @ self.front).tolist(),
            hand_eye=dict(arm="left", camera_frame_id=LEFT_FRAME, status="candidate",
                transform_convention="p_link6 = T_flange_wrist @ p_color_optical; coordinates in meters",
                T_flange_wrist=self.mount.tolist()))
        self.left_path.write_text(json.dumps(self.left_data))
        self.right_path.write_text(json.dumps(dict(
            frame_convention="p_base = T_base_camera @ p_camera; coordinates in meters",
            T_flange_wrist=self.mount.tolist(),
            fixed_cameras=dict(head=dict(serial="263122071304", T_base_camera=self.front.tolist())))))
        self.options = ["--base-extrinsics-path", str(self.right_path),
                        "--left-front-extrinsics-path", str(self.left_path)]
        self.args = arguments("agentic", *self.options)
        self.control = SDKController(self.robot, self.node, self.args)
        self.client = SDKClient(self.control, SimpleNamespace(front=self.front, right_wrist=np.eye(4)))
        frames = self.node.snapshot.return_value

        def snapshot(*, geometry=None, decode_images=True):
            if not decode_images:
                return True
            if geometry is None:
                return frames
            for prefix, frame in (("front", FRONT_FRAME), ("left", LEFT_FRAME)):
                info = SimpleNamespace(width=8, height=8, k=[20,0,4,0,20,4,0,0,1],
                                       header=SimpleNamespace(frame_id=frame))
                geometry.update({prefix + "_rgb_info": info, prefix + "_info": info,
                    prefix + "_depth": SimpleNamespace(encoding="16UC1", width=8, height=8,
                        step=16, data=np.full((8,8), 500, dtype="<u2").tobytes(), is_bigendian=False),
                    prefix + "_depth_to_color": SimpleNamespace(rotation=np.eye(3), translation=[0,0,0])})
            return frames

        self.node.snapshot.side_effect = snapshot
        self.host = SDKHost(self.client, "test", log=Mock(), attach=Mock(), record_state=Mock())

    def test_composition_and_camera_point_plan_to_left(self):
        np.testing.assert_allclose(base_transform(self.args.left_base_pose), self.base, atol=1e-12)
        point = self.host.to_world("head", (4,4))
        np.testing.assert_allclose(point.xyz, self.goal, atol=.00005)
        plan = self.host.dispatch("goto", ("left", point.xyz), dict(dry_run=True))
        self.assertTrue(plan.reached, plan)
        self.robot.arm.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()
        self.args.execute = True
        with patch("time.sleep"):
            self.host.dispatch("goto", ("left", point.xyz), {})
        command = self.robot.send_joint_targets.call_args
        self.assertEqual(command.kwargs["only_side"], "left")
        np.testing.assert_allclose(command.args[0][7:], self.client.snapshot()["right"])
        np.testing.assert_allclose(self.client.pose(command.args[0][:6])[0],
            (np.linalg.inv(self.base) @ np.r_[self.goal, 1])[:3], atol=.001)

    def test_left_wrist_projection_and_both_arm_masks(self):
        from ..tools.kinematics import forward
        q = self.client.snapshot()["left"]
        p, r = forward(q[:6])
        flange = np.eye(4)
        flange[:3, :3], flange[:3, 3] = r.as_matrix(), p
        pose = self.base @ flange @ self.mount
        with patch("hybrid_rollout.aloha.agentic.vision.robot_pixels", return_value=np.zeros((8,8), bool)) as mask:
            views = capture(self.client, ["left_wrist"], 0)
        camera = views["left_wrist"].view.camera
        np.testing.assert_allclose(camera.pose, pose @ np.diag([1,-1,-1,1]), atol=1e-12)
        self.assertEqual(set(mask.call_args.args[3]), {"left", "right"})
        point = self.host.to_world("left_wrist", (4,4))
        np.testing.assert_allclose(point.xyz, (pose @ [0,0,.5,1])[:3], atol=.00005)
        np.testing.assert_allclose(self.host.to_pixel(point.xyz, cam="left_wrist"), [4,4], atol=.005)
        local = capsules(q)["right"]
        world = capsules(q, side="left", base=self.base)["left"]
        for a, b in zip(local, world):
            np.testing.assert_allclose(b["a"], self.base[:3,:3] @ a["a"] + self.base[:3,3])

    def test_bad_calibration_and_camera_frame_rejected(self):
        for key, value in (("arm", "right"), ("camera_frame_id", "depth_optical"),
                           ("validation_passed", False), ("T_left_base_camera", np.zeros((4,4)).tolist())):
            self.left_path.write_text(json.dumps(dict(self.left_data, **{key: value})))
            with self.subTest(key=key), self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                arguments("agentic", *self.options)
        self.left_path.write_text(json.dumps(self.left_data))
        self.args.frame_calibration["camera_frames"]["left_wrist"] = "different_optical"
        with self.assertRaises(Refused) as error:
            capture(self.client, ["left_wrist"], 0)
        self.assertIn("calibrated frame", str(error.exception))

    def test_explicit_pose_override_and_right_mode_ignore_left_file(self):
        args = arguments("direct", *self.options, "--left-base-pose", "0", "1", "0", "0", "0", "0")
        self.assertEqual(args.left_base_pose, [0,1,0,0,0,0])
        self.assertEqual(args.frame_calibration["left_base_source"], "explicit left_base_pose")
        self.left_path.unlink()
        args = parse_args(["--arms", "right", *self.options])
        self.assertIsNone(args.left_wrist_transform)

    def test_pixel_batch_uses_one_capture_and_matches_single_point_results(self):
        pixels = np.array([[3,4], [4,4], [5,4], [-1,4], [100,100]])
        self.node.snapshot.reset_mock()
        self.robot.read_state.reset_mock()
        with patch("hybrid_rollout.aloha.agentic.vision.align_depth", wraps=align_depth) as align, \
                patch("hybrid_rollout.aloha.agentic.vision.robot_pixels", wraps=robot_pixels) as mask:
            points = self.host.dispatch("to_world_many", ("head", pixels), {})
        self.node.snapshot.assert_called_once()
        self.robot.read_state.assert_called_once()
        align.assert_called_once()
        mask.assert_called_once()
        singles = [self.host.to_world("head", xy) for xy in pixels]
        self.assertEqual(points, singles)
        self.assertTrue(all(p.xyz is None for p in points[-2:]))
        # A known-plane batch uses the same camera pose and agrees with individual queries.
        plane_z = float(self.front[2,3] - .5)
        plane = self.host.to_world_many("head", pixels[:3], z=plane_z)
        self.assertEqual(plane, [self.host.to_world("head", xy, z=plane_z) for xy in pixels[:3]])
        self.robot.arm.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()

    def test_pixel_batches_refresh_between_calls_and_report_missing_depth(self):
        snapshot = self.node.snapshot.side_effect
        count = 0

        def changing_frame(*, geometry):
            nonlocal count
            count += 1
            frames = snapshot(geometry=geometry)
            if count < 3:
                geometry["front_depth"].data = np.full((8,8), 400 + count*100, dtype="<u2").tobytes()
            else:
                geometry["front_depth"] = None
                geometry["depth_status"] = {"front_depth": "Stale depth on front"}
            return frames

        self.node.snapshot.side_effect = changing_frame
        pixels = [(3,4), (4,4), (5,4)]
        first = self.host.to_world_many("head", pixels)
        second = self.host.to_world_many("head", pixels)
        self.assertEqual(count, 2)
        # Every point in one batch shares a depth; the next batch gets the new frame.
        np.testing.assert_allclose([p.xyz[2] for p in first], self.front[2,3] - .5, atol=.00005)
        np.testing.assert_allclose([p.xyz[2] for p in second], self.front[2,3] - .6, atol=.00005)
        missing = self.host.to_world_many("head", pixels)
        self.assertTrue(all(p.xyz is None and "Stale depth on front" in p.warning for p in missing))
        plane = self.host.to_world_many("head", pixels, z=float(self.front[2,3] - .5))
        self.assertTrue(all(p.xyz is not None and "Stale depth" not in (p.warning or "") for p in plane))

    def test_pixel_batch_rejects_bad_input_and_keeps_camera_freshness_guard(self):
        with patch.object(self.host, "refresh", wraps=self.host.refresh) as refresh:
            self.assertEqual(self.host.to_world_many("head", []), [])
            self.assertEqual(self.host.to_world_many("head", np.empty((0,2))), [])
            for pixels in ([1,2], [[1,2,3]], [[np.nan,0]], [[np.inf,0]], [["bad",1]], np.zeros((4097,2))):
                with self.subTest(pixels=str(pixels)[:60]), self.assertRaises(Refused):
                    self.host.to_world_many("head", pixels)
            refresh.assert_not_called()
        self.node.snapshot.side_effect = RuntimeError("Stale camera inputs: front")
        with self.assertRaisesRegex(RuntimeError, "Stale camera inputs: front"):
            self.host.to_world_many("head", [(4,4)])

    def test_sdk_camera_subscriptions_deliver_left_geometry(self):
        callbacks = {}

        class FakeNode:
            def __init__(self, name):
                pass

            def create_subscription(self, kind, topic, callback, qos):
                callbacks[topic] = callback
                if topic.endswith("camera_info"):
                    frame = LEFT_FRAME if "camera_l" in topic else FRONT_FRAME
                    message = SimpleNamespace(width=8, height=8,
                        k=[20,0,4,0,20,4,0,0,1], header=SimpleNamespace(frame_id=frame))
                elif "/extrinsics/" in topic:
                    message = SimpleNamespace(rotation=np.eye(3).flatten(), translation=[0,0,0])
                elif "/depth/" in topic:
                    message = SimpleNamespace(width=8, height=8, step=16, encoding="16UC1",
                        data=np.full((8,8), 500, dtype="<u2").tobytes(), is_bigendian=False)
                else:
                    message = SimpleNamespace(width=8, height=8, step=24, encoding="rgb8",
                        data=np.full((8,8,3), 100, dtype=np.uint8).tobytes())
                callback(message)
                return callback

            def get_node_names(self):
                return []

            def get_publishers_info_by_topic(self, topic):
                return []

            def destroy_node(self):
                pass

        modules = {"rclpy": SimpleNamespace(init=Mock(), shutdown=Mock()),
            "rclpy.node": SimpleNamespace(Node=FakeNode),
            "rclpy.executors": SimpleNamespace(SingleThreadedExecutor=Mock),
            "rclpy.qos": SimpleNamespace(qos_profile_sensor_data=object(), QoSProfile=lambda **kw: object(),
                DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL=1), ReliabilityPolicy=SimpleNamespace(RELIABLE=1)),
            "sensor_msgs.msg": SimpleNamespace(Image=object, CameraInfo=object),
            "realsense2_camera_msgs.msg": SimpleNamespace(Extrinsics=object)}

        def episode(controller, rig):
            data = {}
            controller.node.snapshot(geometry=data)
            self.assertTrue(all(data.get("left_" + key) is not None for key in
                                ("rgb_info", "depth", "info", "depth_to_color")))
            # Direct clearance keeps its two-camera API; Agentic gets the additional left geometry.
            self.assertNotIn("left_depth", controller.node.geometry_inputs())
            views = capture(SDKClient(controller, rig), ["left_wrist"], 0)
            self.assertTrue(np.isfinite(views["left_wrist"].view.depth).any())
            host = SDKHost(SDKClient(controller, rig), "test", log=Mock(), attach=Mock(), record_state=Mock())
            node, args = controller.node, controller.args
            original = node.latest.copy()
            try:
                # A stalled wrist depth stream must not block front-camera geometry or RGB.
                node.latest = {key: (msg, time.monotonic()) for key, (msg, _) in original.items()}
                message, _ = node.latest["right_depth"]
                node.latest["right_depth"] = (message, time.monotonic() - args.max_camera_age - 1.)
                self.assertIsNotNone(host.to_world("head", (4,4)).xyz)
                data = {}
                images = node.snapshot(geometry=data)
                self.assertIsNone(images[5])
                self.assertIsNone(data["right_depth"])
                point = host.to_world("right_wrist", (4,4))
                self.assertIsNone(point.xyz)
                self.assertIn("Stale depth on /camera_r/depth/image_rect_raw", point.warning)
                host.look("all")
                self.assertTrue(node.snapshot(decode_images=False))
                preview = host.dispatch("goto", ("right", None), dict(by=(0,0,0), dry_run=True))
                self.assertTrue(preview.reached)
                # Direct and explicit input checks still reject stale depth.
                args.policy = "direct"
                with self.assertRaisesRegex(RuntimeError, "right_depth.*age"):
                    node.snapshot()
                args.policy = "agentic"
                args.check_inputs = True
                with self.assertRaisesRegex(RuntimeError, "right_depth.*age"):
                    node.snapshot()
                args.check_inputs = False
                # Missing front depth returns no point; known-plane projection remains usable.
                del node.latest["front_depth"]
                point = host.to_world("head", (4,4))
                self.assertIsNone(point.xyz)
                self.assertIn("No depth received on /camera_f/depth/image_rect_raw", point.warning)
                optical_axis = rig.front[:3,2]
                plane_z = float(rig.front[2,3] + .5 * optical_axis[2])
                self.assertIsNotNone(host.to_world("head", (4,4), z=plane_z).xyz)
                # RGB freshness remains mandatory, including for the motion input guard.
                rgb, _ = node.latest["right"]
                node.latest["right"] = (rgb, time.monotonic() - args.max_camera_age - 1.)
                with self.assertRaisesRegex(StaleCameraInputs, "right \\(age"):
                    node.snapshot(decode_images=False)
                # New frames restore depth automatically, with no cached stale measurement.
                node.latest = {key: (msg, time.monotonic()) for key, (msg, _) in original.items()}
                point = host.to_world("head", (4,4))
                self.assertIsNotNone(point.xyz)
                self.assertNotIn("No depth received", point.warning or "")
                self.assertIsNotNone(node.snapshot()[5])
            finally:
                node.latest = original
                args.policy, args.check_inputs = "agentic", False

        with patch.dict("sys.modules", modules), patch("hybrid_rollout.aloha.tools.run_sdk.PiperXRobot",
                return_value=self.robot), patch("hybrid_rollout.aloha.tools.kinematics.check_sdk_model"), \
                patch("hybrid_rollout.aloha.agentic.episode.run_episode", side_effect=episode) as run_episode:
            run_sdk(["--policy", "agentic", "--arms", "both", "--use-depth", "--no-execute", *self.options])
        run_episode.assert_called_once()
        self.assertIn("/camera_l/color/camera_info", callbacks)
        self.assertIn("/camera_l/depth/camera_info", callbacks)
        self.assertIn("/camera_l/extrinsics/depth_to_color", callbacks)
        self.robot.arm.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()
        # Startup must fail before either policy is built or called, even in preview/input checks.
        self.states["right"].joints[3] = np.radians(89.748)
        self.states["left"].joints[3] = np.radians(89.442)
        for policy in ("agentic", "direct"):
            for arms in ("right", "both"):
                for check_inputs in (False, True):
                    self.robot.reset_mock()
                    self.robot.read_state.return_value = (self.states if arms == "both" else
                                                          {"right": self.states["right"]})
                    with self.subTest(policy=policy, arms=arms, check_inputs=check_inputs), \
                            patch.dict("sys.modules", modules), \
                            patch("hybrid_rollout.aloha.tools.run_sdk.PiperXRobot", return_value=self.robot), \
                            patch("hybrid_rollout.aloha.tools.kinematics.check_sdk_model") as fk, \
                            patch("hybrid_rollout.aloha.agentic.episode.run_episode") as agent_episode, \
                            patch("hybrid_rollout.aloha.direct.episode.run_episode") as direct_episode, \
                            patch("hybrid_rollout.aloha.direct.episode.build_policy") as build:
                        options = ["--policy", policy, "--arms", arms, "--execute", *self.options]
                        if check_inputs:
                            options.append("--check-inputs")
                        with self.assertRaisesRegex(ValueError, "起始姿态超出 SDK") as error:
                            run_sdk(options)
                        self.assertIn("right J4", str(error.exception))
                        self.assertEqual("left J4" in str(error.exception), arms == "both")
                        fk.assert_not_called()
                        build.assert_not_called()
                        agent_episode.assert_not_called()
                        direct_episode.assert_not_called()
                        self.robot.arm.assert_not_called()
                        self.robot.send_joint_targets.assert_not_called()
                        self.robot.stop.assert_called_once()
