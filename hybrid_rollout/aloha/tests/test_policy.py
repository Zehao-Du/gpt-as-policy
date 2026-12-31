"""Offline checks for ALOHA data conversion and command bounds."""

import base64
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..tools.actions import checked_chunk, checked_target, interpolated_targets, limited_target
from ..tools.images import ros_depth_image, ros_rgb_image
from ..direct.policy import GPTDirectPolicy, GPTReviewer, observation, parse_review, piper_x_urdf_description
from ..tools.kinematics import check_sdk_model, decode_eef_chunk, flange_feedback, forward, inverse
from ..tools.gripper_geometry import fingertip_feedback, gripper_description
from ..tools.depth_geometry import CandidateClearanceEstimator
from ..direct.prompting import direct_instructions
from ..tools.tasks import TASK_PROMPTS


def response(decision, values):
    return {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": json.dumps({"decision": decision,
                                                      "right_target": values})}]}]}


class PolicyTests(unittest.TestCase):
    def test_new_wrist_extrinsics_keep_front_and_conservative_uncertainty(self):
        legacy = CandidateClearanceEstimator()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "right_wrist_candidate.json"
            wrist = np.eye(4)
            wrist[:3, 3] = [.01, -.07, .04]
            path.write_text(json.dumps({
                "status": "candidate_independent_board_reposition_checked",
                "frame_convention": "p_base = T_base_camera @ p_camera; coordinates in meters",
                "camera_frame_id": "camera_r_color_optical_frame",
                "T_flange_wrist": wrist.tolist(),
                "holdout_max_translation_m": .0054,
            }), encoding="utf-8")
            new = CandidateClearanceEstimator(wrist_path=path)
            np.testing.assert_allclose(new.front, legacy.front)
            np.testing.assert_allclose(new.right_wrist, wrist)
            self.assertEqual(new.wrist_source, "new")
            self.assertEqual(new.wrist_holdout_max_m, .0054)
            self.assertGreaterEqual(new.holdout_max_m, legacy.holdout_max_m)
            identity = SimpleNamespace(rotation=np.eye(3).ravel().tolist(),
                                       translation=[0, 0, 0])
            inputs = dict(front_depth=object(), front_info=object(),
                          front_depth_to_color=identity, right_depth=object(),
                          right_info=object(), right_depth_to_color=identity)
            planes = [{"table_base_z_m": -.018}, {"table_base_z_m": -.026}]
            fingers = {"tip": {"lowest_surface_base_z_m": .05}}
            with patch("hybrid_rollout.aloha.tools.depth_geometry.fingertip_feedback",
                       return_value=fingers):
                with patch.object(legacy, "_table_plane", side_effect=planes):
                    old_result = legacy.estimate(np.zeros(6), .05,
                                                 fixed_table_base_z_m=None, **inputs)
                with patch.object(new, "_table_plane", side_effect=planes):
                    new_result = new.estimate(np.zeros(6), .05,
                                              fixed_table_base_z_m=None, **inputs)
            self.assertEqual(old_result["table_height_source"], "front")
            self.assertAlmostEqual(old_result["table_base_z_m"], -.018)
            self.assertEqual(new_result["table_height_source"], "right_wrist")
            self.assertAlmostEqual(new_result["table_base_z_m"], -.026)
            self.assertAlmostEqual(new_result["estimated_clearance_m"], .076)

    def test_fixed_table_height_overrides_disagreeing_depth_planes(self):
        estimator = CandidateClearanceEstimator()
        identity = SimpleNamespace(rotation=np.eye(3).ravel().tolist(),
                                   translation=[0, 0, 0])
        inputs = dict(front_depth=object(), front_info=object(),
                      front_depth_to_color=identity, right_depth=object(),
                      right_info=object(), right_depth_to_color=identity)
        planes = [{"table_base_z_m": -.018}, {"table_base_z_m": -.068}]
        fingers = {"tip": {"lowest_surface_base_z_m": .05}}
        with patch("hybrid_rollout.aloha.tools.depth_geometry.fingertip_feedback",
                   return_value=fingers):
            with patch.object(estimator, "_table_plane", side_effect=planes):
                result = estimator.estimate(np.zeros(6), .05, **inputs)
            with patch.object(estimator, "_table_plane", side_effect=planes):
                depth_result = estimator.estimate(np.zeros(6), .05,
                                                  fixed_table_base_z_m=None, **inputs)
        self.assertEqual(result["status"], "candidate_only")
        self.assertEqual(result["table_height_source"], "fixed_manual")
        self.assertAlmostEqual(result["table_base_z_m"], -.022)
        self.assertAlmostEqual(result["estimated_clearance_m"], .072)
        self.assertEqual(result["front_plane"], planes[0])
        self.assertEqual(result["right_plane"], planes[1])
        self.assertEqual(depth_result["status"], "inconsistent")

    def test_fixed_table_height_works_without_depth_plane(self):
        estimator = CandidateClearanceEstimator()
        result = estimator.estimate(np.zeros(6), .05, front_depth=None, front_info=None)
        self.assertEqual(result["status"], "candidate_only")
        self.assertEqual(result["table_height_source"], "fixed_manual")
        self.assertAlmostEqual(result["table_base_z_m"], -.022)
        self.assertAlmostEqual(result["estimated_clearance_m"],
                               result["lowest_finger_base_z_m"] + .022)
        self.assertIsNone(result["front_plane"])
        self.assertIsNone(result["right_plane"])

    def test_codex_errors_include_cli_diagnostics(self):
        from ..direct.codex_transport import CodexTransport

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "codex_home"
            home.mkdir()
            (home / "config.toml").write_text("", encoding="utf-8")
            executable = root / "fake_codex"
            executable.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys, time\n"
                "prompt = sys.stdin.read()\n"
                "print(json.dumps({'type': 'error', 'message': 'model unavailable'}), flush=True)\n"
                "print('authentication rejected', file=sys.stderr, flush=True)\n"
                "if 'TIMEOUT' in prompt: time.sleep(2)\n"
                "sys.exit(1)\n", encoding="utf-8")
            os.chmod(executable, 0o700)
            body = {"instructions": "FAIL", "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "{}"}]}],
                "text": {"format": {"schema": {"type": "object"}}}}
            with patch("hybrid_rollout.aloha.tools.codex_transport.shutil.which",
                       return_value=str(executable)):
                transport = CodexTransport(home, timeout=1)
                with self.assertRaises(RuntimeError) as failed:
                    transport.request(body)
                self.assertIn("model unavailable", str(failed.exception))
                self.assertIn("authentication rejected", str(failed.exception))
                body["instructions"] = "TIMEOUT"
                transport.timeout = 0.2
                with self.assertRaises(TimeoutError) as timed_out:
                    transport.request(body)
                self.assertIn("model unavailable", str(timed_out.exception))
                self.assertIn("authentication rejected", str(timed_out.exception))

    def test_codex_transport_starts_fresh_structured_conversations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "codex_home"
            home.mkdir()
            (home / "config.toml").write_text("", encoding="utf-8")
            executable = root / "fake_codex"
            executable.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, pathlib, sys, uuid\n"
                "args = sys.argv[1:]\n"
                "assert args[0] == 'exec' and '--sandbox' in args and 'read-only' in args\n"
                "assert args[args.index('-c') + 1] == 'model_reasoning_effort=medium'\n"
                "assert args[args.index('--model') + 1] == 'test-model'\n"
                "assert os.environ['CODEX_HOME'].endswith('/codex_home')\n"
                "assert os.environ['http_proxy'] == os.environ['https_proxy'] == 'http://127.0.0.1:7890'\n"
                "assert os.environ['HTTP_PROXY'] == os.environ['HTTPS_PROXY'] == 'http://127.0.0.1:7890'\n"
                "assert os.environ['ALL_PROXY'] == 'socks5h://127.0.0.1:7890'\n"
                "assert os.environ['all_proxy'] == 'socks5h://127.0.0.1:7890'\n"
                "assert args.count('--image') == 2\n"
                "prompt = sys.stdin.read()\n"
                "assert 'IMAGE ORDER' in prompt or 'OMIT_THREAD' in prompt\n"
                "schema = pathlib.Path(args[args.index('--output-schema') + 1])\n"
                "assert json.loads(schema.read_text())['type'] == 'object'\n"
                "answer = pathlib.Path(args[args.index('--output-last-message') + 1])\n"
                "answer.write_text(json.dumps({'action_reason': 'Move.', 'right_targets': [[0] * 7]}))\n"
                "if 'OMIT_THREAD' not in prompt:\n"
                "    print(json.dumps({'type': 'thread.started', 'thread_id': str(uuid.uuid4())}))\n"
                "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 10, 'cached_input_tokens': 3, 'output_tokens': 4}}))\n",
                encoding="utf-8")
            os.chmod(executable, 0o700)
            body = {"instructions": "IMAGE ORDER", "input": [{"role": "user", "content": [
                {"type": "input_text", "text": '{"task":"pick"}'},
                {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/2Q=="},
                {"type": "input_image", "image_url": "data:image/png;base64,iVBORw=="}]}],
                "text": {"format": {"schema": {"type": "object"}}}}
            with patch("hybrid_rollout.aloha.tools.codex_transport.shutil.which",
                       return_value=str(executable)):
                transport = GPTReviewer(root / "missing_api_key_file",
                                        transport_mode="codex", codex_home=home, timeout=5, codex_model="test-model",
                                        reasoning_effort="medium",
                                        codex_http_proxy="http://127.0.0.1:7890",
                                        codex_all_proxy="socks5h://127.0.0.1:7890")
                with self.assertLogs("hybrid_rollout.aloha.tools.codex_transport", level="INFO") as logs:
                    first = transport.request(body)
                    second = transport.request(body)
            self.assertNotEqual(first["codex_thread_id"], second["codex_thread_id"])
            self.assertEqual(first["usage"]["input_tokens"], 10)
            self.assertIn("Codex round 1 conversation started, prompt submitted at ", logs.output[0])
            self.assertIn("Codex round 1 returned ", logs.output[1])
            self.assertIn("s after conversation start", logs.output[1])
            self.assertIn("Codex round 1 tokens: input=10 cached_input=3 output=4 total=14",
                          logs.output[2])
            self.assertIn("Codex round 2 conversation started, prompt submitted at ", logs.output[3])
            self.assertIn("Codex round 2 returned ", logs.output[4])
            self.assertIn("s after conversation start", logs.output[4])
            self.assertIn("Codex round 2 tokens: input=10 cached_input=3 output=4 total=14",
                          logs.output[5])
            self.assertEqual(json.loads(first["output"][0]["content"][0]["text"])["action_reason"],
                             "Move.")
            body["instructions"] = "OMIT_THREAD"
            with self.assertLogs("hybrid_rollout.aloha.tools.codex_transport", level="INFO") as missing:
                transport.request(body)
            self.assertFalse(any("conversation started" in line for line in missing.output))
            self.assertTrue(any("returned without a thread.started event" in line
                                for line in missing.output))

    def test_candidate_depth_clearance_uses_rgb_optical_frame(self):
        estimator = CandidateClearanceEstimator()
        joints = [0.1, 1.1, -1.2, 0.1, 0.2, -0.1]
        width, height = 320, 240
        fx = fy = 250.0
        cx, cy = width / 2, height / 2
        v, u = np.indices((height, width))
        rotation = estimator.front[:3, :3]
        origin_z = estimator.front[2, 3]
        table_z = 0.05
        ray_z = (rotation[2, 0] * (u - cx) / fx +
                 rotation[2, 1] * (v - cy) / fy + rotation[2, 2])
        depth_mm = np.rint((table_z - origin_z) / ray_z * 1000).clip(0, 65535).astype('<u2')
        depth = SimpleNamespace(encoding='16UC1', width=width, height=height,
                                step=width * 2, data=depth_mm.tobytes(), is_bigendian=False)
        info = SimpleNamespace(width=width, height=height,
                               k=[fx, 0, cx, 0, fy, cy, 0, 0, 1])
        identity = SimpleNamespace(rotation=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                                   translation=[0, 0, 0])
        result = estimator.estimate(joints, 0.05, front_depth=depth,
                                    front_info=info, front_depth_to_color=identity,
                                    fixed_table_base_z_m=None)
        self.assertEqual(result['status'], 'candidate_only')
        self.assertAlmostEqual(result['table_base_z_m'], table_z, delta=0.002)
        self.assertAlmostEqual(result['estimated_clearance_m'],
                               result['lowest_finger_base_z_m'] - table_z, delta=0.002)
        missing_transform = estimator.estimate(joints, 0.05, front_depth=depth,
                                               front_info=info, fixed_table_base_z_m=None)
        self.assertEqual(missing_transform['status'], 'unavailable')

    def test_packaged_finger_mesh_and_mimic_joints_place_both_tips(self):
        model = gripper_description()
        self.assertEqual(model["opening_range_m"], [0.0, 0.1])
        self.assertEqual(set(model["fingers"]), {"gripper_link1", "gripper_link2"})
        closed = fingertip_feedback([0.1, 1.1, -1.2, 0.1, 0.2, -0.1], 0.0)
        opened = fingertip_feedback([0.1, 1.1, -1.2, 0.1, 0.2, -0.1], 0.05)
        def span(points):
            a = np.array(points["gripper_link1"]["tip_center_base_xyz_m"])
            b = np.array(points["gripper_link2"]["tip_center_base_xyz_m"])
            return np.linalg.norm(a - b)
        self.assertAlmostEqual(span(opened) - span(closed), 0.05, places=3)
        self.assertTrue(all(np.isfinite(finger["lowest_surface_base_z_m"])
                            for finger in opened.values()))

    def test_packaged_piper_x_urdf_matches_controller_kinematics(self):
        joints = np.array([0.1, 1.1, -1.2, 0.1, 0.2, -0.1])
        position = np.zeros(3)
        rotation = Rotation.identity()
        for angle, joint in zip(joints, piper_x_urdf_description()["joints"]):
            position += rotation.apply(joint["origin_xyz_m"])
            rotation = (rotation * Rotation.from_euler("xyz", joint["origin_rpy_rad"])
                        * Rotation.from_rotvec(np.array(joint["axis_xyz"]) * angle))
        model_position, model_rotation = forward(joints)
        np.testing.assert_allclose(position, model_position, atol=1e-6)
        self.assertLess((rotation.inv() * model_rotation).magnitude(), 1e-6)

    def test_waypoint_interpolation_respects_duration_and_speed(self):
        start = np.zeros(7)
        short = np.array([0.02] + [0] * 6)
        path = interpolated_targets(start, short, duration_s=0.1, hz=30,
                                    max_joint_speed=2, max_gripper_speed=3)
        self.assertEqual(path.shape, (3, 7))
        np.testing.assert_allclose(path[-1], short)
        large = np.array([0.5] + [0] * 5 + [0.1])
        path = interpolated_targets(start, large, duration_s=0.1, hz=30,
                                    max_joint_speed=2, max_gripper_speed=3)
        self.assertEqual(path.shape, (8, 7))
        np.testing.assert_allclose(path[-1], large)
        self.assertLessEqual(np.max(np.abs(np.diff(np.vstack([start, path]), axis=0)[:, :6])),
                             2 / 30 + 1e-9)
        self.assertLessEqual(np.max(np.abs(np.diff(np.vstack([start, path]), axis=0)[:, 6])),
                             3 / 30 + 1e-9)

    def test_padded_depth_image_has_metric_legend_and_invalid_pixels(self):
        values = np.array([0, 150, 1000], dtype="<u2").tobytes() + b"\x00\x00"
        message = SimpleNamespace(encoding="16UC1", height=1, width=3, step=8,
                                  is_bigendian=False, data=values)
        image = ros_depth_image(message)
        self.assertEqual(image.shape, (1, 3, 3))
        np.testing.assert_array_equal(image[0, 0], [255, 0, 255])
        np.testing.assert_array_equal(image[0, 1], [255, 255, 255])
        np.testing.assert_array_equal(image[0, 2], [0, 0, 0])
        close_view = ros_depth_image(message, near_m=0.05, far_m=0.45)
        self.assertTrue(0 < close_view[0, 1, 0] < 255)
        with self.assertRaisesRegex(ValueError, "display range"):
            ros_depth_image(message, near_m=0.45, far_m=0.05)

    def test_padded_bgr_image(self):
        msg = SimpleNamespace(encoding="bgr8", height=1, width=2, step=8,
                              data=bytes([3, 2, 1, 6, 5, 4, 0, 0]))
        self.assertEqual(ros_rgb_image(msg).tolist(), [[[1, 2, 3], [4, 5, 6]]])

    def test_gpt_review_accept_and_bounded_correction(self):
        proposed = np.array([0, 0, 0, 0, 0, 0, 0.05])
        target, kind = parse_review(response("accept", proposed.tolist()), proposed)
        self.assertEqual(kind, "accept")
        self.assertTrue(np.array_equal(target, proposed))
        target, kind = parse_review(response("correct", (proposed + 0.02).tolist()), proposed)
        self.assertEqual(kind, "correct")
        self.assertTrue(np.allclose(target, proposed + 0.02))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            parse_review(response("correct", (proposed + 0.06).tolist()), proposed)
        with self.assertRaisesRegex(ValueError, "changed"):
            parse_review(response("accept", (proposed + 0.01).tolist()), proposed)

    def test_feedback_and_speed_limits(self):
        measured = np.zeros(7)
        desired = np.array([0.1] * 6 + [0.05])
        self.assertTrue(np.allclose(checked_target(desired, measured), desired))
        limited = limited_target(measured, desired, hz=30, max_joint_speed=0.2,
                                 max_gripper_speed=0.02)
        self.assertTrue(np.allclose(limited[:6], 0.2 / 30))
        self.assertAlmostEqual(limited[6], 0.02 / 30)
        with self.assertRaisesRegex(ValueError, "too far"):
            checked_target(np.array([0.2] * 6 + [0.05]), measured)
        with self.assertRaisesRegex(ValueError, "finite"):
            checked_target(np.array([float("nan")] * 7), measured)

    def test_right_arm_observation_mapping(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        obs = observation(image, image, np.ones(7), np.arange(7), "pick")
        self.assertEqual(set(obs["images"]), {"cam_high", "cam_right_wrist"})
        self.assertEqual(obs["images"]["cam_high"].shape, (3, 224, 224))
        self.assertEqual(obs["state"].tolist(), [0.0] * 7 + list(range(7)))

    def test_request_uses_key_file_and_structured_output(self):
        proposed = np.array([0.0] * 6 + [0.05])
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            key_file = Path(directory) / "api"
            key_file.write_text("gpt: test-only-key\n")

            class FakeStream:
                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

                def read(self, *_):
                    return json.dumps(response("accept", proposed.tolist())).encode()

            with patch("urllib.request.urlopen", return_value=FakeStream()) as opened:
                target, kind = GPTReviewer(key_file).review(image, image, proposed, proposed, "pick")
            self.assertEqual(kind, "accept")
            self.assertTrue(np.array_equal(target, proposed))
            request = opened.call_args.args[0]
            payload = json.loads(request.data)
            self.assertEqual(payload["text"]["format"]["type"], "json_schema")
            self.assertEqual(payload["reasoning"]["effort"], "xhigh")
            self.assertEqual(payload["model"], "openai/gpt-6-astra")
            self.assertEqual(request.full_url, "https://zenmux.ai/api/v1/responses")
            self.assertEqual(request.get_header("Authorization"), "Bearer test-only-key")

    def test_hybrid_reviewer_receives_six_camera_views(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        target = np.array([0.0] * 6 + [0.05])
        reviewer = GPTReviewer("unused")
        with patch.object(reviewer, "request", return_value=response("accept", target.tolist())) as requested:
            reviewer.review(image, image, target, target, "pick", left=image,
                            front_depth=image, left_depth=image, wrist_depth=image)
        content = requested.call_args.args[0]["input"][0]["content"]
        metadata = json.loads(content[0]["text"])
        self.assertEqual(metadata["images_per_observation"],
                         ["front_rgb", "left_rgb", "right_rgb",
                          "front_depth", "left_depth", "right_depth"])
        self.assertEqual(sum(part["type"] == "input_image" for part in content), 6)

    def test_reasoning_effort_reaches_direct_request(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        measured = np.array([0.0] * 6 + [0.05])
        direct = GPTDirectPolicy("unused", reasoning_effort="low")
        completed = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({"done": True,
                "stop_reason": "task_complete",
                "action_reason": "The object is inside the target.",
                "right_targets": [measured.tolist()] * 3})}]}]}
        with patch.object(direct.transport, "request", return_value=completed) as requested:
            direct.infer(image, image, measured, "pick")
        self.assertEqual(requested.call_args.args[0]["reasoning"]["effort"], "low")

    def test_explicit_proxy_routes_request(self):
        with tempfile.TemporaryDirectory() as directory:
            key_file = Path(directory) / "api"
            key_file.write_text("gpt: test-only-key\n")
            stream = MagicMock()
            stream.__enter__.return_value = stream
            stream.read.return_value = b'{"status":"completed"}'
            opener = Mock()
            opener.open.return_value = stream
            with patch("urllib.request.build_opener", return_value=opener) as built:
                reply = GPTReviewer(key_file, proxy_url="http://127.0.0.1:7890").request({})
            self.assertEqual(reply["status"], "completed")
            self.assertEqual(built.call_args.args[0].proxies["https"], "http://127.0.0.1:7890")
            self.assertEqual(opener.open.call_args.args[0].full_url,
                             "https://zenmux.ai/api/v1/responses")

    def test_direct_gpt_bounded_target_and_done(self):
        measured = np.array([0.0, 0.7, -0.8, 0.0, 0.0, 0.0, 0.05])
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            key_file = Path(directory) / "api"
            key_file.write_text("gpt: test-only-key\n")
            direct = GPTDirectPolicy(key_file)

            def direct_response(done, targets, reason=None):
                return {"status": "completed", "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps({"done": done,
                        "stop_reason": reason or ("task_complete" if done else "none"),
                        "action_reason": "Move toward the target.",
                        "right_targets": targets})}]}]}

            chunk = [(measured + offset).tolist() for offset in (0.01, 0.02, 0.03)]
            with patch.object(direct.transport, "request",
                              return_value=direct_response(False, chunk)):
                targets, done = direct.infer(image, image, measured, "pick")
            self.assertFalse(done)
            self.assertEqual(targets.shape, (3, 7))
            self.assertTrue(np.allclose(targets[-1], measured + 0.03))
            with patch.object(direct.transport, "request",
                              return_value=direct_response(False, chunk[:2] + [[0.1] * 6 + [0.08]])):
                with self.assertRaisesRegex(ValueError, "too far"):
                    direct.infer(image, image, measured, "pick")
            with patch.object(direct.transport, "request",
                              return_value=direct_response(True, [measured.tolist()] * 3)):
                targets, done = direct.infer(image, image, measured, "pick")
            self.assertTrue(done)
            self.assertEqual(direct.last_stop_reason, "task_complete")
            self.assertEqual(direct.last_action_reason, "Move toward the target.")
            self.assertTrue(np.allclose(targets, measured))
            with patch.object(direct.transport, "request", return_value=direct_response(
                    True, [measured.tolist()] * 3, "no_safe_step")):
                with self.assertRaisesRegex(ValueError, "Invalid GPT direct decision"):
                    direct.infer(image, image, measured, "pick")
            with patch.object(direct.transport, "request", return_value=direct_response(
                    False, chunk, "task_complete")):
                with self.assertRaisesRegex(ValueError, "Invalid GPT direct decision"):
                    direct.infer(image, image, measured, "pick")
            with patch.object(direct.transport, "request",
                              return_value=direct_response(False, chunk[:2])):
                with self.assertRaisesRegex(ValueError, "Expected 3"):
                    direct.infer(image, image, measured, "pick")
            with patch.object(direct.transport, "request",
                              return_value=direct_response(True, chunk)):
                with self.assertRaisesRegex(ValueError, "Done decision"):
                    direct.infer(image, image, measured, "pick")

    def test_abs_joint_request_uses_piper_x_urdf_and_enforces_its_limits(self):
        measured = np.array([0.0, 0.7, -0.02, 0.0, 0.0, 0.0, 0.05])
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        direct = GPTDirectPolicy("unused", output_mode="abs_joint",
                                 action_chunk_steps=1, max_joint_step=0.1,
                                 gpt_can_stop=False)
        invalid = measured.copy()
        invalid[2] = 0.01  # Joint 3 exceeds the URDF upper bound of zero.
        completed = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({
                "action_reason": "Move the right arm.",
                "right_targets": [invalid.tolist()]})}]}]}
        with patch.object(direct.transport, "request", return_value=completed) as requested:
            with self.assertRaisesRegex(ValueError, "Piper-X URDF limits"):
                direct.infer(image, image, measured, "pick")
        body = requested.call_args.args[0]
        data = json.loads(body["input"][0]["content"][0]["text"])
        joints = data["piper_x_urdf"]["joints"]
        self.assertEqual([joint["name"] for joint in joints],
                         [f"joint{i}" for i in range(1, 7)])
        self.assertEqual([joint["parent"] for joint in joints],
                         ["base_link", "link1", "link2", "link3", "link4", "link5"])
        self.assertEqual(joints[2]["upper_rad"], 0.0)
        self.assertEqual(joints[0]["origin_xyz_m"], [0.0, 0.0, 0.123])
        self.assertIn("piper_x_urdf", body["instructions"])

    def test_chunk_checks_each_successive_target(self):
        measured = np.zeros(7)
        targets = checked_chunk([[0.01] * 7, [0.02] * 7, [0.03] * 7], measured,
                                steps=3, max_joint_step=0.05, max_gripper_step=0.01)
        self.assertEqual(targets.shape, (3, 7))
        with self.assertRaisesRegex(ValueError, "too far"):
            checked_chunk([[0.01] * 7, [0.02] * 7, [0.08] * 7], measured,
                          steps=3, max_joint_step=0.05, max_gripper_step=0.01)

    def test_automatic_chunk_length_accepts_variable_size_and_rejects_oversize(self):
        measured = np.array([0.0] * 6 + [0.05])
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        direct = GPTDirectPolicy("unused", action_chunk_steps=None)

        def reply(targets):
            return {"status": "completed", "output": [{"type": "message", "content": [
                {"type": "output_text", "text": json.dumps({"done": False,
                    "stop_reason": "none",
                    "action_reason": "Open the gripper slightly.",
                    "right_targets": targets})}]}]}

        for count in (1, 4, 15):
            with patch.object(direct.transport, "request",
                              return_value=reply([measured.tolist()] * count)) as requested:
                targets, done = direct.infer(image, image, measured, "pick")
            self.assertEqual(targets.shape, (count, 7))
            self.assertFalse(done)
            schema = requested.call_args.args[0]["text"]["format"]["schema"]
            self.assertEqual(schema["properties"]["right_targets"]["minItems"], 1)
            self.assertEqual(schema["properties"]["right_targets"]["maxItems"], 15)
        for count in (0, 16):
            with patch.object(direct.transport, "request",
                              return_value=reply([measured.tolist()] * count)):
                with self.assertRaisesRegex(ValueError, "Expected 1 to 15"):
                    direct.infer(image, image, measured, "pick")

    def test_piperx_flange_fk_ik_and_sdk_model_check(self):
        joints = np.array([0.1, 1.1, -1.2, 0.1, 0.2, -0.1])
        position, rotation = forward(joints)
        solved = inverse(joints, position, rotation)
        np.testing.assert_allclose(solved, joints, atol=1e-5)
        check_sdk_model(joints, np.r_[position, rotation.as_euler("xyz")])
        from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh
        check_sdk_model(joints, fk_from_mdh(get_mdh("piper_x"), joints.tolist()))
        with self.assertRaisesRegex(ValueError, "disagree"):
            check_sdk_model(joints, np.r_[position + [0.02, 0, 0], rotation.as_euler("xyz")])

    def test_eef_chunk_absolute_and_observation_anchored_relative(self):
        feedback = np.array([0.1, 1.1, -1.2, 0.1, 0.2, -0.1, 0.05])
        pose = flange_feedback(feedback[:6], feedback[6])
        absolute = decode_eef_chunk([pose, pose], feedback, mode="abs_eef", steps=2,
            max_translation_step=.005, max_rotation_step=.05,
            max_joint_step=.05, max_gripper_step=.01)
        relative = decode_eef_chunk([[0, 0, 0, 0, 0, 0, .05]] * 2, feedback,
            mode="rel_eef", steps=2, max_translation_step=.005,
            max_rotation_step=.05, max_joint_step=.05, max_gripper_step=.01)
        np.testing.assert_allclose(absolute, np.tile(feedback, (2, 1)), atol=1e-5)
        np.testing.assert_allclose(relative, np.tile(feedback, (2, 1)), atol=1e-5)
        with self.assertRaisesRegex(ValueError, "translation step"):
            decode_eef_chunk([pose + [0.02, 0, 0, 0, 0, 0, 0]], feedback,
                mode="abs_eef", steps=1, max_translation_step=.005,
                max_rotation_step=.05, max_joint_step=.05, max_gripper_step=.01)

    def test_eef_request_decodes_before_returning_joint_chunk(self):
        feedback = np.array([0.1, 1.1, -1.2, 0.1, 0.2, -0.1, 0.05])
        pose = flange_feedback(feedback[:6], feedback[6]).tolist()
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        direct = GPTDirectPolicy("unused", action_chunk_steps=2, output_mode="abs_eef")
        completed = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({"done": False,
                "stop_reason": "none",
                "action_reason": "Hold the measured pose.",
                "right_targets": [pose, pose]})}]}]}
        with patch.object(direct.transport, "request", return_value=completed) as requested:
            targets, done = direct.infer(image, image, feedback, "pick")
        self.assertFalse(done)
        np.testing.assert_allclose(targets, np.tile(feedback, (2, 1)), atol=1e-5)
        request_text = requested.call_args.args[0]["input"][0]["content"][0]["text"]
        self.assertEqual(json.loads(request_text)["output_mode"], "abs_eef")

    def test_relative_eef_waypoints_share_observation_anchor(self):
        feedback = np.array([0.1, 1.1, -1.2, 0.1, 0.2, -0.1, 0.05])
        anchor_p, anchor_r = forward(feedback[:6])
        expected = [feedback.copy(), feedback.copy()]
        expected[0][0] += .002
        expected[1][0] += .004
        rows = []
        for target in expected:
            position, rotation = forward(target[:6])
            rows.append(np.r_[anchor_r.inv().apply(position - anchor_p),
                              (anchor_r.inv() * rotation).as_rotvec(), target[6]])
        decoded = decode_eef_chunk(rows, feedback, mode="rel_eef", steps=2,
            max_translation_step=.005, max_rotation_step=.05,
            max_joint_step=.01, max_gripper_step=.01)
        np.testing.assert_allclose(decoded, expected, atol=2e-4)

    def test_prompt_contract_changes_with_mode_and_horizon(self):
        common = dict(control_hz=30, max_joint_step=.006,
                      max_gripper_step=.0006, max_eef_translation_step=.005,
                      max_eef_rotation_step=.05, observation_count=3)
        absolute = direct_instructions(output_mode="abs_eef", action_chunk_steps=4, **common)
        relative = direct_instructions(output_mode="rel_eef", action_chunk_steps=None, **common)
        joint = direct_instructions(output_mode="abs_joint", action_chunk_steps=4, **common)
        self.assertIn("fixed base_link frame", absolute)
        self.assertIn("exactly 4", absolute)
        self.assertIn("SAME T_anchor", relative)
        self.assertIn("1 to 15", relative)
        self.assertIn("six absolute right-arm", joint)
        self.assertIn("30 Hz", relative)
        self.assertIn("3 decision-time observations", relative)
        self.assertIn("TABLETOP APPROACH", joint)
        self.assertIn("finger tips above the tabletop", joint)
        self.assertIn("occlusion alone is not evidence", joint)
        self.assertIn("close only after side overlap is visible", joint)
        self.assertIn("make one further deliberate descent of about 2 cm", joint)
        self.assertIn("there is not enough visible room for the full 2 cm", joint)
        self.assertIn("only 1 or 2 targets", relative)
        self.assertNotIn("DROID", relative)

    def test_every_grasp_task_checks_left_view_and_finger_height_before_closing(self):
        common = dict(output_mode="abs_joint", action_chunk_steps=None,
                      control_hz=30, max_joint_step=2, max_gripper_step=.2,
                      max_eef_translation_step=.05, max_eef_rotation_step=.5,
                      observation_count=3, has_left_camera=True, has_depth=True)
        for task_type in TASK_PROMPTS:
            with self.subTest(task_type=task_type):
                prompt = direct_instructions(task_type=task_type, **common)
                self.assertIn("PRE-GRASP HEIGHT CHECK", prompt)
                self.assertIn("pay particular attention to the LEFT wrist RGB view", prompt)
                self.assertIn("continue lowering instead of closing in the air", prompt)
                self.assertIn("pads to overlap a graspable part", prompt)
                self.assertIn("keeping the fingertips and gripper clear of the tabletop", prompt)
                self.assertIn("object sits deeper between the broad inner pads", prompt)
                self.assertIn("re-observe the left wrist view", prompt)

    def test_cup_prompt_has_cup_strategy_without_cube_instructions(self):
        cup = direct_instructions(
            output_mode="abs_joint", action_chunk_steps=None, control_hz=30,
            max_joint_step=2, max_gripper_step=.2,
            max_eef_translation_step=.05, max_eef_rotation_step=.5,
            observation_count=3, has_depth=True, task_type="green_cup_lift",
            assess_grasp=True)
        self.assertIn("GREEN CUP APPROACH AND LIFT", cup)
        self.assertIn("below the rim", cup)
        self.assertIn("Do not freeze or lift merely because the table is near", cup)
        self.assertIn("right_targets", cup)
        self.assertIn("grasp_status", cup)
        self.assertNotIn("cube", cup)

    def test_cup_stack_prompt_tracks_colors_and_verifies_placement(self):
        stack = direct_instructions(
            output_mode="abs_joint", action_chunk_steps=None, control_hz=30,
            max_joint_step=2, max_gripper_step=.2,
            max_eef_translation_step=.05, max_eef_rotation_step=.5,
            observation_count=3, has_depth=True, task_type="cup_stack",
            assess_grasp=True)
        self.assertIn("MULTICOLOR CUP STACKING", stack)
        self.assertIn("keep the colors distinct", stack)
        self.assertIn("grasp across a diameter", stack)
        self.assertIn("broad inner finger pads overlap", stack)
        self.assertIn("Do not pinch using only the finger tips", stack)
        self.assertIn("supported by the cup geometry", stack)
        self.assertIn("both the right-wrist and left-wrist RGB views", stack)
        self.assertIn("release only after both views show alignment", stack)
        self.assertIn("Repeat with every remaining cup", stack)
        self.assertIn("grasp_status", stack)
        self.assertNotIn("cube", stack)

    def test_hammer_prompt_requires_handle_grasp_and_single_gentle_tap(self):
        hammer = direct_instructions(
            output_mode="abs_joint", action_chunk_steps=None, control_hz=30,
            max_joint_step=2, max_gripper_step=.2,
            max_eef_translation_step=.05, max_eef_rotation_step=.5,
            observation_count=3, has_depth=True, task_type="hammer_tap_red_cube",
            assess_grasp=True)
        self.assertIn("HAMMER PICKUP AND GENTLE TAP", hammer)
        self.assertIn("flat striking face", hammer)
        self.assertIn("one short, controlled downward tap", hammer)
        self.assertIn("multiple impacts in one action chunk", hammer)
        self.assertIn("handle sits deeper between the broad pads", hammer)
        self.assertIn("visible gap between the finger tips and tabletop", hammer)
        self.assertIn("slips or remains on the table", hammer)
        self.assertIn("Do not attempt the tap until the hammer is visibly held", hammer)
        self.assertIn("grasp_status", hammer)
        self.assertNotIn("MULTICOLOR CUP STACKING", hammer)

    def test_spoon_prompt_requires_firm_direct_grip_and_loaded_lift(self):
        spoon = direct_instructions(
            output_mode="abs_joint", action_chunk_steps=None, control_hz=30,
            max_joint_step=2, max_gripper_step=.2,
            max_eef_translation_step=.05, max_eef_rotation_step=.5,
            observation_count=3, has_depth=True, task_type="spoon_scoop_green_beans",
            assess_grasp=True)
        self.assertIn("PINK SPOON PICKUP AND GREEN-BEAN SCOOP", spoon)
        self.assertIn("Approach the spoon handle directly, not diagonally", spoon)
        self.assertIn("firm, secure opening", spoon)
        self.assertIn("not a force command", spoon)
        self.assertIn("move it clear of the blue bowl", spoon)
        self.assertIn("beans are still in the spoon", spoon)
        self.assertIn("grasp_status", spoon)

    def test_blue_cup_pour_prompt_requires_right_side_pour_and_upright_placement(self):
        pour = direct_instructions(
            output_mode="abs_joint", action_chunk_steps=None, control_hz=30,
            max_joint_step=2, max_gripper_step=.2,
            max_eef_translation_step=.05, max_eef_rotation_step=.5,
            observation_count=3, has_left_camera=True, has_depth=True,
            task_type="blue_cup_pour_white_bowl", assess_grasp=True)
        self.assertIn("EMPTY BLUE-CUP POUR INTO WHITE BOWL", pour)
        self.assertIn("gripper and its jaws nearly level with the tabletop", pour)
        self.assertIn("both finger pads at the same height", pour)
        self.assertIn("near-horizontal grasp pose", pour)
        self.assertIn("bowl's image-right side", pour)
        self.assertIn("not base_link +X", pour)
        self.assertIn("cup bottom center must be at a HIGHER vertical height", pour)
        self.assertIn("cup opening must face down into the bowl", pour)
        self.assertIn("A small wrist rotation alone is not completion", pour)
        self.assertIn("Re-observe near the rim", pour)
        self.assertIn("Do not release the cup into the bowl", pour)
        self.assertIn("rotate it upright again", pour)
        self.assertIn("bottom-to-mouth axis approximately vertical", pour)
        self.assertIn("cup base rests flat on the tabletop", pour)
        self.assertIn("there is no required placement position", pour)
        self.assertIn("Confirm the cup stays standing upright", pour)
        self.assertIn("The cup is empty", TASK_PROMPTS["blue_cup_pour_white_bowl"])
        self.assertIn("no water or visible flow is expected", TASK_PROMPTS["blue_cup_pour_white_bowl"])
        self.assertIn("grasp_status", pour)
        self.assertNotIn("green beans", pour)

    def test_switching_tasks_keeps_action_chunk_schema(self):
        measured = np.array([0.0] * 6 + [0.05])
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        completed = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({
                "action_reason": "Align the gripper.",
                "right_targets": [measured.tolist()]})}]}]}
        bodies = []
        for task_type in TASK_PROMPTS:
            direct = GPTDirectPolicy("unused", action_chunk_steps=1,
                                     gpt_can_stop=False, task_type=task_type)
            with patch.object(direct.transport, "request", return_value=completed) as request:
                direct.infer(image, image, measured, "pick")
            bodies.append(request.call_args.args[0])
        self.assertTrue(all(body["text"] == bodies[0]["text"] for body in bodies))
        self.assertNotEqual(bodies[0]["instructions"], bodies[1]["instructions"])

    def test_recent_observations_are_paired_and_bounded(self):
        measured = np.array([0.0] * 6 + [0.05])
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        direct = GPTDirectPolicy("unused", action_chunk_steps=1, observation_history=3)
        completed = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({"done": True,
                "stop_reason": "task_complete",
                "action_reason": "The object is inside the target.",
                "right_targets": [measured.tolist()]})}]}]}
        with patch.object(direct.transport, "request", return_value=completed) as requested:
            for value in range(4):
                direct.infer(image + value, image + value, measured, "pick")
        content = requested.call_args.args[0]["input"][0]["content"]
        metadata = json.loads(content[0]["text"])
        self.assertEqual(len(metadata["observations_oldest_to_newest"]), 3)
        self.assertEqual(len([part for part in content if part["type"] == "input_image"]), 6)

    def test_disabled_gpt_stop_removes_stop_fields_and_accepts_hold(self):
        measured = np.array([0.0] * 6 + [0.05])
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        direct = GPTDirectPolicy("unused", action_chunk_steps=1, gpt_can_stop=False)
        completed = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({
                "action_reason": "The next safe direction is unclear from this view.",
                "right_targets": [measured.tolist()]})}]}]}
        with patch.object(direct.transport, "request", return_value=completed) as requested:
            targets, done = direct.infer(image, image, measured, "pick")
        schema = requested.call_args.args[0]["text"]["format"]["schema"]
        self.assertEqual(set(schema["properties"]), {"action_reason", "right_targets"})
        self.assertEqual(schema["required"], ["action_reason", "right_targets"])
        self.assertNotIn("no_safe_step", requested.call_args.args[0]["instructions"])
        self.assertFalse(done)
        self.assertIsNone(direct.last_stop_reason)
        np.testing.assert_allclose(targets[0], measured)
        invalid = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({
                "done": True, "stop_reason": "no_safe_step",
                "action_reason": "Uncertain.", "right_targets": [measured.tolist()]})}]}]}
        with patch.object(direct.transport, "request", return_value=invalid):
            with self.assertRaisesRegex(ValueError, "Invalid GPT direct decision"):
                direct.infer(image, image, measured, "pick")

    def test_six_camera_images_are_ordered_in_each_observation(self):
        measured = np.array([0.0] * 6 + [0.05])
        views = [np.full((8, 8, 3), level, dtype=np.uint8)
                 for level in (10, 30, 60, 90, 120, 150)]
        direct = GPTDirectPolicy("unused", action_chunk_steps=1,
                                 gpt_can_stop=False, use_depth=True,
                                 observation_history=2)
        completed = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({"action_reason": "Hold for another view.",
                "fingertip_table_relation": "unknown",
                "right_targets": [measured.tolist()]})}]}]}
        with patch.object(direct.transport, "request", return_value=completed) as requested:
            for _ in range(2):
                direct.infer(views[0], views[2], measured, "pick", left=views[1],
                             front_depth=views[3], left_depth=views[4],
                             wrist_depth=views[5])
        body = requested.call_args.args[0]
        parts = body["input"][0]["content"]
        metadata = json.loads(parts[0]["text"])
        self.assertEqual(metadata["images_per_observation"],
                         ["front_rgb", "left_rgb", "right_rgb",
                          "front_depth", "left_depth", "right_depth"])
        self.assertEqual(metadata["piper_x_gripper"]["source"],
                         "piper_x_with_gripper_description.xacro")
        self.assertEqual(set(metadata["right_fingertips_base"]),
                         {"gripper_link1", "gripper_link2"})
        self.assertEqual(direct.last_table_relation, "unknown")
        image_parts = [part for part in parts if part["type"] == "input_image"]
        self.assertEqual(len(image_parts), 12)
        first_levels = []
        for part in image_parts[:6]:
            encoded = part["image_url"].split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                first_levels.append(image.getpixel((0, 0))[0])
        np.testing.assert_allclose(first_levels, [10, 30, 60, 90, 120, 150], atol=2)
        self.assertIn("not necessarily pixel-aligned", body["instructions"])
        with self.assertRaisesRegex(ValueError, "all three depth images"):
            direct.infer(views[0], views[2], measured, "pick", left=views[1],
                         front_depth=views[3], wrist_depth=views[5])

    def test_executed_close_requires_next_observation_to_assess_grasp(self):
        measured = np.array([0.0] * 6 + [0.06])
        closed = measured.copy()
        closed[6] = 0.0
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        direct = GPTDirectPolicy("unused", action_chunk_steps=1, gpt_can_stop=False,
                                 max_gripper_step=0.1)
        self.assertTrue(direct.record_executed_chunk(measured, [closed]))
        response_body = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({
                "action_reason": "Cube remains on the table; open before lowering.",
                "grasp_status": "missed_aligned", "right_targets": [measured.tolist()]})}]}]}
        with patch.object(direct.transport, "request", return_value=response_body) as requested:
            direct.infer(image, image, closed, "pick")
        body = requested.call_args.args[0]
        metadata = json.loads(body["input"][0]["content"][0]["text"])
        self.assertEqual(metadata["previous_grasp_attempt"]["aperture_hint"],
                         "nearly_closed_possible_miss")
        self.assertIn("grasp_status", body["text"]["format"]["schema"]["required"])
        self.assertIn("Aim for about 2 cm of extra descent", body["instructions"])
        self.assertEqual(direct.last_grasp_status, "missed_aligned")
        self.assertIsNone(direct.pending_grasp_attempt)

    def test_plug_hold_target_persists_after_grasp_confirmation_and_history_rollover(self):
        measured = np.array([0.0] * 6 + [0.06])
        closed = measured.copy()
        closed[6] = .022
        direct = GPTDirectPolicy("unused", action_chunk_steps=1, gpt_can_stop=False,
                                 max_gripper_step=.1, observation_history=1,
                                 task_type="plug_insert_rightmost_socket")
        direct.record_executed_chunk(measured, [closed])
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        measured[6] = .024
        for index in range(4):
            decision = {"action_reason": "Keep the executed closing target during transport.",
                        "right_targets": [closed.tolist()]}
            if index == 0:
                decision["grasp_status"] = "held"
            reply = {"status": "completed", "output": [{"type": "message", "content": [
                {"type": "output_text", "text": json.dumps(decision)}]}]}
            with patch.object(direct.transport, "request", return_value=reply) as request:
                targets, _ = direct.infer(image, image, measured, "insert plug")
            body = request.call_args.args[0]
            metadata = json.loads(body["input"][0]["content"][0]["text"])
            self.assertEqual(metadata["right_feedback"][6], .024)
            self.assertEqual(metadata["gripper_hold_target_m"], .022)
            self.assertEqual(metadata["last_executed_gripper_target_m"], .022)
            self.assertIsNone(direct.pending_grasp_attempt)
            self.assertIn("use gripper_hold_target_m", body["instructions"])
            self.assertIn("proximity is not support", body["instructions"])
            direct.record_executed_chunk(measured, targets)

    def test_preview_closing_does_not_create_an_executed_hold_target(self):
        measured = np.array([0.0] * 6 + [.06])
        closed = measured.copy()
        closed[6] = .022
        direct = GPTDirectPolicy("unused", action_chunk_steps=1, gpt_can_stop=False,
                                 max_gripper_step=.1,
                                 task_type="plug_insert_rightmost_socket")
        reply = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({
                "action_reason": "Preview a closing command.",
                "right_targets": [closed.tolist()]})}]}]}
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with patch.object(direct.transport, "request", return_value=reply) as request:
            direct.infer(image, image, measured, "insert plug")
            direct.infer(image, image, measured, "insert plug")
        for call in request.call_args_list:
            metadata = json.loads(call.args[0]["input"][0]["content"][0]["text"])
            self.assertIsNone(metadata["gripper_hold_target_m"])
            self.assertIsNone(metadata["last_executed_gripper_target_m"])

    def test_hold_target_tracks_tightening_release_and_regrasp_using_commands(self):
        measured = np.array([0.0] * 6 + [.06])
        target = measured.copy()
        direct = GPTDirectPolicy("unused", task_type="plug_insert_rightmost_socket")
        target[6] = .022
        direct.record_executed_chunk(measured, [target])
        measured[6] = .025  # The object prevents reaching the commanded opening.
        target[6] = .021
        direct.record_executed_chunk(measured, [target])
        self.assertEqual(direct.gripper_hold_target_m, .021)
        target[6] = .023  # Smaller than feedback, but wider than the last command.
        direct.record_executed_chunk(measured, [target])
        self.assertIsNone(direct.gripper_hold_target_m)
        self.assertEqual(direct.last_executed_gripper_target_m, .023)
        opened = target.copy()
        opened[6] = .06
        regrasped = target.copy()
        regrasped[6] = .02
        direct.record_executed_chunk(measured, [opened, regrasped])
        self.assertEqual(direct.gripper_hold_target_m, .02)
        direct.record_executed_chunk(measured, [opened])
        self.assertIsNone(direct.gripper_hold_target_m)

    def test_uncertain_grasp_is_reassessed_after_test_lift(self):
        measured = np.array([0.0] * 6 + [0.06])
        closed = measured.copy()
        closed[6] = 0.02
        direct = GPTDirectPolicy("unused", action_chunk_steps=1, gpt_can_stop=False,
                                 max_gripper_step=0.1)
        direct.record_executed_chunk(measured, [closed])
        response_body = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({
                "action_reason": "Need a small test lift.", "grasp_status": "uncertain",
                "right_targets": [closed.tolist()]})}]}]}
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with patch.object(direct.transport, "request", return_value=response_body):
            direct.infer(image, image, closed, "pick")
        self.assertIsNotNone(direct.pending_grasp_attempt)


if __name__ == "__main__":
    unittest.main()
