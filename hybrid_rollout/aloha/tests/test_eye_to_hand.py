"""Offline eye-to-hand geometry, holdout isolation and runtime composition checks."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..scripts import eye_to_hand as calibration
from ..scripts.hand_eye import transform
from ..tools.dual import base_transform


class EyeToHandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rng = np.random.default_rng(826)
        self.camera = transform(Rotation.from_euler("xyz", [.3, -.2, 2.4]).as_matrix(),
                                [.25, -.35, .65])
        self.mount = transform(Rotation.from_euler("xyz", [-.1, .2, .5]).as_matrix(),
                               [.01, -.02, .12])
        self.fit, self.hold, self.output = [self.root / f"{n}.json" for n in ("fit", "hold", "result")]
        self.write_dataset(self.fit)
        self.write_dataset(self.hold)

    def write_dataset(self, path, *, mount=None, single_axis=False, noise=0.):
        samples = []
        for i in range(14):
            rot = (Rotation.from_euler("z", .07*i) if single_axis else
                   Rotation.from_rotvec(self.rng.normal(0, .45, 3)))
            gripper = transform(rot.as_matrix(), self.rng.normal(0, .15, 3))
            board = np.linalg.inv(self.camera) @ gripper @ (self.mount if mount is None else mount)
            if noise:
                board[:3, 3] += self.rng.normal(0, noise, 3)
                board[:3, :3] = board[:3, :3] @ Rotation.from_rotvec(
                    self.rng.normal(0, noise, 3)).as_matrix()
            samples.append({"T_base_link6": gripper.tolist(),
                            "T_color_optical_board": board.tolist()})
        path.write_text(json.dumps({"kind": calibration.KIND, "setup": calibration.SETUP,
            "arm": "left", "mount_id": "fixture-1", "camera_frame_id": "camera_f_color_optical_frame",
            "image_topic": "/camera_f/color/image_raw", "info_topic": "/camera_f/color/camera_info",
            "board": json.loads(calibration.DEFAULT_BOARD.read_text()), "samples": samples}))

    def solve(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return calibration.main(["solve", "--fit", str(self.fit), "--holdout", str(self.hold),
                                     "--output", str(self.output), *map(str, extra)])

    def test_recovers_camera_and_mount_and_point_round_trip(self):
        self.assertEqual(self.solve(), 0)
        result = json.loads(self.output.read_text())
        np.testing.assert_allclose(result["T_left_base_camera"], self.camera, atol=1e-9)
        np.testing.assert_allclose(result["T_camera_left_base"], np.linalg.inv(self.camera), atol=1e-9)
        np.testing.assert_allclose(result["T_link6_board"], self.mount, atol=1e-9)
        self.assertLess(result["holdout_summary"]["max_translation_m"], 1e-9)
        point = np.array([.1, -.2, .3, 1.])
        np.testing.assert_allclose(np.array(result["T_left_base_camera"]) @
                                  np.array(result["T_camera_left_base"]) @ point, point, atol=1e-9)

    def test_noisy_samples_pass_and_do_not_refit_holdout(self):
        self.write_dataset(self.fit, noise=.0003)
        self.write_dataset(self.hold, noise=.0003)
        self.assertEqual(self.solve(), 0)
        result = json.loads(self.output.read_text())
        self.assertLess(np.linalg.norm(np.array(result["T_left_base_camera"])[:3, 3] -
                                       self.camera[:3, 3]), .003)
        self.output = self.root / "shifted.json"
        moved_mount = self.mount.copy()
        moved_mount[:3, 3] += [.04, 0, 0]
        self.write_dataset(self.hold, mount=moved_mount)
        self.assertEqual(self.solve(), 2)
        result = json.loads(self.output.read_text())
        self.assertFalse(result["validation_passed"])
        self.assertGreater(result["holdout_summary"]["max_translation_m"], .035)

    def test_rejects_one_axis_motion(self):
        self.write_dataset(self.fit, single_axis=True)
        with self.assertRaisesRegex(ValueError, "rotation diversity"):
            self.solve()
        self.assertFalse(self.output.exists())

    def test_rejects_copied_holdout_and_wrong_mount(self):
        self.hold.write_text(self.fit.read_text())
        with self.assertRaisesRegex(ValueError, "share samples"):
            self.solve()
        self.write_dataset(self.hold)
        data = json.loads(self.hold.read_text())
        data["mount_id"] = "remounted"
        self.hold.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "mount_id differ"):
            self.solve()

    def test_rejects_bad_transform_and_insufficient_samples(self):
        data = json.loads(self.fit.read_text())
        data["samples"][0]["T_base_link6"][0][0] = 4.
        self.fit.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "rigid transform"):
            self.solve()
        self.write_dataset(self.fit)
        data = json.loads(self.hold.read_text())
        data["samples"] = data["samples"][:5]
        self.hold.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "At least 6"):
            self.solve()

    def test_composes_existing_left_base_pose_without_changing_config(self):
        right_camera = transform(Rotation.from_euler("xyz", [.1, .2, -.3]).as_matrix(), [.2, .3, .5])
        path = self.root / "right.json"
        text = json.dumps({"frame_convention": "p_base = T_base_camera @ p_camera; coordinates in meters",
                           "status": "candidate", "fixed_cameras": {
                               "head": {"T_base_camera": right_camera.tolist()}}})
        path.write_text(text)
        options = ["--right-extrinsics", path,
                   "--shared-camera-frame-id", "camera_f_color_optical_frame"]
        self.assertEqual(self.solve(*options), 0)
        result = json.loads(self.output.read_text())["dual_arm"]
        expected = right_camera @ np.linalg.inv(self.camera)
        np.testing.assert_allclose(result["T_right_base_left_base"], expected, atol=1e-9)
        np.testing.assert_allclose(base_transform(result["left_base_pose"]), expected, atol=1e-9)
        self.assertEqual(path.read_text(), text)
        self.output = self.root / "failed.json"
        moved = self.mount.copy()
        moved[0, 3] += .05
        self.write_dataset(self.hold, mount=moved)
        self.assertEqual(self.solve(*options), 2)
        self.assertNotIn("left_base_pose", json.loads(self.output.read_text())["dual_arm"])

    def test_output_not_overwritten_and_shared_camera_required(self):
        self.output.write_text("existing")
        with self.assertRaises(FileExistsError):
            self.solve()
        self.assertEqual(self.output.read_text(), "existing")
        self.output = self.root / "other.json"
        with self.assertRaisesRegex(ValueError, "shared-camera-frame-id"):
            self.solve("--right-extrinsics", self.root / "unused.json")

    def test_collection_selects_left_can_and_fixed_mount_schema(self):
        with patch.object(calibration.hand_eye, "collect") as capture, contextlib.redirect_stdout(io.StringIO()):
            calibration.main(["collect", "--output", "new.json",
                              "--mount-id", "fixture-1"])
        args = capture.call_args.args[0]
        self.assertEqual(args.board, calibration.DEFAULT_BOARD)
        self.assertEqual(args.can_interface, "can2")
        self.assertEqual(args.image_topic, "/camera_f/color/image_raw")
        self.assertEqual(capture.call_args.kwargs["arm"], "left")
        self.assertEqual(capture.call_args.kwargs["dataset_kind"], calibration.KIND)

    def test_default_printed_board_matches_existing_checkerboard(self):
        spec, image = self.root / "board.json", self.root / "board.png"
        with contextlib.redirect_stdout(io.StringIO()):
            calibration.main(["make-board", "--spec", str(spec), "--image", str(image)])
        actual = json.loads(spec.read_text())
        self.assertEqual(actual, {"pattern": "checkerboard", "squares_x": 12,
                                  "squares_y": 9, "square_m": .015})
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        info = SimpleNamespace(width=width, height=height,
                               k=[2000., 0., width/2, 0., 2000., height/2, 0., 0., 1.], d=[0.]*5)
        _, count, rms, _, ids = calibration.hand_eye.board_pose(rgb, info, actual)
        self.assertEqual(count, 88)
        self.assertIsNone(ids)
        self.assertLess(rms, 1.5)

    def test_real_collection_path_reads_left_feedback_without_motion(self):
        self._collect_with_fake_devices(moving=False)

    def test_collection_rejects_arm_movement(self):
        self._collect_with_fake_devices(moving=True)

    def _collect_with_fake_devices(self, *, moving):
        """Run the shared capture loop, replacing only external devices and detector."""
        board = self.root / "board.json"
        board.write_text(json.dumps(json.loads(self.fit.read_text())["board"]))
        output = self.root / "capture.json"
        image = SimpleNamespace(header=SimpleNamespace(frame_id="camera_f_color_optical_frame",
                                                       stamp=SimpleNamespace(sec=1, nanosec=100_000_000)))
        info = SimpleNamespace(header=image.header, width=32, height=32,
                               k=[100., 0., 16., 0., 100., 16., 0., 0., 1.],
                               d=[0.]*5, distortion_model="plumb_bob")

        class Node:
            def __init__(self, name):
                pass

            def create_subscription(self, kind, topic, callback, qos):
                callback(info if topic.endswith("camera_info") else image)

            def destroy_node(self):
                pass

        fake_ros = Mock()
        modules = {"rclpy": fake_ros, "rclpy.node": SimpleNamespace(Node=Node),
                   "rclpy.qos": SimpleNamespace(qos_profile_sensor_data=object()),
                   "sensor_msgs": Mock(), "sensor_msgs.msg": SimpleNamespace(CameraInfo=object, Image=object)}
        robot = Mock()
        robot.read_state.side_effect = [
            {"left": SimpleNamespace(joints=np.zeros(6), joint_stamp=1.)},
            {"left": SimpleNamespace(joints=np.full(6, .01 if moving else 0.), joint_stamp=1.1)}]
        corners = np.zeros((88, 1, 2), np.float32)
        with patch.dict("sys.modules", modules), \
                patch("hybrid_rollout.aloha.tools.sdk_robot.PiperXRobot", return_value=robot) as factory, \
                patch.object(calibration.hand_eye.threading, "Thread"), \
                patch.object(calibration.hand_eye.time, "sleep"), \
                patch.object(calibration.hand_eye, "check_sdk_model"), \
                patch.object(calibration.hand_eye, "ros_rgb_image", return_value=np.zeros((32,32,3), np.uint8)), \
                patch.object(calibration.hand_eye, "board_pose", return_value=(np.eye(4), 88, .2, corners, None)), \
                patch("builtins.input", side_effect=["", "q"]), contextlib.redirect_stdout(io.StringIO()):
            calibration.main(["collect", "--board", str(board), "--output", str(output),
                              "--mount-id", "fixture-1"])
        factory.assert_called_once_with({"left": "can2"}, execute_side="left")
        robot.start.assert_called_once()
        robot.stop.assert_called_once()
        robot.arm.assert_not_called()
        robot.send_joint_targets.assert_not_called()
        if moving:
            self.assertFalse(output.exists())
        else:
            result = json.loads(output.read_text())
            self.assertEqual(result["kind"], calibration.KIND)
            self.assertEqual(result["samples"][0]["camera_info"]["k"], info.k)
            self.assertTrue((self.root / "capture_001.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
