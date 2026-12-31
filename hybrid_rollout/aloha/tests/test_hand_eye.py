"""Offline checks for left/right wrist hand-eye geometry and board detection."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..scripts.hand_eye import board_pose, board_spec, charuco_board, main, transform
from ..scripts import hand_eye
from ..tools.depth_geometry import CandidateClearanceEstimator


class HandEyeTests(unittest.TestCase):
    def test_checkerboard_with_12_by_9_squares_detects_11_by_8_corners(self):
        spec = {"pattern": "checkerboard", "squares_x": 12,
                "squares_y": 9, "square_m": .015}
        rows, cols = np.indices((9, 12))
        squares = np.repeat(np.repeat(((rows + cols) % 2 * 255).astype(np.uint8),
                                      80, axis=0), 80, axis=1)
        image = cv2.copyMakeBorder(squares, 80, 80, 80, 80,
                                    cv2.BORDER_CONSTANT, value=255)
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        height, width = image.shape
        info = SimpleNamespace(width=width, height=height,
                               k=[950., 0., width / 2, 0., 950., height / 2, 0., 0., 1.],
                               d=[0.] * 5)
        pose, count, rms, _, ids = board_pose(rgb, info, spec)
        self.assertEqual(count, 88)
        self.assertIsNone(ids)
        self.assertLess(rms, 1.5)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1., places=5)

    def test_printable_board_detects_with_known_camera_info(self):
        spec = {"squares_x": 7, "squares_y": 5, "square_m": .03,
                "marker_m": .022, "dictionary": "DICT_4X4_50"}
        image = charuco_board(spec).generateImage((1400, 1000))
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        info = SimpleNamespace(width=1400, height=1000,
                               k=[1000., 0., 700., 0., 1000., 500., 0., 0., 1.], d=[0.] * 5)
        pose, count, rms, _, _ = board_pose(rgb, info, charuco_board(spec))
        self.assertGreaterEqual(count, 8)
        self.assertLess(rms, 1.5)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1., places=5)

    def test_fit_and_repositioned_holdout_recover_transform(self):
        self.check_fit_and_holdout("right")

    def test_left_fit_and_repositioned_holdout_recover_transform(self):
        self.check_fit_and_holdout("left")

    def check_fit_and_holdout(self, arm):
        rng = np.random.default_rng(24)
        spec = {"squares_x": 7, "squares_y": 5, "square_m": .03,
                "marker_m": .022, "dictionary": "DICT_4X4_50"}
        flange_camera = transform(Rotation.from_euler("xyz", [.1, -.3, .2]).as_matrix(),
                                  [.02, -.07, .04])
        boards = [transform(Rotation.from_euler("xyz", [.15, .1, -.2]).as_matrix(),
                            [.35, .1, .02]),
                  transform(Rotation.from_euler("xyz", [-.1, .2, .3]).as_matrix(),
                            [.28, -.08, .03])]
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / name for name in ("fit.json", "holdout.json", "result.json")]
            for path, base_board in zip(paths[:2], boards):
                samples = []
                for _ in range(12):
                    base_flange = transform(
                        Rotation.from_rotvec(rng.normal(0, .4, 3)).as_matrix(),
                        rng.normal(0, .2, 3))
                    camera_board = np.linalg.inv(flange_camera) @ np.linalg.inv(base_flange) @ base_board
                    samples.append({"T_base_link6": base_flange.tolist(),
                                    "T_color_optical_board": camera_board.tolist()})
                path.write_text(json.dumps({"kind": f"aloha_{arm}_hand_eye_samples_v1",
                                            "board": spec, "camera_frame_id": f"{arm}_color_optical",
                                            "samples": samples}), encoding="utf-8")
            main(["solve", "--fit", str(paths[0]), "--holdout", str(paths[1]),
                  "--output", str(paths[2])])
            result = json.loads(paths[2].read_text(encoding="utf-8"))
            actual = np.asarray(result["T_flange_wrist"])
            self.assertLess(np.linalg.norm(actual[:3, 3] - flange_camera[:3, 3]), 1e-5)
            self.assertLess(Rotation.from_matrix(actual[:3, :3].T @ flange_camera[:3, :3]).magnitude(), 1e-5)
            self.assertLess(result["holdout_max_translation_m"], 1e-5)
            self.assertEqual(result["arm"], arm)
            np.testing.assert_allclose(result["T_wrist_flange"], np.linalg.inv(actual), atol=1e-9)
            # The same optical-frame label must not let left/right samples mix.
            wrong = json.loads(paths[1].read_text())
            wrong["kind"] = f"aloha_{'right' if arm == 'left' else 'left'}_hand_eye_samples_v1"
            paths[1].write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError, "different arms"):
                main(["solve", "--fit", str(paths[0]), "--holdout", str(paths[1]),
                      "--output", str(Path(temporary) / "mixed.json")])
            paths[1].write_text(paths[1].read_text().replace(wrong["kind"], f"aloha_{arm}_hand_eye_samples_v1"))
            with self.assertRaisesRegex(ValueError, "does not match"):
                main(["solve", "--arm", "left" if arm == "right" else "right",
                      "--fit", str(paths[0]), "--holdout", str(paths[1]),
                      "--output", str(Path(temporary) / "wrong_arm.json")])

    def test_wrist_collector_routes_each_arm_without_motion(self):
        image = SimpleNamespace(header=SimpleNamespace(frame_id="wrist_color_optical",
                stamp=SimpleNamespace(sec=1, nanosec=100_000_000)))
        info = SimpleNamespace(header=image.header, width=32, height=32,
                k=[100.,0.,16.,0.,100.,16.,0.,0.,1.], d=[0.]*5, distortion_model="plumb_bob")
        topics = []

        class Node:
            def __init__(self, name):
                pass

            def create_subscription(self, kind, topic, callback, qos):
                topics.append(topic)
                callback(info if topic.endswith("camera_info") else image)

            def destroy_node(self):
                pass

        modules = {"rclpy": Mock(), "rclpy.node": SimpleNamespace(Node=Node),
                   "rclpy.qos": SimpleNamespace(qos_profile_sensor_data=object()),
                   "sensor_msgs": Mock(), "sensor_msgs.msg": SimpleNamespace(CameraInfo=object, Image=object)}
        for arm, channel, letter in (("left", "can2", "l"), ("right", "can1", "r")):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as temporary:
                topics.clear()
                robot = Mock()
                robot.read_state.side_effect = [{arm: SimpleNamespace(joints=np.zeros(6), joint_stamp=stamp)}
                                                for stamp in (1., 1.1)]
                output = Path(temporary) / "samples.json"
                with patch.dict("sys.modules", modules), \
                        patch("hybrid_rollout.aloha.tools.sdk_robot.PiperXRobot", return_value=robot) as factory, \
                        patch.object(hand_eye.threading, "Thread"), patch.object(hand_eye.time, "sleep"), \
                        patch.object(hand_eye, "check_sdk_model") as model_check, \
                        patch.object(hand_eye, "ros_rgb_image", return_value=np.zeros((32,32,3), np.uint8)), \
                        patch.object(hand_eye, "board_pose", return_value=(np.eye(4), 88, .2,
                                     np.zeros((88,1,2), np.float32), None)), \
                        patch("builtins.input", side_effect=["", "q"]), contextlib.redirect_stdout(io.StringIO()):
                    # Omit --arm on right to verify legacy CLI defaults.
                    main(["collect", "--board", str(Path(hand_eye.__file__).with_name("board_spec.json")),
                          "--output", str(output), *(["--arm", "left"] if arm == "left" else [])])
                factory.assert_called_once_with({arm: channel}, execute_side=arm)
                robot.flange_pose.assert_called_once()
                self.assertEqual(robot.flange_pose.call_args.args[0], arm)
                model_check.assert_called_once()
                self.assertEqual(topics, [f"/camera_{letter}/color/image_raw", f"/camera_{letter}/color/camera_info"])
                robot.arm.assert_not_called()
                robot.send_joint_targets.assert_not_called()
                robot.stop.assert_called_once()
                data = json.loads(output.read_text())
                self.assertEqual(data["arm"], arm)
                self.assertEqual(data["kind"], f"aloha_{arm}_hand_eye_samples_v1")

    def test_right_clearance_rejects_left_calibration(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "left.json"
            path.write_text(json.dumps({"arm": "left"}))
            with self.assertRaisesRegex(ValueError, "right-arm calibration"):
                CandidateClearanceEstimator(wrist_path=path)


if __name__ == "__main__":
    unittest.main()
