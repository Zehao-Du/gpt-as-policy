"""Offline shared-board geometry, validation and read-only ROS/CAN collection tests."""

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

from ..scripts import shared_board as calibration
from ..scripts.hand_eye import transform
from ..tools.dual import base_transform


class SharedBoardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rng = np.random.default_rng(417)
        self.x = transform(Rotation.from_euler("xyz", [.2, -.1, .3]).as_matrix(), [.01, -.07, .04])
        self.y = transform(Rotation.from_euler("xyz", [.6, -.2, 2.]).as_matrix(), [.3, -.4, .6])
        self.hand_path = self.root / "hand.json"
        self.hand_path.write_text(json.dumps({"arm": "left", "status": "candidate",
            "camera_frame_id": "left_optical", "T_flange_wrist": self.x.tolist(),
            "transform_convention": calibration.HAND_EYE_CONVENTION,
            "holdout_max_translation_m": .0173, "holdout_max_rotation_deg": 4.06}))
        self.hand = calibration.load_hand_eye(self.hand_path)
        self.fit, self.hold, self.output = [self.root / f"{n}.json" for n in ("fit", "hold", "result")]
        self.write_dataset(self.fit)
        self.write_dataset(self.hold)

    def write_dataset(self, path, *, offset=0., noise=0.):
        samples = []
        y = self.y.copy()
        y[0,3] += offset
        for _ in range(10):
            g = transform(Rotation.from_rotvec(self.rng.normal(0,.4,3)).as_matrix(), self.rng.normal(0,.2,3))
            # The board can move freely between captures; its mounting is never assumed.
            b = transform(Rotation.from_rotvec(self.rng.normal(0,.3,3)).as_matrix(), self.rng.normal(0,.2,3))
            w = np.linalg.inv(g @ self.x) @ b
            f = np.linalg.inv(y) @ b
            w[:3,3] += self.rng.normal(0,noise,3)
            samples.append({"T_base_link6": g.tolist(), "T_wrist_board": w.tolist(),
                            "T_front_board": f.tolist(), "board_axes_confirmed": True})
        path.write_text(json.dumps({"kind": calibration.KIND, "arm": "left",
            "board": json.loads(calibration.DEFAULT_BOARD.read_text()), "hand_eye": self.hand,
            "camera_frames": {"front": "front_optical", "wrist": "left_optical"},
            "topics": {"front_image_topic": "/camera_f/color/image_raw", "wrist_image_topic": "/camera_l/color/image_raw"},
            "samples": samples}))

    def solve(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return calibration.main(["solve", "--fit", str(self.fit), "--holdout", str(self.hold),
                                     "--output", str(self.output), *map(str,extra)])

    def test_recovers_front_to_base_with_independently_moved_board(self):
        self.assertEqual(self.solve(), 0)
        result = json.loads(self.output.read_text())
        np.testing.assert_allclose(result["T_left_base_camera"], self.y, atol=1e-9)
        np.testing.assert_allclose(result["T_camera_left_base"], np.linalg.inv(self.y), atol=1e-9)
        self.assertEqual(result["hand_eye"]["holdout_max_rotation_deg"], 4.06)
        self.assertLess(result["holdout_summary"]["max_translation_m"], 1e-9)

    def test_fit_only_does_not_require_or_claim_independent_validation(self):
        with contextlib.redirect_stdout(io.StringIO()):
            code = calibration.main(["solve","--fit",str(self.fit),"--output",str(self.output)])
        self.assertEqual(code,0)
        result = json.loads(self.output.read_text())
        np.testing.assert_allclose(result["T_left_base_camera"],self.y,atol=1e-9)
        self.assertEqual(result["status"],"candidate_fit_only")
        self.assertFalse(result["independent_validation"])
        self.assertIsNone(result["validation_passed"])
        self.assertIsNone(result["source_holdout"])
        self.assertIsNone(result["holdout_summary"])
        self.assertEqual(result["holdout_samples"],0)

    def test_fit_only_reports_large_residuals_without_blocking_solve(self):
        self.write_dataset(self.fit,noise=.03)
        with contextlib.redirect_stdout(io.StringIO()):
            code = calibration.main(["solve","--fit",str(self.fit),"--output",str(self.output)])
        self.assertEqual(code,0)
        result = json.loads(self.output.read_text())
        self.assertFalse(result["fit_within_thresholds"])
        self.assertIsNone(result["validation_passed"])

    def test_noise_passes_but_holdout_bias_is_not_recentered(self):
        self.write_dataset(self.fit,noise=.0003)
        self.write_dataset(self.hold,noise=.0003)
        self.assertEqual(self.solve(),0)
        self.output = self.root / "failed.json"
        self.write_dataset(self.hold,offset=.04)
        self.assertEqual(self.solve(),2)
        result = json.loads(self.output.read_text())
        self.assertFalse(result["validation_passed"])
        self.assertGreater(result["holdout_summary"]["max_translation_m"],.035)

    def test_duplicate_holdout_and_wrong_hand_eye_are_rejected(self):
        self.hold.write_text(self.fit.read_text())
        with self.assertRaisesRegex(ValueError,"share samples"):
            self.solve()
        self.write_dataset(self.hold)
        data = json.loads(self.hold.read_text())
        data["hand_eye"]["sha256"] = "another calibration"
        self.hold.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"hand_eye differ"):
            self.solve()

    def test_legacy_dataset_unconfirmed_axes_and_bad_transforms_rejected(self):
        data = json.loads(self.fit.read_text())
        data["kind"] = "aloha_left_front_eye_to_hand_samples_v1"
        self.fit.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"old board-on-flange"):
            self.solve()
        self.write_dataset(self.fit)
        data = json.loads(self.fit.read_text())
        data["samples"][0]["board_axes_confirmed"] = False
        self.fit.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"axes must be confirmed"):
            self.solve()
        data["samples"][0]["board_axes_confirmed"] = True
        data["samples"][0]["T_base_link6"][3][0] = 1.
        self.fit.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"rigid transform"):
            self.solve()

    def test_right_hand_eye_and_overwrite_rejected(self):
        data = json.loads(self.hand_path.read_text())
        data["arm"] = "right"
        self.hand_path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"left-wrist"):
            calibration.load_hand_eye(self.hand_path)
        self.output.write_text("existing")
        with self.assertRaises(FileExistsError):
            self.solve()
        self.assertEqual(self.output.read_text(),"existing")

    def test_runtime_composition_withholds_pose_when_validation_fails(self):
        right_camera = transform(Rotation.from_euler("xyz", [.2,.1,-.1]).as_matrix(),[.4,.2,.6])
        right = self.root / "right.json"
        right.write_text(json.dumps({"frame_convention": "p_base = T_base_camera @ p_camera; coordinates in meters",
            "fixed_cameras": {"head": {"T_base_camera": right_camera.tolist()}}}))
        args = ["--right-extrinsics",right,"--shared-camera-frame-id","front_optical"]
        self.assertEqual(self.solve(*args),0)
        pose = json.loads(self.output.read_text())["dual_arm"]["left_base_pose"]
        np.testing.assert_allclose(base_transform(pose),right_camera @ np.linalg.inv(self.y),atol=1e-9)
        self.write_dataset(self.hold,offset=.05)
        self.output = self.root / "failed.json"
        self.assertEqual(self.solve(*args),2)
        self.assertNotIn("left_base_pose",json.loads(self.output.read_text())["dual_arm"])

    def test_checkerboard_opposite_origin_flip(self):
        spec = json.loads(calibration.DEFAULT_BOARD.read_text())
        corners = np.arange(176,dtype=np.float32).reshape(88,1,2)
        flipped, swapped = calibration.reverse_board(np.eye(4),corners,spec)
        np.testing.assert_allclose(flipped[:3,3],[.15,.105,0])
        np.testing.assert_allclose(swapped[0],corners[-1])
        restored, order = calibration.reverse_board(flipped,swapped,spec)
        np.testing.assert_allclose(restored,np.eye(4),atol=1e-12)
        np.testing.assert_array_equal(order,corners)

    def test_preview_keeps_pose_and_avoids_dense_corner_grid(self):
        spec = json.loads(calibration.DEFAULT_BOARD.read_text())
        corners = np.stack(np.meshgrid(np.arange(11)*5+20,np.arange(8)*5+20),axis=-1).astype(np.float32).reshape(88,1,2)
        rgb = np.full((160,160,3),120,np.uint8)
        source = rgb.copy()
        detection = (self.x,88,.2,corners,None)
        with patch.object(cv2,"drawChessboardCorners") as grid, patch.object(cv2,"drawFrameAxes") as axes:
            pose,full,diagnostics = calibration.preview(rgb,None,spec,detection)
            zoom = calibration.zoom_preview(rgb,spec,detection,"FRONT")
        grid.assert_not_called()
        axes.assert_not_called()
        np.testing.assert_array_equal(rgb,source)
        np.testing.assert_allclose(pose,self.x)
        self.assertEqual(full.shape,rgb.shape)
        self.assertEqual(zoom.shape,(800,900,3))
        self.assertEqual(diagnostics["corners"],88)

    def fake_frames(self):
        result = {}
        for name,frame in (("front","front_optical"),("wrist","left_optical")):
            header = SimpleNamespace(frame_id=frame,stamp=SimpleNamespace(sec=1,nanosec=100_000_000))
            image = SimpleNamespace(header=header,encoding="rgb8",width=160,height=160,step=480,
                                    data=np.zeros((160,160,3),np.uint8).tobytes())
            info = SimpleNamespace(header=header,width=160,height=160,k=[100.,0.,80.,0.,100.,80.,0.,0.,1.],
                                   d=[0.]*5,distortion_model="plumb_bob")
            result[name] = image,0.
            result[name+"_info"] = info,0.
        return result

    def test_sync_stale_frames_and_wrong_wrist_are_rejected(self):
        before = SimpleNamespace(joints=np.zeros(6),joint_stamp=1.)
        after = SimpleNamespace(joints=np.zeros(6),joint_stamp=1.1)
        frames = self.fake_frames()
        calibration.validate_snapshot(frames,before,after,"left_optical",now=0.,max_skew=.15)
        with self.assertRaisesRegex(ValueError,"Stale"):
            calibration.validate_snapshot(frames,before,after,"left_optical",now=1.,max_skew=.15)
        frames["front"][0].header.stamp.sec = 2
        with self.assertRaisesRegex(ValueError,"timestamps"):
            calibration.validate_snapshot(frames,before,after,"left_optical",now=0.,max_skew=.15)
        frames["front"][0].header.stamp.sec = 1
        with self.assertRaisesRegex(ValueError,"hand-eye calibration"):
            calibration.validate_snapshot(frames,before,after,"wrong",now=0.,max_skew=.15)

    def test_collector_saves_paired_images_and_never_commands_robot(self):
        self.run_collector()

    def test_collector_requires_axes_confirmation_and_reverses_wrist(self):
        self.run_collector(confirmations=["", "r", "y", "q"],reversed_order=True)

    def test_collector_does_not_save_unconfirmed_pair(self):
        self.run_collector(confirmations=["", "n", "q"],accepted=False)

    def run_collector(self,confirmations=None,*,accepted=True,reversed_order=False):
        frames = self.fake_frames()
        topics = []
        class Node:
            def __init__(self,name):
                pass
            def create_subscription(self,kind,topic,callback,qos):
                topics.append(topic)
                key = ("front" if "/camera_f/" in topic else "wrist") + ("_info" if topic.endswith("camera_info") else "")
                callback(frames[key][0])
                return Mock()
            def destroy_node(self):
                pass
        modules = {"rclpy":Mock(),"rclpy.node":SimpleNamespace(Node=Node),
                   "rclpy.qos":SimpleNamespace(qos_profile_sensor_data=object()),
                   "sensor_msgs":Mock(),"sensor_msgs.msg":SimpleNamespace(CameraInfo=object,Image=object)}
        robot = Mock()
        robot.read_state.side_effect = [{"left":SimpleNamespace(joints=np.zeros(6),joint_stamp=t)} for t in (1.,1.1)]
        pose = np.eye(4)
        pose[2,3] = .5
        corners = np.stack(np.meshgrid(np.arange(11)*5+10,np.arange(8)*5+10),axis=-1).astype(np.float32).reshape(88,1,2)
        output = self.root / "capture.json"
        with patch.dict("sys.modules",modules), \
                patch("hybrid_rollout.aloha.tools.sdk_robot.PiperXRobot",return_value=robot) as factory, \
                patch.object(calibration.threading,"Thread"),patch.object(calibration.time,"sleep"), \
                patch.object(calibration.hand_eye,"check_sdk_model"), \
                patch.object(calibration.hand_eye,"board_pose",return_value=(pose,88,.2,corners,None)), \
                patch("builtins.input",side_effect=confirmations or ["","y","q"]), \
                contextlib.redirect_stdout(io.StringIO()):
            calibration.main(["collect","--hand-eye",str(self.hand_path),"--output",str(output)])
        factory.assert_called_once_with({"left":"can2"},execute_side="left")
        robot.arm.assert_not_called()
        robot.send_joint_targets.assert_not_called()
        robot.stop.assert_called_once()
        self.assertEqual(len(topics),4)
        self.assertEqual(output.exists(),accepted)
        if accepted:
            data = json.loads(output.read_text())
            self.assertEqual(data["samples"][0]["wrist_order_reversed"],reversed_order)
            for key in ("previews", "raw_images", "zoom_previews"):
                self.assertNotIn(key,data["samples"][0])
            review = cv2.imread(str(self.root / data["samples"][0]["review_preview"]))
            self.assertEqual(review.shape,(800,1800,3))
        self.assertEqual([p.name for p in self.root.glob("capture_*")], ["capture_001_review.png"])


if __name__ == "__main__":
    unittest.main()
