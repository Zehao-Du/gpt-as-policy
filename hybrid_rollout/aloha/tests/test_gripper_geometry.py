"""Offline gripper geometry, camera projection and persistent worker integration."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from .. import run
from ..agentic.episode import run_episode
from ..agentic.gripper import project_grippers
from ..agentic.tools import SDKClient, SDKHost
from ..tools.dual import base_transform
from ..tools.gripper_geometry import BOX_EDGES, finger_geometry, fingertip_feedback
from ..tools.kinematics import forward
from ..tools.run_sdk import SDKController, parse_args
from hexashell.errors import Refused


class GripperGeometryTests(unittest.TestCase):
    def setUp(self):
        with patch("hybrid_rollout.aloha.tools.run_sdk.main", side_effect=parse_args):
            self.args = run.main(["--policy", "agentic", "--steps", "4"])
        self.robot = Mock()
        self.state = SimpleNamespace(joints=np.array([0., 1., -1., 0., .4, 0.]), width=.04)
        self.robot.read_state.return_value = {"right": self.state}
        self.node = Mock()
        self.image = np.zeros((240, 320, 3), np.uint8)
        self.node.snapshot.return_value = (self.image,) * 6
        self.controller = SDKController(self.robot, self.node, self.args)
        self.client = SDKClient(self.controller, None)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.args.ui_trace_dir = self.root
        self.args.codex_home = self.root
        (self.root / "config.toml").touch()

    def host(self):
        return SDKHost(self.client, "test", log=Mock(), attach=Mock(), record_state=Mock())

    def calibrated_camera(self, *, coefficients=(), model="plumb_bob"):
        tcp, _ = self.client.pose(self.state.joints)
        front = np.diag([1., -1., -1., 1.])
        front[:3, 3] = tcp + [0, 0, .5]
        p, r = forward(self.state.joints)
        flange = np.eye(4)
        flange[:3, :3], flange[:3, 3] = r.as_matrix(), p
        self.client.estimator = SimpleNamespace(front=front,
                                                right_wrist=np.linalg.inv(flange) @ front)
        info = SimpleNamespace(width=320, height=240, k=[250,0,160,0,260,120,0,0,1],
                               distortion_model=model, d=list(coefficients))

        def snapshot(*, geometry):
            geometry.update(front_rgb_info=info, right_rgb_info=info)
            return (self.image,) * 6

        self.node.snapshot.side_effect = snapshot
        return front, info

    def dual(self):
        self.controller.dual = object()  # Only the read-only connected-arms flag is used.
        self.args.left_base_pose = None
        self.client = SDKClient(self.controller, None)
        self.left = SimpleNamespace(joints=self.state.joints + [.1, 0, 0, 0, 0, 0], width=.06)
        self.robot.read_state.return_value = {"right": self.state, "left": self.left}

    def test_finger_motion_matches_opening_and_feedback(self):
        q = self.state.joints
        opened, closed = finger_geometry(q, .06), finger_geometry(q, .02)
        old = fingertip_feedback(q, .06)
        self.assertEqual(len(BOX_EDGES), 12)
        for name, finger in opened.items():
            np.testing.assert_allclose(finger["tip_center_xyz_m"], old[name]["tip_center_base_xyz_m"])
            self.assertAlmostEqual(finger["lowest_surface_xyz_m"][2], old[name]["lowest_surface_base_z_m"])
            np.testing.assert_allclose(np.array(closed[name]["tip_center_xyz_m"]) - finger["tip_center_xyz_m"],
                                       np.array(finger["closing_direction_xyz"]) * .02, atol=1e-12)
            corners = np.array(finger["bounds_corners_xyz_m"])
            lengths = sorted(np.linalg.norm(corners[b] - corners[a]) for a,b in BOX_EDGES)
            np.testing.assert_allclose(lengths, sorted([.056, .0765, .0265] * 4), atol=1e-8)

    def test_tip_slice_is_at_the_forward_end_in_link6(self):
        # The packaged finger reaches 4.5 + 138 mm along link6 +Z.
        q = self.state.joints
        p, r = forward(q)
        for width in (0., .05, .1):
            for name, finger in finger_geometry(q, width).items():
                with self.subTest(width=width, finger=name):
                    outline = np.array(finger["tip_outline_xyz_m"])
                    self.assertGreaterEqual(len(outline), 3)
                    points = np.vstack((finger["tip_center_xyz_m"], outline))
                    z = r.inv().apply(points - p)[:, 2]
                    self.assertTrue(np.all(z >= .1415 - 1e-8), z)
                    self.assertAlmostEqual(z.max(), .1425, places=7)

    def test_motion_tcp_defaults_to_fingertip_midpoint(self):
        q = self.state.joints
        tcp, _ = self.client.pose(q)
        for width in (0., .05, .1):
            tips = finger_geometry(q, width)
            midpoint = np.mean([f["tip_center_xyz_m"] for f in tips.values()], axis=0)
            np.testing.assert_allclose(tcp, midpoint, atol=1e-8, rtol=0)

    def test_motion_tcp_override_mm(self):
        self.args.tcp_offset_z_mm = 66
        client = SDKClient(self.controller, None)
        np.testing.assert_allclose(client.model()["tcp_offset_mm"], [0, 0, 66])

    def test_data_only_needs_one_feedback_read_and_no_camera(self):
        host = self.host()
        self.node.snapshot.reset_mock()
        self.node.snapshot.side_effect = RuntimeError("RGB is offline")
        self.robot.read_state.reset_mock()
        g = host.dispatch("gripper_geometry", ("both",), {})
        self.assertEqual(list(g["arms"]), ["right"])
        self.assertEqual(g["arms"]["right"]["frame"], "right_base_link")
        self.assertFalse(g["hardware_synchronized"])
        self.assertFalse(g["model"]["contact_pads_calibrated"])
        self.assertEqual(g["views"], {})
        self.assertEqual(g["images_attached"], 0)
        self.robot.read_state.assert_called_once()
        self.node.snapshot.assert_not_called()
        self.robot.arm.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()
        json.dumps(g, allow_nan=False)

    def test_dual_frames_transform_points_and_directions(self):
        self.dual()
        local = self.host().gripper_geometry("both")["arms"]
        self.assertEqual(local["left"]["frame"], "left_base_link")
        transform = base_transform([.2, .6, .03, 15, -25, 70])
        self.client.left_base = transform
        shared = self.host().gripper_geometry("both")["arms"]
        self.assertEqual(shared["left"]["frame"], "right_base_link")
        self.assertEqual(shared["right"], local["right"])
        for key in ("tcp_xyz_m", "approach_direction_xyz", "closing_axis_xyz"):
            expected = transform[:3,:3] @ local["left"][key]
            if key == "tcp_xyz_m":
                expected += transform[:3,3]
            np.testing.assert_allclose(shared["left"][key], expected)
        for name, finger in local["left"]["fingers"].items():
            for key in ("tip_center_xyz_m", "bounds_corners_xyz_m", "tip_outline_xyz_m"):
                expected = np.asarray(finger[key]) @ transform[:3,:3].T + transform[:3,3]
                np.testing.assert_allclose(shared["left"]["fingers"][name][key], expected)

    def test_same_snapshot_projects_tcp_and_attaches_one_combined_image(self):
        self.calibrated_camera()
        host = self.host()
        self.robot.read_state.reset_mock()
        self.node.snapshot.reset_mock()
        self.state.width = .065
        g = host.gripper_geometry("right", cams=["head", "right_wrist"], render=True)
        self.robot.read_state.assert_called_once()
        self.node.snapshot.assert_called_once()
        self.assertEqual(g["arms"]["right"]["opening_measured_m"], .065)
        self.assertEqual(g["arms"]["right"]["opening_model_m"], .065)
        self.assertEqual(g["images_attached"], 1)
        for cam in ("head", "right_wrist"):
            view = g["views"][cam]
            self.assertEqual(view["status"], "available")
            self.assertEqual(view["frame_id"], host.observations[cam].view.frame_id)
            np.testing.assert_allclose(view["arms"]["right"]["tcp_uv"], [160,120], atol=1e-9)
        host.attach.assert_called_once()
        attached = host.attach.call_args.args
        self.assertEqual(attached[1].shape[:2], (240, 646))  # Two images and the existing 6px gap.
        self.assertGreater(np.count_nonzero(attached[1]), 0)
        self.assertIn(g["sample_id"], attached[2])
        self.assertFalse(self.image.any())
        self.robot.send_joint_targets.assert_not_called()

    def test_crop_changes_image_size_not_returned_pixel_coordinates(self):
        self.calibrated_camera()
        host = self.host()
        normal = host.gripper_geometry(cams="head")
        self.assertEqual(normal["images_attached"], 0)
        enlarged = host.gripper_geometry(cams="head", render=True, crop=(80,60,240,180), zoom=2)
        self.assertEqual(enlarged["views"]["head"]["arms"], normal["views"]["head"]["arms"])
        self.assertEqual(host.attach.call_args.args[1].shape, (240,320,3))

    def test_missing_calibration_preserves_geometry_and_skips_images(self):
        host = self.host()
        g = host.gripper_geometry(render=True)
        self.assertIn("gripper_link1", g["arms"]["right"]["fingers"])
        self.assertEqual(g["views"]["head"]["status"], "unavailable")
        self.assertTrue(g["views"]["head"]["warnings"])
        host.attach.assert_not_called()

    def test_one_unavailable_camera_does_not_discard_other_projection(self):
        self.calibrated_camera()
        g = self.host().gripper_geometry(cams=["head", "left_wrist"], render=True)
        self.assertEqual(g["views"]["head"]["status"], "available")
        self.assertEqual(g["views"]["left_wrist"]["status"], "unavailable")
        self.assertEqual(g["images_attached"], 1)

    def test_uncalibrated_left_base_is_never_projected_as_world(self):
        self.dual()
        self.calibrated_camera()
        g = self.host().gripper_geometry("both", cams="head")
        self.assertEqual(g["arms"]["left"]["frame"], "left_base_link")
        self.assertEqual(set(g["views"]["head"]["arms"]), {"right"})
        self.assertIn("left: no base transform", g["views"]["head"]["warnings"][0])
        self.client.left_base = np.eye(4)
        g = self.host().gripper_geometry("left", cams="head")
        self.assertEqual(set(g["views"]["head"]["arms"]), {"left"})

    def test_rgb_distortion_matches_independent_opencv_projection(self):
        distortion = [.3, -.05, .002, -.001, 0]
        front, info = self.calibrated_camera(coefficients=distortion)
        host = self.host()
        g = host.gripper_geometry(cams="head")
        point = np.array(g["arms"]["right"]["fingers"]["gripper_link1"]["tip_center_xyz_m"])
        local = front[:3,:3].T @ (point - front[:3,3])
        expected = cv2.projectPoints(local.reshape(1,3), np.zeros(3), np.zeros(3),
                                     np.array(info.k, float).reshape(3,3), np.array(distortion))[0].reshape(2)
        actual = g["views"]["head"]["arms"]["right"]["fingers"]["gripper_link1"]["tip_center_uv"]
        np.testing.assert_allclose(actual, expected)
        self.assertEqual(g["views"]["head"]["projection_model"], "plumb_bob")
        info.distortion_model = "unknown_model"
        g = host.gripper_geometry(render=True)
        self.assertEqual(g["views"]["head"]["status"], "unavailable")
        self.assertIn("Unsupported", g["views"]["head"]["warnings"][0])
        self.assertEqual(g["images_attached"], 0)

    def test_points_behind_or_outside_camera_are_not_drawn_as_visible(self):
        self.calibrated_camera()
        host = self.host()
        g = host.gripper_geometry(cams="head")
        view = host.observations["head"].view
        geometry = g["arms"]
        geometry["right"]["tcp_xyz_m"] = (view.camera.position - view.camera.axis).tolist()
        projection = project_grippers(view, geometry)
        self.assertIsNone(projection["arms"]["right"]["tcp_uv"])
        geometry["right"]["tcp_xyz_m"] = (view.camera.position + view.camera.axis + [10,0,0]).tolist()
        projection = project_grippers(view, geometry)
        self.assertIsNone(projection["arms"]["right"]["tcp_uv"])

    def test_invalid_requests_do_not_read_or_command_hardware(self):
        host = self.host()
        self.robot.read_state.reset_mock()
        self.node.snapshot.reset_mock()
        for args in (dict(arm="left"), dict(arm="other"), dict(cams=4), dict(render=1),
                     dict(render=True, cams=[]), dict(crop=(0,0,10,10)),
                     dict(render=True, cams="all", crop=(0,0,10,10)), dict(zoom=2)):
            with self.subTest(args=args), self.assertRaises(Refused):
                host.gripper_geometry(**args)
        self.robot.read_state.assert_not_called()
        self.node.snapshot.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()

    def test_tool_crosses_persistent_worker_and_keeps_results(self):
        self.calibrated_camera()
        script = self.root / "inspect.py"
        script.write_text("""help(robot.gripper_geometry)
g = robot.gripper_geometry('both')
assert g['arms']['right']['frame'] == 'right_base_link'
assert len(g['arms']['right']['fingers']) == 2
assert g['images_attached'] == 0
print('geometry query passed')
# %%
assert g['arms']['right']['opening_measured_m'] == .04
g = robot.gripper_geometry('right', cams='head', render=True)
assert g['images_attached'] == 1
assert g['views']['head']['status'] == 'available'
print('overlay query passed')
""")
        self.args.script = str(script)
        episode = run_episode(self.controller, self.client.estimator)
        cells = [json.loads(s) for s in (episode.rec.dir / "cells.jsonl").read_text().splitlines()]
        self.assertEqual(len(cells), 2)
        self.assertTrue(all(not cell["error"] for cell in cells), cells)
        self.assertIn("geometry query passed", cells[0]["output"])
        self.assertIn("overlay query passed", cells[1]["output"])
        self.robot.arm.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()


if __name__ == "__main__":
    unittest.main()
