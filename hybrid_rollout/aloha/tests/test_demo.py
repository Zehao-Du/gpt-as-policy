"""Offline timing, passive decoding, and real video round-trip checks."""

from collections import deque
import io
import json
import math
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ..scripts.extract_demo import export_episode, read_lines, select_keyframes
from ..scripts.record_demo import (CAMERAS, DemoWriter, FEEDBACK_IDS, PassiveCAN,
                          camera_info_data, main, parse_args, raw_depth_image, synchronized_views)


def view(rgb, stamp, received, sequence):
    height, width = rgb.shape[:2]
    message = SimpleNamespace(encoding="rgb8", width=width, height=height,
        step=width * 3, data=rgb.tobytes(), header=SimpleNamespace(frame_id="test_rgb"))
    return {"message": message, "stamp_ns": stamp, "received_mono": received,
            "sequence": sequence}


def depth_view(values, stamp, received, sequence, *, bigendian=False, padding=0):
    height, width = values.shape
    raw = values.astype(">u2" if bigendian else "<u2").view(np.uint8).reshape(height, width * 2)
    raw = np.pad(raw, ((0, 0), (0, padding)), constant_values=123)
    message = SimpleNamespace(encoding="16UC1", width=width, height=height,
        step=width * 2 + padding, data=raw.tobytes(), is_bigendian=bigendian,
        header=SimpleNamespace(frame_id="test_depth"))
    return {"message": message, "stamp_ns": stamp, "received_mono": received,
            "sequence": sequence}


class DemoTests(unittest.TestCase):
    def test_depth_is_enabled_by_default_and_can_be_disabled(self):
        self.assertTrue(parse_args([]).use_depth)
        self.assertFalse(parse_args(["--no-use-depth"]).use_depth)

    def test_raw_depth_preserves_full_range_padding_and_byte_order(self):
        values = np.array([[0, 1, 255, 256], [1000, 65535, 45000, 17]], dtype=np.uint16)
        for bigendian in (False, True):
            for padding in (0, 4):
                message = depth_view(values, 1, 1, 1, bigendian=bigendian, padding=padding)["message"]
                decoded = raw_depth_image(message)
                self.assertEqual(decoded.dtype, np.uint16)
                np.testing.assert_array_equal(decoded, values)
        message.data = message.data[:-1]
        with self.assertRaises(ValueError):
            raw_depth_image(message)

    def test_sync_selects_nearest_timestamp_and_rejects_duplicates(self):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        buffers = {name: deque([view(image, 10**9, 10., 1)]) for name in CAMERAS}
        buffers["left"].append(view(image, 1_050_000_000, 10.03, 2))
        selected, reason = synchronized_views(buffers, {}, 10.05, max_age=.5, max_skew=.08)
        self.assertIsNone(reason)
        self.assertEqual(selected["left"]["sequence"], 1)
        selected, reason = synchronized_views(buffers, dict.fromkeys(CAMERAS, 1),
                                               10.05, max_age=.5, max_skew=.08)
        self.assertIsNone(selected)
        self.assertEqual(reason, "duplicate")

    def test_sync_rejects_stale_skew_and_invalid_timestamps(self):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        buffers = {name: deque([view(image, 10**9, 10., 1)]) for name in CAMERAS}
        self.assertEqual(synchronized_views(buffers, {}, 11., max_age=.5, max_skew=.08)[1], "stale")
        buffers["left"][0]["stamp_ns"] += 200_000_000
        self.assertEqual(synchronized_views(buffers, {}, 10., max_age=.5, max_skew=.08)[1], "skew")
        buffers["left"][0]["stamp_ns"] = 0
        self.assertEqual(synchronized_views(buffers, {}, 10., max_age=.5, max_skew=.08)[1], "invalid_stamp")

    def test_depth_stream_is_required_and_checked_for_skew(self):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        buffers = {name: deque([view(image, 10**9, 10., 1)]) for name in CAMERAS}
        for name in CAMERAS:
            buffers[name + "_depth"] = deque()
        self.assertEqual(synchronized_views(buffers, {}, 10., max_age=.5, max_skew=.08)[1], "missing")
        for name in CAMERAS:
            buffers[name + "_depth"].append(depth_view(np.zeros((48, 64), dtype=np.uint16),
                                                       10**9, 10., 1))
        selected, reason = synchronized_views(buffers, {}, 10., max_age=.5, max_skew=.08)
        self.assertIsNone(reason)
        self.assertEqual(len(selected), 6)
        buffers["right_depth"][0]["stamp_ns"] += 100_000_000
        self.assertEqual(synchronized_views(buffers, {}, 10., max_age=.5, max_skew=.08)[1], "skew")

    def test_raw_depth_and_calibration_roundtrip_through_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = DemoWriter(root / "episode", fps=15, topics={}, task="plug", note="test",
                can_interface=None, depth_topics={name: "test_depth" for name in CAMERAS}, depth_scale_m=.002)
            rgb = np.zeros((48, 64, 3), dtype=np.uint8)
            values = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64)
            values[0, :3] = [0, 1, 65535]
            try:
                writer.record_calibration("right", "depth_info", {"k": [500., 0., 320.]})
                writer.record_calibration("right", "depth_info", {"k": [500., 0., 320.]})
                self.assertEqual(len(writer.calibration["revisions"]), 1)
                views = {name: view(rgb, 10**9, writer.origin, 1) for name in CAMERAS}
                for name in CAMERAS:
                    views[name + "_depth"] = depth_view(values, 10**9, writer.origin, 1,
                                                         bigendian=True, padding=4)
                writer.append(views)
                writer.mark("aligned")
                writer.record_calibration("right", "depth_info", {"k": [501., 0., 320.]})
            finally:
                writer.close("completed", "success")
            manifest = export_episode(root / "episode", root / "keys", views=("right",))
            keyframe = manifest["keyframes"][0]
            self.assertEqual(keyframe["calibration_revision"], 0)
            self.assertEqual(set(keyframe["depth"]), {"right"})
            self.assertEqual(keyframe["depth"]["right"]["scale_m"], .002)
            self.assertGreater(keyframe["depth"]["right"]["valid_fraction"], .99)
            path = root / "keys" / keyframe["depth"]["right"]["path"]
            reloaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertEqual(reloaded.dtype, np.uint16)
            np.testing.assert_array_equal(reloaded, values)
            calibration = json.loads((root / "keys" / manifest["calibration_file"]).read_text())
            self.assertEqual(len(calibration["revisions"]), 2)
            self.assertEqual(calibration["revisions"][0]["cameras"]["right"]["depth_info"]["k"][0], 500.)
            metadata = json.loads((root / "episode" / "metadata.json").read_text())
            self.assertEqual(metadata["missing_calibration"]["right"], ["color_info", "depth_to_color"])

    def test_keyframe_selection_uses_real_time_not_video_fps(self):
        frames = [{"frame_index": 0, "t_s": 2.}, {"frame_index": 1, "t_s": 3.},
                  {"frame_index": 2, "t_s": 10.}]
        selected = select_keyframes(frames, [], times=[9.8, 3.1, 3.05])
        self.assertEqual([row[0]["frame_index"] for row in selected], [1, 2])
        self.assertEqual(len(selected[0][1]), 2)
        with self.assertRaises(ValueError):
            select_keyframes(frames, [], times=[20.])
        with self.assertRaises(ValueError):
            select_keyframes(frames, [])

    def test_marker_selection_merges_labels_and_retains_lag(self):
        frames = [{"frame_index": 0, "t_s": 1.}]
        markers = [{"frame_index": 0, "label": label, "marked_t_s": 1.1, "marker_lag_s": .1}
                   for label in ("pregrasp", "closed")]
        selected = select_keyframes(frames, markers)
        self.assertEqual(len(selected), 1)
        self.assertEqual([m["label"] for m in selected[0][1]], ["pregrasp", "closed"])
        self.assertEqual(selected[0][1][0]["marker_lag_s"], .1)

    def test_video_roundtrip_export_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = DemoWriter(root / "episode", fps=15, topics={}, task="plug", note="test",
                                can_interface=None)
            try:
                for index in range(4):
                    views = {}
                    for name, channel in zip(CAMERAS, range(3)):
                        image = np.zeros((48, 64, 3), dtype=np.uint8)
                        image[:, :, channel] = 50 + index * 50
                        views[name] = view(image, 10**9 + index * 10**8,
                                           writer.origin + index * .1, index)
                    writer.append(views)
                    if index in (0, 3):
                        writer.mark(f"stage_{index}")
            finally:
                writer.close("completed", "success")
            episode = root / "episode"
            frames = read_lines(episode / "frames.jsonl")
            self.assertEqual([f["frame_index"] for f in frames], list(range(4)))
            for name in CAMERAS:
                capture = cv2.VideoCapture(str(episode / (name + ".avi")))
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
                capture.release()
            manifest = export_episode(episode, root / "keys")
            self.assertEqual(manifest["episode_outcome"], "success")
            self.assertEqual([r["frame_index"] for r in manifest["keyframes"]], [0, 3])
            for frame in manifest["keyframes"]:
                for channel, name in enumerate(CAMERAS):
                    image = cv2.cvtColor(cv2.imread(str(root / "keys" / frame["images"][name])),
                                         cv2.COLOR_BGR2RGB)
                    self.assertAlmostEqual(float(image[:, :, channel].mean()),
                                           50 + frame["frame_index"] * 50, delta=5)
                self.assertEqual(frame["action_to_next"], "")
            with self.assertRaises(FileExistsError):
                export_episode(episode, root / "keys")
            with self.assertRaises(FileExistsError):
                DemoWriter(episode, fps=15, topics={}, task="plug", note="", can_interface=None)

    def test_export_refuses_active_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory) / "episode"
            writer = DemoWriter(episode, fps=15, topics={}, task="plug", note="", can_interface=None)
            try:
                with self.assertRaisesRegex(ValueError, "Stop the recorder"):
                    export_episode(episode, Path(directory) / "keys")
            finally:
                writer.close("interrupted", "unknown")
            meta = json.loads((episode / "metadata.json").read_text())
            self.assertEqual(meta["outcome"], "unknown")
            self.assertEqual(meta["capture_status"], "interrupted")

    def test_passive_can_units_freshness_and_angle_mode(self):
        listener = object.__new__(PassiveCAN)
        listener.lock = threading.Lock()
        listener.origin = 5.
        pairs = [(90000, -45000), (1000, -2000), (3000, -4000)]
        listener.groups = {key: (a.to_bytes(4, "big", signed=True) + b.to_bytes(4, "big", signed=True), 10.)
                           for key, (a, b) in zip(FEEDBACK_IDS[:3], pairs)}
        listener.groups[0x2A8] = ((22000).to_bytes(4, "big", signed=True) + bytes(4), 10.)
        state = listener.snapshot(10.1)
        self.assertEqual(state["status"], "ok")
        np.testing.assert_allclose(state["right_feedback"][:2], [math.pi/2, -math.pi/4])
        self.assertAlmostEqual(state["right_feedback"][6], .022)
        self.assertEqual(listener.snapshot(11.)["status"], "stale")
        listener.groups[0x2A8] = ((22000).to_bytes(4, "big", signed=True) + bytes(3) + b'\x01', 10.)
        state = listener.snapshot(10.1)
        self.assertIsNone(state["right_feedback"])
        self.assertEqual(state["status"], "unsupported_gripper_angle_mode")

    def test_passive_receiver_never_transmits(self):
        with patch("can.Bus") as factory:
            stream = io.StringIO()
            listener = PassiveCAN("test_can", stream, time.monotonic())
            frame = SimpleNamespace(arbitration_id=0x159, data=bytes(8), timestamp=time.time(),
                                    is_extended_id=False, is_error_frame=False, is_remote_frame=False)
            def receive(timeout):
                listener.stopping.set()
                return frame
            factory.return_value.recv.side_effect = receive
            listener.start()
            listener.thread.join(timeout=2)
            listener.close()
            self.assertIsNone(listener.error)
            factory.return_value.send.assert_not_called()
            factory.return_value.shutdown.assert_called_once()
            record = json.loads(stream.getvalue())
            self.assertEqual(record["kind"], "observed_command")

    def test_recording_main_with_synthetic_ros_messages(self):
        self._record_synthetic_ros(use_depth=False)

    def test_recording_main_with_synthetic_rgb_depth_and_camera_parameters(self):
        self._record_synthetic_ros(use_depth=True)

    def _record_synthetic_ros(self, *, use_depth):
        callbacks = []
        class FakeNode:
            destroyed = False
            def __init__(self, name):
                pass
            def create_subscription(self, kind, topic, callback, qos):
                callbacks.append((topic, callback))
                return callback
            def destroy_node(self):
                self.destroyed = True
        def spin_once(node, timeout_sec):
            image = np.full((48, 64, 3), 100, dtype=np.uint8)
            stamp = time.time_ns()
            for topic, callback in callbacks:
                if topic.endswith("camera_info"):
                    message = SimpleNamespace(header=SimpleNamespace(frame_id="test_optical"),
                        width=64, height=48, distortion_model="plumb_bob", d=[0.] * 5,
                        k=[100., 0., 32., 0., 100., 24., 0., 0., 1.],
                        r=np.eye(3).flatten().tolist(), p=[0.] * 12, binning_x=0, binning_y=0,
                        roi=SimpleNamespace(x_offset=0, y_offset=0, width=0, height=0, do_rectify=False))
                elif "/extrinsics/" in topic:
                    message = SimpleNamespace(rotation=np.eye(3).flatten().tolist(), translation=[.01, 0., 0.])
                elif "/depth/" in topic:
                    message = depth_view(np.full((48, 64), 1000, dtype=np.uint16), 1, 1, 1)["message"]
                else:
                    message = view(image, 1, 1, 1)["message"]
                if hasattr(message, "header"):
                    message.header.stamp = SimpleNamespace(sec=stamp // 10**9, nanosec=stamp % 10**9)
                callback(message)
            time.sleep(.002)
        ros = SimpleNamespace(init=lambda: None, ok=lambda: True,
                              spin_once=spin_once, shutdown=lambda: None)
        modules = {"rclpy": ros, "rclpy.node": SimpleNamespace(Node=FakeNode),
            "rclpy.executors": SimpleNamespace(ExternalShutdownException=type("Shutdown", (Exception,), {})),
            "rclpy.qos": SimpleNamespace(qos_profile_sensor_data=object(),
                QoSProfile=lambda **kwargs: object(), DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL=1),
                ReliabilityPolicy=SimpleNamespace(RELIABLE=1)),
            "sensor_msgs": SimpleNamespace(), "sensor_msgs.msg": SimpleNamespace(Image=object, CameraInfo=object),
            "realsense2_camera_msgs": SimpleNamespace(),
            "realsense2_camera_msgs.msg": SimpleNamespace(Extrinsics=object)}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "episode"
            with patch.dict("sys.modules", modules), patch(
                    "hybrid_rollout.aloha.scripts.record_demo.select.select", return_value=([], [], [])):
                argv = ["--output", str(output), "--duration", "0.12", "--fps", "30"]
                main(argv if use_depth else argv + ["--no-use-depth"])
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["capture_status"], "completed")
            self.assertEqual(metadata["outcome"], "unknown")
            self.assertGreaterEqual(metadata["frame_count"], 3)
            manifest = export_episode(output, Path(directory) / "keys", every=.1)
            self.assertTrue(manifest["keyframes"])
            self.assertEqual(metadata["use_depth"], use_depth)
            if use_depth:
                self.assertTrue(all(not value for value in metadata["missing_calibration"].values()))
                calibration = json.loads((output / "calibration.json").read_text())
                self.assertEqual(len(calibration["revisions"]), 9)
                info = calibration["revisions"][-1]["cameras"]["right"]
                self.assertEqual(info["depth_info"]["k"][0], 100.)
                self.assertEqual(info["depth_to_color"]["rotation_storage"], "column-major")
                self.assertEqual(set(manifest["keyframes"][0]["depth"]), set(CAMERAS))


if __name__ == "__main__":
    unittest.main()
