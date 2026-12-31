"""Record three RGB/depth views and optional passive CAN feedback for a demonstration."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import select
import sys
import threading
import time

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "hybrid_rollout.aloha.scripts"

from ..tools.images import ros_rgb_image


CAMERAS = ("front", "left", "right")
DEFAULT_TOPICS = dict(zip(CAMERAS, (
    "/camera_f/color/image_raw", "/camera_l/color/image_raw", "/camera_r/color/image_raw")))
DEFAULT_DEPTH_TOPICS = dict(zip(CAMERAS, (
    "/camera_f/depth/image_rect_raw", "/camera_l/depth/image_rect_raw", "/camera_r/depth/image_rect_raw")))
FEEDBACK_IDS = (0x2A5, 0x2A6, 0x2A7, 0x2A8)
COMMAND_IDS = (0x155, 0x156, 0x157, 0x159)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def write_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def raw_depth_image(message):
    """Decode 16UC1 with row padding and endianness; preserve every value, including zero."""
    if message.encoding != "16UC1":
        raise ValueError(f"Unsupported depth encoding: {message.encoding}")
    if (message.width < 1 or message.height < 1 or message.step < message.width * 2 or
            len(message.data) != message.height * message.step):
        raise ValueError("Invalid depth dimensions or byte count")
    raw = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    dtype = ">u2" if message.is_bigendian else "<u2"
    return np.frombuffer(raw[:, :message.width * 2].tobytes(), dtype=dtype).reshape(
        message.height, message.width).astype(np.uint16, copy=False)


def camera_info_data(message):
    return {"frame_id": message.header.frame_id, "width": message.width, "height": message.height,
            "distortion_model": message.distortion_model, "d": list(message.d),
            "k": list(message.k), "r": list(message.r), "p": list(message.p),
            "binning_x": message.binning_x, "binning_y": message.binning_y,
            "roi": {key: getattr(message.roi, key) for key in (
                "x_offset", "y_offset", "height", "width", "do_rectify")}}


def synchronized_views(buffers, previous, now, *, max_age, max_skew):
    """Pair the newest front RGB with nearest timestamps in every required image stream."""
    if any(not items for items in buffers.values()):
        return None, "missing"
    front = buffers["front"][-1]
    chosen = {"front": front}
    for name in buffers:
        if name == "front":
            continue
        chosen[name] = min(buffers[name], key=lambda item: abs(item["stamp_ns"] - front["stamp_ns"]))
    if any(item["stamp_ns"] <= 0 for item in chosen.values()):
        return None, "invalid_stamp"
    if any(now - item["received_mono"] > max_age for item in chosen.values()):
        return None, "stale"
    if any(item["sequence"] <= previous.get(name, -1) for name, item in chosen.items()):
        return None, "duplicate"
    stamps = [item["stamp_ns"] for item in chosen.values()]
    if (max(stamps) - min(stamps)) / 1e9 > max_skew:
        return None, "skew"
    return chosen, None


class PassiveCAN:
    """Receive only: no SDK session, configuration queries, enable, or send calls."""

    def __init__(self, channel, stream, origin):
        import can
        self.bus = can.Bus(interface="socketcan", channel=channel,
                           receive_own_messages=False,
                           can_filters=[{"can_id": value, "can_mask": 0x7FF,
                                         "extended": False}
                                        for value in FEEDBACK_IDS + COMMAND_IDS])
        self.stream = stream
        self.origin = origin
        self.groups = {}
        self.lock = threading.Lock()
        self.error = None
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        try:
            while not self.stopping.is_set():
                message = self.bus.recv(timeout=0.1)
                if message is None:
                    continue
                if message.is_extended_id or message.is_error_frame or message.is_remote_frame:
                    continue
                can_id, data = message.arbitration_id, bytes(message.data)
                if can_id not in FEEDBACK_IDS + COMMAND_IDS or len(data) != 8:
                    continue
                now = time.monotonic()
                write_line(self.stream, {"t_s": now - self.origin,
                    "bus_timestamp_unix_s": message.timestamp, "can_id": hex(can_id),
                    "kind": "feedback" if can_id in FEEDBACK_IDS else "observed_command",
                    "data_hex": data.hex()})
                if can_id in FEEDBACK_IDS:
                    with self.lock:
                        self.groups[can_id] = (data, now)
        except Exception as exc:
            self.error = exc

    def snapshot(self, now, *, max_age=0.25, max_skew=0.045):
        with self.lock:
            groups = self.groups.copy()
        if not all(key in groups for key in FEEDBACK_IDS):
            return {"status": "missing", "right_feedback": None}
        stamps = [groups[key][1] for key in FEEDBACK_IDS]
        if max(now - stamp for stamp in stamps) > max_age or min(stamps) > now:
            return {"status": "stale", "right_feedback": None}
        if max(stamps) - min(stamps) > max_skew:
            return {"status": "unsynchronized", "right_feedback": None}
        # Same wire units and byte order as the vendored Piper/AGX gripper codecs.
        joints = [int.from_bytes(groups[key][0][offset:offset + 4], "big", signed=True)
                  * 0.001 * math.pi / 180
                  for key in FEEDBACK_IDS[:3] for offset in (0, 4)]
        gripper = groups[0x2A8][0]
        if gripper[7] == 1:
            return {"status": "unsupported_gripper_angle_mode", "right_feedback": None}
        width = int.from_bytes(gripper[:4], "big", signed=True) * 1e-6
        if not -0.005 <= width <= 0.105:
            return {"status": "invalid_gripper_width", "right_feedback": None}
        return {"status": "ok", "right_feedback": joints + [float(np.clip(width, 0, .1))],
                "raw_gripper_width_m": width,
                "feedback_received_t_s": {hex(key): groups[key][1] - self.origin
                                           for key in FEEDBACK_IDS}}

    def close(self):
        self.stopping.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=2)
        self.bus.shutdown()


class DemoWriter:
    def __init__(self, directory, *, fps, topics, task, note, can_interface,
                 depth_topics=None, depth_scale_m=0.001, calibration_topics=None):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=False)
        self.origin = time.monotonic()
        self.fps = fps
        self.count = 0
        self.writers = {}
        self.sizes = {}
        self.last_record = None
        self.skips = Counter()
        self.feedback_counts = Counter()
        self.depth_topics = depth_topics or {}
        self.depth_scale_m = depth_scale_m
        self.depth_sizes = {}
        self.calibration = {"format": "aloha_demo_calibration_v1", "revisions": []}
        self.camera_parameters = {name: {} for name in CAMERAS}
        for name in self.depth_topics:
            (directory / "depth" / name).mkdir(parents=True)
        if self.depth_topics:
            write_json(directory / "calibration.json", self.calibration)
        self.frames = (directory / "frames.jsonl").open("w", encoding="utf-8", buffering=1)
        self.markers = (directory / "markers.jsonl").open("w", encoding="utf-8", buffering=1)
        self.metadata = {"format": "aloha_demo_v1", "created_at": datetime.now(timezone.utc).isoformat(),
            "origin_unix_ns": time.time_ns(), "task_type": task, "note": note,
            "capture_status": "recording", "outcome": "unknown", "fps": fps,
            "videos": {name: name + ".avi" for name in CAMERAS}, "codec": "MJPG",
            "camera_topics": topics, "can_interface": can_interface,
            "use_depth": bool(self.depth_topics), "depth_topics": self.depth_topics,
            "depth_storage": "lossless uint16 PNG; original depth counts; zero remains invalid",
            "depth_scale_m": depth_scale_m if self.depth_topics else None,
            "depth_scale_source": "CLI assumption; verify against the camera driver",
            "calibration_topics": calibration_topics or {},
            "state_units": "six joints in radians; gripper opening in metres",
            "alignment": "software pairing by ROS header stamp; not hardware synchronization",
            "timing": "t_s is monotonic seconds since session creation; frame_index is video position",
            "commands": "raw observed CAN frames only; not proof of execution or successful grasp"}
        write_json(directory / "metadata.json", self.metadata)

    def record_calibration(self, camera, key, data):
        # CameraInfo arrives every frame. Save only real parameter changes, not its changing stamp.
        if self.camera_parameters[camera].get(key) == data:
            return
        self.camera_parameters[camera][key] = data
        self.calibration["revisions"].append({"revision": len(self.calibration["revisions"]),
            "received_t_s": time.monotonic() - self.origin,
            "cameras": json.loads(json.dumps(self.camera_parameters))})
        write_json(self.directory / "calibration.json", self.calibration)

    def append(self, views, right_state=None):
        # Decode all views before writing any camera, keeping video indices paired.
        images = {name: ros_rgb_image(views[name]["message"]) for name in CAMERAS}
        depths = {name: raw_depth_image(views[name + "_depth"]["message"])
                  for name in self.depth_topics}
        for name, image in depths.items():
            size = (image.shape[1], image.shape[0])
            if name in self.depth_sizes and self.depth_sizes[name] != size:
                raise ValueError(f"{name} depth resolution changed during recording")
            self.depth_sizes[name] = size
        depth_records = {}
        for name, image in depths.items():
            relative = f"depth/{name}/{self.count:06d}.png"
            if not cv2.imwrite(str(self.directory / relative), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Cannot write raw depth {relative}")
            depth_records[name] = {"path": relative, "encoding": "16UC1",
                "scale_m": self.depth_scale_m, "invalid_value": 0,
                "valid_fraction": float(np.count_nonzero(image) / image.size)}
        for name, image in images.items():
            size = (image.shape[1], image.shape[0])
            if name in self.sizes and self.sizes[name] != size:
                raise ValueError(f"{name} camera resolution changed during recording")
            if name not in self.writers:
                writer = cv2.VideoWriter(str(self.directory / (name + ".avi")),
                                         cv2.VideoWriter_fourcc(*"MJPG"), self.fps, size)
                if not writer.isOpened():
                    writer.release()
                    raise RuntimeError(f"Cannot open MJPG video writer for {name}")
                self.writers[name], self.sizes[name] = writer, size
        for name, image in images.items():
            self.writers[name].write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        front = views["front"]
        stamps = [item["stamp_ns"] for item in views.values()]
        record = {"frame_index": self.count,
            "t_s": front["received_mono"] - self.origin,
            "written_t_s": time.monotonic() - self.origin,
            "source_skew_s": (max(stamps) - min(stamps)) / 1e9,
            "cameras": {name: {"stamp_ns": item["stamp_ns"],
                "received_t_s": item["received_mono"] - self.origin,
                "frame_id": item["message"].header.frame_id,
                "sequence": item["sequence"]} for name, item in views.items()},
            "right_state": right_state,
            "depth": depth_records,
            "calibration_revision": len(self.calibration["revisions"]) - 1
                                    if self.calibration["revisions"] else None}
        write_line(self.frames, record)
        if right_state is not None:
            self.feedback_counts[right_state["status"]] += 1
        self.last_record = record
        self.count += 1

    def mark(self, label):
        if self.last_record is None:
            print("尚未保存图像，暂时不能标记。", flush=True)
            return
        now = time.monotonic() - self.origin
        write_line(self.markers, {"label": label, "marked_t_s": now,
            "frame_index": self.last_record["frame_index"],
            "t_s": self.last_record["t_s"], "marker_lag_s": now - self.last_record["t_s"]})
        print(f"已标记 #{self.last_record['frame_index']}: {label}", flush=True)

    def close(self, status, outcome, error=None):
        for writer in self.writers.values():
            writer.release()
        self.frames.close()
        self.markers.close()
        self.metadata.update(capture_status=status, outcome=outcome, error=error,
            frame_count=self.count, duration_s=time.monotonic() - self.origin,
            image_sizes=self.sizes, skipped_samples=dict(self.skips),
            depth_image_sizes=self.depth_sizes,
            missing_calibration={name: [key for key in ("color_info", "depth_info", "depth_to_color")
                                       if key not in self.camera_parameters[name]]
                                 for name in self.depth_topics},
            feedback_status_counts=dict(self.feedback_counts),
            finished_at=datetime.now(timezone.utc).isoformat())
        write_json(self.directory / "metadata.json", self.metadata)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        help="New directory; existing directories are never overwritten")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--duration", type=float, help="Stop after this many recorded seconds")
    parser.add_argument("--input-timeout", type=float, default=15)
    parser.add_argument("--max-camera-age", type=float, default=0.5)
    parser.add_argument("--max-sync-skew", type=float, default=0.08)
    parser.add_argument("--can-interface", help="Optional passive Piper-X CAN listener, e.g. can1")
    parser.add_argument("--use-depth", action=argparse.BooleanOptionalAction, default=True,
                        help="Record all three raw 16UC1 depth streams (default: enabled)")
    parser.add_argument("--depth-scale-m", type=float, default=0.001,
                        help="Metres per raw depth count; verify against camera configuration")
    parser.add_argument("--task-type", default="plug_insert_rightmost_socket")
    parser.add_argument("--note", default="")
    for name in CAMERAS:
        parser.add_argument(f"--{name}-topic", default=DEFAULT_TOPICS[name])
        parser.add_argument(f"--{name}-depth-topic", default=DEFAULT_DEPTH_TOPICS[name])
    args = parser.parse_args(argv)
    values = [args.fps, args.input_timeout, args.max_camera_age, args.max_sync_skew, args.depth_scale_m]
    if args.duration is not None:
        values.append(args.duration)
    if not all(math.isfinite(value) and value > 0 for value in values):
        parser.error("Frequencies, durations and timeouts must be finite and positive")
    if args.output is None:
        args.output = Path(__file__).resolve().parents[1] / "demonstrations" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return args


def main(argv=None):
    args = parse_args(argv)
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    topics = {name: getattr(args, name + "_topic") for name in CAMERAS}
    depth_topics = ({name: getattr(args, name + "_depth_topic") for name in CAMERAS}
                    if args.use_depth else {})
    stream_topics = {**topics, **{name + "_depth": topic for name, topic in depth_topics.items()}}
    calibration_topics = {}
    if args.use_depth:
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo
        from realsense2_camera_msgs.msg import Extrinsics
        # Derive each topic from the selected image namespace, allowing custom camera names.
        for name in CAMERAS:
            color_root = topics[name].rsplit("/", 1)[0]
            depth_root = depth_topics[name].rsplit("/", 1)[0]
            camera_root = depth_root.rsplit("/", 1)[0]
            calibration_topics[name] = {"color_info": color_root + "/camera_info",
                "depth_info": depth_root + "/camera_info",
                "depth_to_color": camera_root + "/extrinsics/depth_to_color"}
    buffers = {name: deque(maxlen=20) for name in stream_topics}
    sequences = Counter()
    previous = {}

    def receive(name, message):
        stamp = message.header.stamp
        sequences[name] += 1
        buffers[name].append({"message": message, "stamp_ns": stamp.sec * 10**9 + stamp.nanosec,
            "received_mono": time.monotonic(), "sequence": sequences[name]})

    # No SDK object or ROS publisher is created by the recorder.
    rclpy.init()
    node = Node("aloha_demonstration_recorder")
    subscriptions = [node.create_subscription(Image, topic,
        lambda message, name=name: receive(name, message), qos_profile_sensor_data)
        for name, topic in stream_topics.items()]
    writer = None
    status, outcome, error = "completed", "unknown", None
    can_listener = None
    try:
        writer = DemoWriter(args.output, fps=args.fps, topics=topics, task=args.task_type,
                            note=args.note, can_interface=args.can_interface,
                            depth_topics=depth_topics, depth_scale_m=args.depth_scale_m,
                            calibration_topics=calibration_topics)
        if args.use_depth:
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            for name, values in calibration_topics.items():
                for key in ("color_info", "depth_info"):
                    subscriptions.append(node.create_subscription(CameraInfo, values[key],
                        lambda message, name=name, key=key: writer.record_calibration(
                            name, key, camera_info_data(message)), qos_profile_sensor_data))
                subscriptions.append(node.create_subscription(Extrinsics, values["depth_to_color"],
                    lambda message, name=name: writer.record_calibration(name, "depth_to_color", {
                        "rotation": list(message.rotation), "translation": list(message.translation),
                        "rotation_storage": "column-major", "translation_unit": "metres",
                        "frame_convention": "p_rgb = R @ p_depth + t"}), latched))
        input_label = "三路 RGB + 三路原始深度" if args.use_depth else "三路 RGB"
        with ExitStack() as stack:
            if args.can_interface:
                stream = stack.enter_context((args.output / "can.jsonl").open(
                    "w", encoding="utf-8", buffering=1))
                can_listener = PassiveCAN(args.can_interface, stream, writer.origin)
                stack.callback(can_listener.close)
                can_listener.start()
            print(f"输出目录：{args.output.resolve()}\n等待{input_label}，无运动指令……", flush=True)
            print("开始采集后可输入：m 标签/说明 + 回车；success / failure 标记结果并结束；q 结束；Ctrl+C 保存退出。",
                  flush=True)
            last_saved = last_report = writer.origin
            next_sample = writer.origin
            recording_start = None
            stdin_open = True
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.01)
                now = time.monotonic()
                if can_listener is not None and can_listener.error is not None:
                    raise RuntimeError(f"Passive CAN receiver failed: {can_listener.error}")
                if stdin_open and select.select([sys.stdin], [], [], 0)[0]:
                    command = sys.stdin.readline()
                    if not command:
                        stdin_open = False
                    else:
                        command = command.strip()
                        if command in ("q", "success", "failure"):
                            if command != "q" and writer.count == 0:
                                print("尚未保存图像，不能标记示教结果。", flush=True)
                                continue
                            outcome = command if command != "q" else "unknown"
                            if command != "q":
                                writer.mark(command)
                            break
                        if command.startswith("m ") and command[2:].strip():
                            writer.mark(command[2:].strip())
                if now >= next_sample:
                    next_sample = now + 1 / args.fps
                    views, reason = synchronized_views(buffers, previous, now,
                        max_age=args.max_camera_age, max_skew=args.max_sync_skew)
                    if views is None:
                        writer.skips[reason] += 1
                    else:
                        state = can_listener.snapshot(now) if can_listener is not None else None
                        writer.append(views, state)
                        previous = {name: item["sequence"] for name, item in views.items()}
                        last_saved = now
                        if recording_start is None:
                            recording_start = now
                            print(f"{input_label}就绪，正在录制。现在可以开始人工示教。", flush=True)
                if now - last_saved > args.input_timeout:
                    ages = {name: round(now - items[-1]["received_mono"], 3) if items else None
                            for name, items in buffers.items()}
                    raise TimeoutError(f"No synchronized image sample for {args.input_timeout:g}s; "
                                       f"ages_s={ages}, skipped={dict(writer.skips)}")
                if args.duration and recording_start is not None and now - recording_start >= args.duration:
                    break
                if now - last_report >= 5:
                    state_status = (can_listener.snapshot(now)["status"] if can_listener else "disabled")
                    print(f"已保存 {writer.count} 组三视角；CAN反馈={state_status}；"
                          f"跳过={dict(writer.skips)}", flush=True)
                    last_report = now
    except (KeyboardInterrupt, ExternalShutdownException):
        status = "interrupted"
    except Exception as exc:
        status, error = "error", str(exc)
        raise
    finally:
        if writer is not None:
            writer.close(status, outcome, error)
            print(f"保存完成：{writer.directory.resolve()}，{writer.count} 组，结果={outcome}", flush=True)
            missing = writer.metadata["missing_calibration"]
            if any(missing.values()):
                print(f"部分相机参数未收到：{missing}；原始深度已保留，几何重建前需补齐。", flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
