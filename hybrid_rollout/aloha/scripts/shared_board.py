"""Read-only front-camera/left-base calibration using a shared, stationary board."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "hybrid_rollout.aloha.scripts"

from . import hand_eye
from .eye_to_hand import combine_right, errors_against, summary


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BOARD = Path(__file__).with_name("board_spec.json")
DEFAULT_HAND_EYE = ROOT / "calibration/left_wrist/left_wrist_candidate.json"
KIND = "aloha_left_front_shared_board_samples_v1"
CONVENTION = "p_left_base = T_left_base_camera @ p_camera; coordinates in meters"
HAND_EYE_CONVENTION = "p_link6 = T_flange_wrist @ p_color_optical; coordinates in meters"


def load_hand_eye(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if (data.get("arm") != "left" or
            data.get("transform_convention") != HAND_EYE_CONVENTION or
            not isinstance(data.get("camera_frame_id"), str) or not data["camera_frame_id"].strip()):
        raise ValueError("Expected a left-wrist hand-eye result with explicit optical-frame convention")
    matrix = hand_eye.checked_transform(data["T_flange_wrist"])
    return {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
            "arm": "left", "camera_frame_id": data["camera_frame_id"],
            "transform_convention": HAND_EYE_CONVENTION, "T_flange_wrist": matrix.tolist(),
            "status": data.get("status"),
            "holdout_max_translation_m": data.get("holdout_max_translation_m"),
            "holdout_max_rotation_deg": data.get("holdout_max_rotation_deg")}


def compose(base_flange, flange_wrist, wrist_board, front_board):
    """T_left_base_front = T_base_link6 @ T_link6_wrist @ T_wrist_board @ inv(T_front_board)."""
    g, x, w, f = map(hand_eye.checked_transform, (base_flange, flange_wrist, wrist_board, front_board))
    return hand_eye.checked_transform(g @ x @ w @ np.linalg.inv(f))


def reverse_board(pose, corners, spec):
    """Express the same checkerboard pose using the opposite internal-corner origin."""
    flip = np.diag([-1., -1., 1., 1.])
    flip[:2, 3] = [(spec["squares_x"]-2)*spec["square_m"],
                    (spec["squares_y"]-2)*spec["square_m"]]
    return pose @ flip, corners[::-1].copy()


def preview(rgb, info, spec, detection, *, reverse=False):
    pose, count, rms, corners, ids = detection
    if reverse:
        if spec.get("pattern") != "checkerboard":
            raise ValueError("Only checkerboards support reversing corner order")
        pose, corners = reverse_board(pose, corners, spec)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if ids is None:
        for label, index, color in board_anchors(spec):
            xy = tuple(np.rint(corners[index].reshape(2)).astype(int))
            cv2.circle(image, xy, 5, color, 2)
            text_xy = (max(0, min(image.shape[1]-45, xy[0]+8)), max(22, xy[1]-10))
            for c,t in (((0,0,0),5),(color,2)):
                cv2.putText(image, label, text_xy, cv2.FONT_HERSHEY_SIMPLEX, .7, c, t)
    else:
        cv2.aruco.drawDetectedCornersCharuco(image, corners, ids)
    return hand_eye.checked_transform(pose), image, {"corners": count, "rms_px": rms}


def board_anchors(spec):
    return (("O", 0, (0,200,255)),
            ("+X", spec["squares_x"]-2, (255,210,40)),
            ("+Y", (spec["squares_y"]-2)*(spec["squares_x"]-1), (255,100,255)))


def zoom_preview(rgb, spec, detection, title, *, reverse=False):
    """Enlarge the unannotated board region; put readable endpoint labels below the image."""
    _, _, _, corners, ids = detection
    points = np.asarray(corners).reshape(-1,2)
    if reverse and ids is None:
        points = points[::-1]
    height,width = rgb.shape[:2]
    lower,upper = points.min(axis=0),points.max(axis=0)
    margin = max(20.,.25*max(upper-lower))
    x0,y0 = np.maximum(0,np.floor(lower-margin)).astype(int)
    x1,y1 = np.minimum([width,height],np.ceil(upper+margin)+1).astype(int)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Board crop is outside the image")
    scale = min(820/(x1-x0),570/(y1-y0))
    crop = cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2BGR)
    crop = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    panel = np.full((800,900,3),28,np.uint8)
    ox,oy = (900-crop.shape[1])//2,70+(570-crop.shape[0])//2
    panel[oy:oy+crop.shape[0],ox:ox+crop.shape[1]] = crop
    cv2.putText(panel,title,(24,38),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2)
    cv2.putText(panel,"Match PHYSICAL corners, not screen directions",(24,67),
                cv2.FONT_HERSHEY_SIMPLEX,.6,(200,200,200),1)
    if ids is None:
        for slot,(label,index,color) in enumerate(board_anchors(spec)):
            xy = tuple(np.rint((points[index]-[x0,y0])*scale+[ox,oy]).astype(int))
            anchor = (150+slot*300,685)
            cv2.line(panel,anchor,xy,(0,0,0),4,cv2.LINE_AA)
            cv2.line(panel,anchor,xy,color,1,cv2.LINE_AA)
            cv2.circle(panel,xy,7,(0,0,0),-1,cv2.LINE_AA)
            cv2.circle(panel,xy,4,color,-1,cv2.LINE_AA)
            cv2.rectangle(panel,(slot*300+15,685),(slot*300+285,760),(45,45,45),-1)
            cv2.putText(panel,label,(slot*300+35,737),cv2.FONT_HERSHEY_SIMPLEX,1.3,color,3)
        cv2.putText(panel,"O: origin       +X: long edge       +Y: short edge",(24,787),
                    cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),1)
    else:
        cv2.putText(panel,"ChArUco: board axes determined by marker IDs",(24,725),
                    cv2.FONT_HERSHEY_SIMPLEX,.7,(230,230,230),2)
    return panel


def stamp(message):
    return message.header.stamp.sec + message.header.stamp.nanosec*1e-9


def validate_snapshot(latest, before, after, wrist_frame, *, now, max_skew):
    if np.max(np.abs(after.joints-before.joints)) > .003 or after.joint_stamp <= before.joint_stamp:
        raise ValueError("Left arm moved or CAN feedback did not update; hold still and retry")
    frames, times = {}, [after.joint_stamp]
    for name in ("front", "wrist"):
        if name not in latest or name+"_info" not in latest:
            raise ValueError(f"Missing {name} RGB or CameraInfo")
        image, received = latest[name]
        info, _ = latest[name+"_info"]
        if now-received > .5:
            raise ValueError(f"Stale {name} RGB")
        if not image.header.frame_id or image.header.frame_id != info.header.frame_id:
            raise ValueError(f"{name} RGB/CameraInfo optical frame IDs differ or are empty")
        if name == "wrist" and image.header.frame_id != wrist_frame:
            raise ValueError("Left-wrist optical frame differs from the hand-eye calibration")
        if info.distortion_model not in ("plumb_bob", "rational_polynomial", ""):
            raise ValueError(f"Unsupported {name} distortion model")
        times.append(stamp(image))
        frames[name] = image, info
    if frames["front"][0].header.frame_id == frames["wrist"][0].header.frame_id:
        raise ValueError("Front and wrist cameras must have different optical frame IDs")
    if max(times)-min(times) > max_skew:
        raise ValueError("Front/wrist/CAN timestamps are too far apart")
    return frames


def collect(args):
    if args.output.exists():
        raise FileExistsError(f"Dataset already exists: {args.output}")
    if (not np.isfinite([args.settle_s, args.max_skew_s]).all() or
            args.settle_s < .1 or args.max_skew_s <= 0):
        raise ValueError("settle-s must be at least 0.1 seconds and max-skew-s must be positive")
    spec = hand_eye.board_spec(args.board)
    board = spec if spec.get("pattern") == "checkerboard" else hand_eye.charuco_board(spec)
    hand = load_hand_eye(args.hand_eye)
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from ..tools.sdk_robot import PiperXRobot

    class Cameras(Node):
        def __init__(self):
            super().__init__("aloha_left_front_shared_board")
            self.latest, self.lock = {}, threading.Lock()
            self.subscriptions_ = []
            for key, topic, kind in (("front", args.front_image_topic, Image),
                                     ("front_info", args.front_info_topic, CameraInfo),
                                     ("wrist", args.wrist_image_topic, Image),
                                     ("wrist_info", args.wrist_info_topic, CameraInfo)):
                self.subscriptions_.append(self.create_subscription(kind, topic,
                    lambda msg, key=key: self.receive(key, msg), qos_profile_sensor_data))

        def receive(self, key, message):
            with self.lock:
                self.latest[key] = message, time.monotonic()

    rclpy.init()
    node = Cameras()
    thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()
    robot = PiperXRobot({"left": args.can_interface}, execute_side="left")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    samples, camera_frames = [], None
    print("Board stays still on the table for each capture; BOTH cameras must see the SAME face.")
    print("Read-only: no arm enable/motion. Enter=capture, q=quit.")
    print("Hand-eye holdout maximum:", hand["holdout_max_translation_m"], "m,",
          hand["holdout_max_rotation_deg"], "deg; inherited by this calibration.")
    try:
        robot.start()
        while True:
            answer = input(f"[{len(samples)} samples] Enter=capture, q=finish: ").strip().lower()
            if answer == "q":
                break
            if answer:
                continue
            try:
                before = robot.read_state()["left"]
                time.sleep(args.settle_s)
                with node.lock:
                    latest = node.latest.copy()
                after = robot.read_state()["left"]
                frames = validate_snapshot(latest, before, after, hand["camera_frame_id"],
                                            now=time.monotonic(), max_skew=args.max_skew_s)
                current_ids = {n: image.header.frame_id for n,(image,info) in frames.items()}
                if camera_frames is not None and current_ids != camera_frames:
                    raise ValueError("Camera optical frame changed during collection")
                hand_eye.check_sdk_model(after.joints, robot.flange_pose("left", after.joints))
                pos, rot = hand_eye.forward(after.joints)
                g = hand_eye.transform(rot.as_matrix(), pos)
                detections, diagnostics, raw_detections = {}, {}, {}
                for name, (image, info) in frames.items():
                    rgb = hand_eye.ros_rgb_image(image)
                    raw_detections[name] = hand_eye.board_pose(rgb, info, board)
                    detections[name], _, diagnostics[name] = preview(
                        rgb, info, spec, raw_detections[name])
                number = len(samples)+1
                review_path = args.output.with_name(f"{args.output.stem}_{number:03d}_review.png")
                reversed_wrist = False

                def write_previews():
                    panels = []
                    for name in frames:
                        rgb = hand_eye.ros_rgb_image(frames[name][0])
                        panel = zoom_preview(rgb,spec,raw_detections[name],
                            "FRONT" if name == "front" else "LEFT WRIST",reverse=name == "wrist" and reversed_wrist)
                        panels.append(panel)
                    if not cv2.imwrite(str(review_path),np.hstack(panels)):
                        raise OSError(f"Could not write {review_path}")

                write_previews()
                if spec.get("pattern") == "checkerboard":
                    print("Open enlarged comparison:",review_path)
                    confirm = input("Same physical O, +X and +Y? y=accept, r=reverse wrist, other=skip: ").strip().lower()
                    if confirm == "r":
                        rgb = hand_eye.ros_rgb_image(frames["wrist"][0])
                        detections["wrist"], _, diagnostics["wrist"] = preview(
                            rgb, frames["wrist"][1], spec, raw_detections["wrist"], reverse=True)
                        reversed_wrist = True
                        write_previews()
                        confirm = input("Reopen enlarged comparison; SAME physical axes now? y=accept, other=skip: ").strip().lower()
                    if confirm != "y":
                        print("Skipped; comparison image retained for inspection")
                        continue
                base_front = compose(g, hand["T_flange_wrist"], detections["wrist"], detections["front"])
                sample = {"T_base_link6": g.tolist(), "T_wrist_board": detections["wrist"].tolist(),
                          "T_front_board": detections["front"].tolist(),
                          "T_left_base_camera": base_front.tolist(), "joints_rad": after.joints.tolist(),
                          "joint_stamp": after.joint_stamp,
                          "image_stamps": {n: stamp(image) for n,(image,info) in frames.items()},
                          "camera_info": {n: {"width": info.width, "height": info.height,
                              "k": list(info.k), "d": list(info.d), "distortion_model": info.distortion_model}
                              for n,(image,info) in frames.items()}, "diagnostics": diagnostics,
                          "board_axes_confirmed": True, "wrist_order_reversed": reversed_wrist,
                          "review_preview": review_path.name}
                payload = {"kind": KIND, "arm": "left", "board": spec, "hand_eye": hand,
                           "camera_frames": current_ids,
                           "topics": {n: getattr(args, n) for n in ("front_image_topic", "front_info_topic",
                                      "wrist_image_topic", "wrist_info_topic")},
                           "samples": samples+[sample]}
                temp = args.output.with_suffix(args.output.suffix+".tmp")
                temp.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")
                temp.replace(args.output)
                samples.append(sample)
                camera_frames = current_ids
                print(f"Saved {len(samples)}; PnP RMS:", diagnostics)
            except (ValueError, cv2.error) as exc:
                print("Skipped:", exc)
    finally:
        robot.stop()
        rclpy.shutdown()
        thread.join(timeout=2)
        node.destroy_node()
    print(f"Saved {len(samples)} samples to {args.output}")


def load_samples(path, minimum):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("kind") != KIND or data.get("arm") != "left":
        raise ValueError("Expected shared-board data; old board-on-flange datasets are incompatible")
    hand_eye.validate_board_spec(data["board"])
    hand = data["hand_eye"]
    if hand.get("arm") != "left" or hand.get("transform_convention") != HAND_EYE_CONVENTION:
        raise ValueError("Invalid embedded left hand-eye convention")
    x = hand_eye.checked_transform(hand["T_flange_wrist"])
    frames = data["camera_frames"]
    if (not frames.get("front") or frames.get("wrist") != hand.get("camera_frame_id") or
            frames["front"] == frames["wrist"]):
        raise ValueError("Invalid front/wrist optical frame identities")
    samples = data.get("samples", [])
    if len(samples) < minimum:
        raise ValueError(f"At least {minimum} accepted samples required: {path}")
    poses, fingerprints = [], []
    for s in samples:
        if s.get("board_axes_confirmed") is not True:
            raise ValueError("Board axes must be confirmed for both views")
        g, w, f = (hand_eye.checked_transform(s[k]) for k in
                   ("T_base_link6", "T_wrist_board", "T_front_board"))
        poses.append(compose(g, x, w, f))
        fingerprints.append(tuple(np.round(np.r_[g.ravel(), w.ravel(), f.ravel()], 12)))
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Duplicate observations; capture distinct arm/board poses")
    return data, poses, set(fingerprints)


def solve(args):
    if args.output.exists():
        raise FileExistsError(f"Result already exists: {args.output}")
    if args.holdout and args.fit.resolve() == args.holdout.resolve():
        raise ValueError("Fit and holdout must be separate captures")
    fit_data, fit, fit_ids = load_samples(args.fit, 6)
    hold = []
    if args.holdout:
        hold_data, hold, hold_ids = load_samples(args.holdout, 6)
        for key in ("board", "hand_eye", "camera_frames", "topics"):
            if fit_data[key] != hold_data[key]:
                raise ValueError(f"Fit and holdout {key} differ")
        if fit_ids & hold_ids:
            raise ValueError("Fit and holdout share samples; collect independent observations")
    if (not np.isfinite([args.max_translation_m, args.max_rotation_deg]).all() or
            min(args.max_translation_m, args.max_rotation_deg) <= 0):
        raise ValueError("Residual thresholds must be finite and positive")
    mean = hand_eye.transform(Rotation.from_matrix([p[:3,:3] for p in fit]).mean().as_matrix(),
                              np.mean([p[:3,3] for p in fit], axis=0))
    fit_errors, hold_errors = errors_against(fit, mean), errors_against(hold, mean)
    fit_stats = summary(fit_errors)
    hold_stats = summary(hold_errors) if hold else None
    fit_within_thresholds = (fit_stats["max_translation_m"] <= args.max_translation_m and
                             fit_stats["max_rotation_deg"] <= args.max_rotation_deg)
    passed = (fit_within_thresholds and hold_stats["max_translation_m"] <= args.max_translation_m and
              hold_stats["max_rotation_deg"] <= args.max_rotation_deg) if hold else None
    result = {"kind": "aloha_left_front_shared_board_result_v1", "arm": "left",
              "status": ("candidate_fit_only" if not hold else
                         "candidate_holdout_passed" if passed else "candidate_validation_failed"),
              "independent_validation": bool(hold), "fit_within_thresholds": fit_within_thresholds,
              "validation_passed": passed, "frame_convention": CONVENTION,
              "camera_convention": "OpenCV color optical: x right, y down, z forward",
              "camera_frame_id": fit_data["camera_frames"]["front"],
              "T_left_base_camera": mean.tolist(), "T_camera_left_base": np.linalg.inv(mean).tolist(),
              "fit_errors": fit_errors, "holdout_errors": hold_errors,
              "fit_summary": fit_stats, "holdout_summary": hold_stats,
              "thresholds": {"max_translation_m": args.max_translation_m, "max_rotation_deg": args.max_rotation_deg},
              "hand_eye": fit_data["hand_eye"], "board": fit_data["board"],
              "fit_samples": len(fit), "holdout_samples": len(hold),
              "source_fit": str(args.fit.resolve()),
              "source_holdout": str(args.holdout.resolve()) if args.holdout else None,
              "created_at": datetime.now(timezone.utc).isoformat(),
              "note": "Uses the supplied hand-eye without refitting. Holdout is compared to the FIT mean. "
                      "Residuals do not establish absolute accuracy. Runtime config is unchanged."}
    if args.right_extrinsics:
        if args.shared_camera_frame_id != result["camera_frame_id"]:
            raise ValueError("Provide shared-camera-frame-id matching the unchanged front optical frame")
        result["dual_arm"] = combine_right(mean, args.right_extrinsics, args.shared_camera_frame_id)
        result["dual_arm"]["candidate_only"] = True
        result["dual_arm"]["independent_validation"] = bool(hold)
        if passed is False:
            result["dual_arm"].pop("left_base_pose")
    elif args.shared_camera_frame_id:
        raise ValueError("shared-camera-frame-id requires right-extrinsics")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {result['status']}: {args.output}")
    for label, s in (("fit", fit_stats), ("holdout", hold_stats)):
        if s is None:
            continue
        print(f"{label}: max {s['max_translation_m']*1000:.2f} mm, {s['max_rotation_deg']:.2f} deg")
    if not hold:
        print("Fit only: no independent validation was performed.")
    return 2 if passed is False else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect", help="Read front + left wrist RGB and left CAN; never command motion")
    capture.add_argument("--board", type=Path, default=DEFAULT_BOARD)
    capture.add_argument("--hand-eye", type=Path, default=DEFAULT_HAND_EYE)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--can-interface", default="can2")
    for name, default in (("front-image-topic", "/camera_f/color/image_raw"),
                          ("front-info-topic", "/camera_f/color/camera_info"),
                          ("wrist-image-topic", "/camera_l/color/image_raw"),
                          ("wrist-info-topic", "/camera_l/color/camera_info")):
        capture.add_argument("--"+name, default=default)
    capture.add_argument("--settle-s", type=float, default=.3)
    capture.add_argument("--max-skew-s", type=float, default=.15)
    capture.set_defaults(action=collect)
    fit = commands.add_parser("solve", help="Solve from fit samples; optionally validate with a holdout")
    for name in ("fit", "output"):
        fit.add_argument("--"+name, type=Path, required=True)
    fit.add_argument("--holdout", type=Path, help="Optional independent validation dataset")
    fit.add_argument("--max-translation-m", type=float, default=.01)
    fit.add_argument("--max-rotation-deg", type=float, default=2.)
    fit.add_argument("--right-extrinsics", type=Path)
    fit.add_argument("--shared-camera-frame-id")
    fit.set_defaults(action=solve)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    sys.exit(main())
