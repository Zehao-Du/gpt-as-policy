"""Manual, read-only left/right wrist hand-eye calibration with a stationary board."""

import argparse
from datetime import datetime, timezone
import json
import math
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

from ..tools.kinematics import check_sdk_model, forward
from ..tools.images import ros_rgb_image


DICTIONARY = "DICT_4X4_50"


def board_spec(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_board_spec(spec)


def validate_board_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("Board specification must be an object")
    pattern = spec.get("pattern", "charuco")
    expected = ({"pattern", "squares_x", "squares_y", "square_m"}
                if pattern == "checkerboard" else
                {"squares_x", "squares_y", "square_m", "marker_m", "dictionary"})
    if set(spec) != expected:
        raise ValueError(f"Board JSON must have exactly {sorted(expected)}")
    if (type(spec["squares_x"]) is not int or type(spec["squares_y"]) is not int or
            min(spec["squares_x"], spec["squares_y"]) < 4 or
            type(spec["square_m"]) not in (int, float) or
            not math.isfinite(spec["square_m"]) or spec["square_m"] <= 0):
        raise ValueError("Invalid board dimensions")
    if pattern == "charuco" and (spec["dictionary"] != DICTIONARY or
            type(spec["marker_m"]) not in (int, float) or
            not 0 < spec["marker_m"] < spec["square_m"]):
        raise ValueError("Invalid ChArUco marker size or dictionary")
    return spec


def charuco_board(spec):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    return cv2.aruco.CharucoBoard(
        (spec["squares_x"], spec["squares_y"]),
        float(spec["square_m"]), float(spec["marker_m"]), dictionary)


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = np.asarray(rotation, dtype=float)
    result[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return result


def checked_transform(value):
    result = np.asarray(value, dtype=float)
    if (result.shape != (4, 4) or not np.isfinite(result).all() or
            not np.allclose(result[3], [0, 0, 0, 1], atol=1e-6) or
            not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-4) or
            not np.isclose(np.linalg.det(result[:3, :3]), 1, atol=1e-4)):
        raise ValueError("Invalid rigid transform in sample")
    return result


def board_pose(rgb, info, board):
    """Return T_color_optical_board plus detection diagnostics."""
    height, width = rgb.shape[:2]
    if (info.width != width or info.height != height or
            not np.isfinite(info.k).all() or info.k[0] <= 0 or info.k[4] <= 0):
        raise ValueError("Color CameraInfo does not match the RGB image")
    intrinsics = np.asarray(info.k, dtype=float).reshape(3, 3)
    distortion = np.asarray(info.d, dtype=float)
    if not np.isfinite(distortion).all():
        raise ValueError("Invalid color camera distortion")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if isinstance(board, dict) and board.get("pattern") == "checkerboard":
        shape = (board["squares_x"] - 1, board["squares_y"] - 1)
        found, corners = cv2.findChessboardCornersSB(
            gray, shape, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
        if not found:
            raise ValueError(f"Expected {shape[0]}×{shape[1]} inner checkerboard corners")
        grid = np.indices((shape[1], shape[0])).transpose(1, 2, 0).reshape(-1, 2)
        object_points = np.column_stack((grid[:, 1], grid[:, 0],
                                         np.zeros(len(grid)))).astype(np.float32)
        object_points *= board["square_m"]
        ids = None
    else:
        detector = cv2.aruco.CharucoDetector(board)
        corners, ids, _, _ = detector.detectBoard(gray)
        if ids is None or len(ids) < 8:
            raise ValueError("Fewer than 8 ChArUco corners visible")
        object_points = board.getChessboardCorners()[ids.reshape(-1)].astype(np.float32)
    image_points = corners.reshape(-1, 2).astype(np.float32)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points, image_points, intrinsics, distortion,
        iterationsCount=150, reprojectionError=2.0, confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inliers is None or len(inliers) < 8:
        raise ValueError("ChArUco pose fit failed")
    selected = inliers.reshape(-1)
    rvec, tvec = cv2.solvePnPRefineLM(object_points[selected], image_points[selected],
                                      intrinsics, distortion, rvec, tvec)
    projected, _ = cv2.projectPoints(object_points[selected], rvec, tvec,
                                     intrinsics, distortion)
    rms = float(np.sqrt(np.mean(np.sum(
        (projected.reshape(-1, 2) - image_points[selected]) ** 2, axis=1))))
    if rms > 1.5:
        raise ValueError(f"Reprojection RMS {rms:.2f} px exceeds 1.5 px")
    rotation, _ = cv2.Rodrigues(rvec)
    return transform(rotation, tvec), len(corners), rms, corners, ids


def make_board(args):
    if args.spec.exists() or args.image.exists():
        raise FileExistsError("Board output exists; choose new paths")
    spec = ({"pattern": "checkerboard", "squares_x": args.squares_x,
             "squares_y": args.squares_y, "square_m": args.square_m}
            if args.pattern == "checkerboard" else
            {"squares_x": args.squares_x, "squares_y": args.squares_y,
             "square_m": args.square_m, "marker_m": args.marker_m,
             "dictionary": DICTIONARY})
    if (min(args.squares_x, args.squares_y) < 4 or
            (args.pattern == "charuco" and not 0 < args.marker_m < args.square_m) or
            args.pixels_per_square < 50):
        raise ValueError("Invalid board dimensions or print resolution")
    if args.pattern == "checkerboard":
        rows, cols = np.indices((args.squares_y, args.squares_x))
        image = np.repeat(np.repeat(((rows + cols) % 2 * 255).astype(np.uint8),
                                    args.pixels_per_square, axis=0),
                          args.pixels_per_square, axis=1)
    else:
        image = charuco_board(spec).generateImage(
            (args.squares_x * args.pixels_per_square,
             args.squares_y * args.pixels_per_square))
    args.spec.parent.mkdir(parents=True, exist_ok=True)
    args.image.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.image), image):
        raise OSError(f"Could not write {args.image}")
    args.spec.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"Board pattern: {args.squares_x * args.square_m:.3f} × "
          f"{args.squares_y * args.square_m:.3f} m; verify the physical board size")


def collect(args, *, arm=None, dataset_kind=None,
            metadata=None):
    """Collect stationary, manually selected poses; never enable or command the arm."""
    arm = arm or getattr(args, "arm", "right")
    if arm not in ("left", "right"):
        raise ValueError("Expected left or right arm")
    if dataset_kind is None:
        dataset_kind = f"aloha_{arm}_hand_eye_samples_v1"
        metadata = {"arm": arm, "setup": "wrist_camera_stationary_board", **(metadata or {})}
    camera_letter = "l" if arm == "left" else "r"
    args.can_interface = args.can_interface or ("can2" if arm == "left" else "can1")
    args.image_topic = args.image_topic or f"/camera_{camera_letter}/color/image_raw"
    args.info_topic = args.info_topic or f"/camera_{camera_letter}/color/camera_info"
    settle_s = getattr(args, "settle_s", 0.)
    if not np.isfinite(settle_s) or settle_s < 0:
        raise ValueError("settle-s must be finite and nonnegative")
    if args.output.exists():
        raise FileExistsError(f"Dataset already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    spec = board_spec(args.board)
    board = spec if spec.get("pattern") == "checkerboard" else charuco_board(spec)
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
    except ImportError as exc:
        raise RuntimeError("Load ROS 2 and the aloha environment before collecting") from exc
    from ..tools.sdk_robot import PiperXRobot

    class Camera(Node):
        def __init__(self):
            super().__init__(f"aloha_{arm}_calibration")
            self.lock = threading.Lock()
            self.images = None
            self.info = None
            self.create_subscription(Image, args.image_topic, self.on_image,
                                     qos_profile_sensor_data)
            self.create_subscription(CameraInfo, args.info_topic, self.on_info,
                                     qos_profile_sensor_data)

        def on_image(self, message):
            with self.lock:
                self.images = (message, time.monotonic())

        def on_info(self, message):
            with self.lock:
                self.info = (message, time.monotonic())

        def snapshot(self):
            with self.lock:
                return self.images, self.info

    rclpy.init()
    camera = Camera()
    spin = threading.Thread(target=rclpy.spin, args=(camera,), daemon=True)
    spin.start()
    robot = PiperXRobot({arm: args.can_interface}, execute_side=arm)
    samples = []
    frame_id = None
    last_pose = None
    try:
        robot.start()
        print("CAN connected for feedback only. Move the arm with its normal manual control;")
        print("hold it still, keep the entire board visible, then press Enter. Type q to finish.")
        while True:
            answer = input(f"[{len(samples)} samples] Enter=capture, q=finish: ").strip().lower()
            if answer == "q":
                break
            if answer:
                print("Unknown input; no sample saved")
                continue
            try:
                before = robot.read_state()[arm] if settle_s else None
                if settle_s:
                    time.sleep(settle_s)
                image_pair, info_pair = camera.snapshot()
                if image_pair is None or info_pair is None:
                    raise ValueError("No RGB image or color CameraInfo yet")
                image, received = image_pair
                info, _ = info_pair
                if time.monotonic() - received > 0.5:
                    raise ValueError("RGB frame is older than 0.5 s")
                if image.header.frame_id != info.header.frame_id:
                    raise ValueError("RGB and CameraInfo frame IDs differ")
                if frame_id is not None and image.header.frame_id != frame_id:
                    raise ValueError("Camera frame ID changed during collection")
                state = robot.read_state()[arm]
                if before is not None:
                    if np.max(np.abs(state.joints - before.joints)) > .003:
                        raise ValueError("Arm moved during capture; hold still and try again")
                    if state.joint_stamp <= before.joint_stamp:
                        raise ValueError("No new CAN feedback during stationary check")
                    if info.distortion_model not in ("plumb_bob", "rational_polynomial", ""):
                        raise ValueError("Unsupported camera distortion model for OpenCV PnP")
                    if not image.header.frame_id:
                        raise ValueError("RGB optical frame ID must not be empty")
                check_sdk_model(state.joints, robot.flange_pose(arm, state.joints))
                image_stamp = image.header.stamp.sec + image.header.stamp.nanosec * 1e-9
                if abs(image_stamp - state.joint_stamp) > 0.15:
                    raise ValueError("Camera/CAN timestamps differ by more than 0.15 s")
                rgb = ros_rgb_image(image)
                camera_board, corners_count, rms, corners, ids = board_pose(rgb, info, board)
                position, rotation = forward(state.joints)
                base_flange = transform(rotation.as_matrix(), position)
                if last_pose is not None:
                    shift = np.linalg.norm(base_flange[:3, 3] - last_pose[:3, 3])
                    turn = Rotation.from_matrix(last_pose[:3, :3].T @ base_flange[:3, :3]).magnitude()
                    if shift < 0.02 and turn < math.radians(8):
                        raise ValueError("Pose too similar to previous sample; change orientation or position")
                samples.append({"T_base_link6": base_flange.tolist(),
                                "T_color_optical_board": camera_board.tolist(),
                                "joints_rad": state.joints.tolist(),
                                "joint_stamp": state.joint_stamp,
                                "image_stamp": image_stamp,
                                "camera_info": {"width": info.width, "height": info.height,
                                                "k": list(info.k), "d": list(info.d),
                                                "distortion_model": info.distortion_model},
                                "reprojection_rms_px": rms,
                                "detected_corners": corners_count})
                frame_id = image.header.frame_id
                last_pose = base_flange
                overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if ids is None:
                    cv2.drawChessboardCorners(overlay,
                        (spec["squares_x"] - 1, spec["squares_y"] - 1), corners, True)
                else:
                    cv2.aruco.drawDetectedCornersCharuco(overlay, corners, ids)
                preview = args.output.with_name(args.output.stem + f"_{len(samples):03d}.jpg")
                if not cv2.imwrite(str(preview), overlay):
                    raise OSError(f"Could not write {preview}")
                payload = {
                    **(metadata or {}),
                    "kind": dataset_kind, "board": spec,
                    "camera_frame_id": frame_id, "image_topic": args.image_topic,
                    "info_topic": args.info_topic, "samples": samples,
                }
                temporary = args.output.with_suffix(args.output.suffix + ".tmp")
                temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                temporary.replace(args.output)
                print(f"Saved {len(samples)}: {corners_count} corners, RMS {rms:.2f} px")
            except (ValueError, cv2.error) as exc:
                print(f"Skipped: {exc}")
    finally:
        robot.stop()
        rclpy.shutdown()
        spin.join(timeout=2)
        camera.destroy_node()
    print(f"Saved {len(samples)} samples to {args.output}")


def load_samples(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    kinds = {f"aloha_{side}_hand_eye_samples_v1": side for side in ("left", "right")}
    if data.get("kind") not in kinds:
        raise ValueError(f"Invalid hand-eye dataset: {path}")
    arm = kinds[data["kind"]]
    if data.get("arm", arm) != arm:
        raise ValueError(f"Dataset arm disagrees with kind: {path}")
    data["arm"] = arm
    if len(data.get("samples", [])) < 6:
        raise ValueError(f"At least 6 accepted samples required: {path}")
    validate_board_spec(data["board"])
    pairs = [(checked_transform(sample["T_base_link6"]),
              checked_transform(sample["T_color_optical_board"]))
             for sample in data["samples"]]
    return data, pairs


def residuals(pairs, flange_camera):
    poses = [base_flange @ flange_camera @ camera_board
             for base_flange, camera_board in pairs]
    centre_t = np.mean([pose[:3, 3] for pose in poses], axis=0)
    centre_r = Rotation.from_matrix([pose[:3, :3] for pose in poses]).mean()
    errors = []
    for pose in poses:
        errors.append({"translation_m": float(np.linalg.norm(pose[:3, 3] - centre_t)),
                       "rotation_deg": float(np.degrees(
                           (centre_r.inv() * Rotation.from_matrix(pose[:3, :3])).magnitude()))})
    return errors, transform(centre_r.as_matrix(), centre_t)


def solve(args):
    if args.output.exists():
        raise FileExistsError(f"Result already exists: {args.output}")
    fit_data, fit = load_samples(args.fit)
    hold_data, hold = load_samples(args.holdout)
    arm = fit_data["arm"]
    if arm != hold_data["arm"]:
        raise ValueError("Fit and holdout belong to different arms")
    if getattr(args, "arm", None) is not None and args.arm != arm:
        raise ValueError(f"Requested arm {args.arm} does not match dataset arm {arm}")
    if (fit_data["board"] != hold_data["board"] or
            fit_data["camera_frame_id"] != hold_data["camera_frame_id"]):
        raise ValueError("Fit and holdout board or camera frame differ")
    if args.fit.resolve() == args.holdout.resolve():
        raise ValueError("Holdout must be a separate dataset after moving the board")
    base_flange = [pair[0] for pair in fit]
    camera_board = [pair[1] for pair in fit]
    rotation, translation = cv2.calibrateHandEye(
        [pose[:3, :3] for pose in base_flange], [pose[:3, 3] for pose in base_flange],
        [pose[:3, :3] for pose in camera_board], [pose[:3, 3] for pose in camera_board],
        method=cv2.CALIB_HAND_EYE_PARK)
    flange_camera = checked_transform(transform(rotation, translation))
    fit_errors, fit_board = residuals(fit, flange_camera)
    hold_errors, hold_board = residuals(hold, flange_camera)
    board_shift = float(np.linalg.norm(fit_board[:3, 3] - hold_board[:3, 3]))
    board_turn = float(np.degrees(Rotation.from_matrix(
        fit_board[:3, :3].T @ hold_board[:3, :3]).magnitude()))
    if board_shift < 0.05 and board_turn < 10:
        raise ValueError("Holdout board was not moved enough; use a separate board position")
    max_fit = max(error["translation_m"] for error in fit_errors)
    max_hold = max(error["translation_m"] for error in hold_errors)
    result = {
        "status": "candidate_independent_board_reposition_checked",
        "frame_convention": "p_base = T_base_camera @ p_camera; coordinates in meters",
        "arm": arm,
        "setup": "wrist_camera_stationary_board",
        "transform_convention": "p_link6 = T_flange_wrist @ p_color_optical; coordinates in meters",
        "base_frame": f"{arm} base_link",
        "flange_frame": f"{arm} link6",
        "camera_frame_id": fit_data["camera_frame_id"],
        "T_flange_wrist": flange_camera.tolist(),
        "T_wrist_flange": np.linalg.inv(flange_camera).tolist(),
        "T_base_board_fit": fit_board.tolist(),
        "T_base_board_holdout": hold_board.tolist(),
        "fit_errors": fit_errors, "holdout_errors": hold_errors,
        "holdout_max_translation_m": max_hold,
        "holdout_max_rotation_deg": max(error["rotation_deg"] for error in hold_errors),
        "holdout_board_shift_m": board_shift,
        "holdout_board_rotation_deg": board_turn,
        "fit_samples": len(fit), "holdout_samples": len(hold),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_fit": str(args.fit), "source_holdout": str(args.holdout),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{arm}: T_link6_color_optical written to {args.output}")
    print(f"Fit max: {max_fit * 1000:.1f} mm; independent moved-board holdout max: "
          f"{max_hold * 1000:.1f} mm")
    print("Review sample images and residuals; the candidate is not automatically loaded into runtime")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    board = commands.add_parser("make-board", help="Generate a printable ChArUco board")
    board.add_argument("--spec", type=Path, required=True)
    board.add_argument("--image", type=Path, required=True)
    board.add_argument("--squares-x", type=int, default=7)
    board.add_argument("--squares-y", type=int, default=5)
    board.add_argument("--pattern", choices=("charuco", "checkerboard"), default="charuco")
    board.add_argument("--square-m", type=float, default=0.03)
    board.add_argument("--marker-m", type=float, default=0.022)
    board.add_argument("--pixels-per-square", type=int, default=200)
    board.set_defaults(action=make_board)
    capture = commands.add_parser("collect", help="Read-only manual left/right wrist pose capture")
    capture.add_argument("--arm", choices=("left", "right"), default="right")
    capture.add_argument("--board", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--can-interface", help="Default: left can2, right can1")
    capture.add_argument("--image-topic", help="Default: /camera_l or /camera_r/color/image_raw")
    capture.add_argument("--info-topic", help="Default: /camera_l or /camera_r/color/camera_info")
    capture.add_argument("--settle-s", type=float, default=.3,
                         help="Stationary feedback check interval in seconds (default: 0.3)")
    capture.set_defaults(action=collect)
    fit = commands.add_parser("solve", help="Solve fit poses and check a moved-board holdout")
    fit.add_argument("--fit", type=Path, required=True)
    fit.add_argument("--holdout", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--arm", choices=("left", "right"),
                     help="Optional arm assertion; otherwise inferred from the datasets")
    fit.set_defaults(action=solve)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    main()
