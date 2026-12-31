"""Alternative board-on-flange calibration. For a table board + left hand-eye use shared_board.py."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "hybrid_rollout.aloha.scripts"

from . import hand_eye


KIND = "aloha_left_front_eye_to_hand_samples_v1"
SETUP = "fixed_front_camera_board_rigid_on_left_link6"
CONVENTION = "p_left_base = T_left_base_camera @ p_camera; coordinates in meters"
DEFAULT_BOARD = Path(__file__).with_name("board_spec.json")


def collect(args):
    if not np.isfinite(args.settle_s) or args.settle_s < .1:
        raise ValueError("settle-s must be finite and at least 0.1 seconds")
    if not args.mount_id.strip():
        raise ValueError("mount-id must name the unchanged board mounting")
    print("Fix the board rigidly to the LEFT flange. Keep the camera and board mounting unchanged")
    print("through BOTH fit and holdout collections. This program never enables or moves the arm.")
    return hand_eye.collect(args, arm="left", dataset_kind=KIND, metadata={
        "arm": "left", "setup": SETUP, "mount_id": args.mount_id,
        "can_interface": args.can_interface,
        "camera_convention": "OpenCV color optical: x right, y down, z forward",
    })


def load_samples(path, minimum):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data.get("kind") != KIND or data.get("setup") != SETUP or
            data.get("arm") != "left"):
        raise ValueError(f"Expected a left/front eye-to-hand dataset: {path}")
    for key in ("mount_id", "camera_frame_id", "image_topic", "info_topic"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Missing {key} in {path}")
    if not isinstance(data.get("samples"), list) or len(data["samples"]) < minimum:
        raise ValueError(f"At least {minimum} accepted samples required: {path}")
    hand_eye.validate_board_spec(data.get("board"))
    pairs = [(hand_eye.checked_transform(s["T_base_link6"]),
              hand_eye.checked_transform(s["T_color_optical_board"])) for s in data["samples"]]
    fingerprints = [tuple(np.round(np.r_[g.ravel(), c.ravel()], 12)) for g, c in pairs]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError(f"Repeated samples in {path}; capture distinct poses")
    return data, pairs, set(fingerprints)


def excitation(pairs):
    """Reject translations alone and rotations about only one axis."""
    first = pairs[0][0][:3, :3]
    vectors = [Rotation.from_matrix(first.T @ g[:3, :3]).as_rotvec() for g, _ in pairs[1:]]
    singular = np.linalg.svd(vectors, compute_uv=False)
    maximum = float(np.max(np.linalg.norm(vectors, axis=1)))
    if maximum < np.radians(15) or singular[1] < max(.1, .1 * singular[0]):
        raise ValueError("Insufficient rotation diversity; rotate around at least two different axes "
                         "and collect varied poses (not translations or one-axis rotations only)")
    return {"relative_rotation_singular_values_rad": singular.tolist(),
            "max_relative_rotation_deg": float(np.degrees(maximum))}


def board_mounts(pairs, base_camera):
    # G_i X = Y C_i, with X=T_link6_board, Y=T_left_base_camera.
    return [np.linalg.inv(g) @ base_camera @ c for g, c in pairs]


def errors_against(poses, reference):
    return [{"translation_m": float(np.linalg.norm(p[:3, 3] - reference[:3, 3])),
             "rotation_deg": float(np.degrees(Rotation.from_matrix(
                 reference[:3, :3].T @ p[:3, :3]).magnitude()))} for p in poses]


def summary(errors):
    return {"max_translation_m": max(e["translation_m"] for e in errors),
            "rms_translation_m": float(np.sqrt(np.mean([e["translation_m"]**2 for e in errors]))),
            "max_rotation_deg": max(e["rotation_deg"] for e in errors)}


def combine_right(base_left_camera, path, expected_frame):
    """Return existing runtime's left_base_pose, never modify its configuration."""
    right = json.loads(Path(path).read_text(encoding="utf-8"))
    if right.get("frame_convention") != "p_base = T_base_camera @ p_camera; coordinates in meters":
        raise ValueError("Right calibration must use the existing OpenCV camera-to-base convention")
    head = right["fixed_cameras"]["head"]
    # Legacy right files lack frame_id: the caller must explicitly identify the shared camera.
    if head.get("camera_frame_id", expected_frame) != expected_frame:
        raise ValueError("Right and left calibrations name different camera optical frames")
    right_camera = hand_eye.checked_transform(head["T_base_camera"])
    right_left = hand_eye.checked_transform(right_camera @ np.linalg.inv(base_left_camera))
    pose = np.r_[right_left[:3, 3],
                 Rotation.from_matrix(right_left[:3, :3]).as_euler("xyz", degrees=True)]
    return {"T_right_base_left_base": right_left.tolist(),
            "T_left_base_right_base": np.linalg.inv(right_left).tolist(),
            "left_base_pose": pose.tolist(),
            "left_base_pose_units": "x y z (meters), roll pitch yaw (degrees), extrinsic xyz",
            "source_right_extrinsics": str(Path(path).resolve()),
            "source_right_status": right.get("status"),
            "shared_camera_frame_id_asserted_by_user": expected_frame,
            "note": "Composition only; right-camera accuracy and physical camera identity "
                    "are not independently verified by this solve."}


def solve(args):
    if args.output.exists():
        raise FileExistsError(f"Result already exists: {args.output}")
    if args.fit.resolve() == args.holdout.resolve():
        raise ValueError("Use separate fit and holdout captures with the SAME board mounting")
    fit_data, fit, fit_ids = load_samples(args.fit, 8)
    hold_data, holdout, hold_ids = load_samples(args.holdout, 6)
    for key in ("board", "camera_frame_id", "image_topic", "info_topic", "mount_id"):
        if fit_data[key] != hold_data[key]:
            raise ValueError(f"Fit and holdout {key} differ; keep camera and board mounting unchanged")
    if fit_ids & hold_ids:
        raise ValueError("Fit and holdout share samples; collect a separate validation sequence")
    if (not np.isfinite([args.max_translation_m, args.max_rotation_deg]).all() or
            min(args.max_translation_m, args.max_rotation_deg) <= 0):
        raise ValueError("Validation thresholds must be finite and positive")
    coverage = excitation(fit)
    # Feeding inverse base->flange poses to the eye-in-hand solver gives Y directly:
    # inv(G_i) Y C_i = X (constant board mounting on the flange).
    inverse_grippers = [np.linalg.inv(g) for g, _ in fit]
    rotation, translation = cv2.calibrateHandEye(
        [g[:3, :3] for g in inverse_grippers], [g[:3, 3] for g in inverse_grippers],
        [c[:3, :3] for _, c in fit], [c[:3, 3] for _, c in fit],
        method=cv2.CALIB_HAND_EYE_PARK)
    base_camera = hand_eye.checked_transform(hand_eye.transform(rotation, translation))
    mounts = board_mounts(fit, base_camera)
    mount = hand_eye.transform(Rotation.from_matrix([m[:3, :3] for m in mounts]).mean().as_matrix(),
                               np.mean([m[:3, 3] for m in mounts], axis=0))
    fit_errors = errors_against(mounts, mount)
    # IMPORTANT: no refit or recentering of holdout; compare with the FIT board mounting.
    hold_errors = errors_against(board_mounts(holdout, base_camera), mount)
    fit_stats, hold_stats = summary(fit_errors), summary(hold_errors)
    passed = all(s["max_translation_m"] <= args.max_translation_m and
                 s["max_rotation_deg"] <= args.max_rotation_deg for s in (fit_stats, hold_stats))
    result = {
        "kind": "aloha_left_front_eye_to_hand_result_v1",
        "status": "candidate_holdout_passed" if passed else "candidate_validation_failed",
        "validation_passed": passed, "frame_convention": CONVENTION,
        "camera_convention": "OpenCV color optical: x right, y down, z forward",
        "camera_frame_id": fit_data["camera_frame_id"], "mount_id": fit_data["mount_id"],
        "board": fit_data["board"],
        "T_left_base_camera": base_camera.tolist(),
        "T_camera_left_base": np.linalg.inv(base_camera).tolist(),
        "T_link6_board": mount.tolist(),
        "fit_errors": fit_errors, "holdout_errors": hold_errors,
        "fit_summary": fit_stats, "holdout_summary": hold_stats,
        "thresholds": {"max_translation_m": args.max_translation_m,
                       "max_rotation_deg": args.max_rotation_deg},
        "excitation": coverage, "fit_samples": len(fit), "holdout_samples": len(holdout),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_fit": str(args.fit.resolve()), "source_holdout": str(args.holdout.resolve()),
        "note": "Residual thresholds check consistency, not absolute accuracy. "
                "No live robot configuration was changed.",
    }
    if args.right_extrinsics:
        if args.shared_camera_frame_id != fit_data["camera_frame_id"]:
            raise ValueError("Provide --shared-camera-frame-id matching the captured optical frame; "
                             "confirm the right calibration uses this same unchanged physical camera")
        result["dual_arm"] = combine_right(base_camera, args.right_extrinsics,
                                           args.shared_camera_frame_id)
        result["dual_arm"]["candidate_only"] = True
        # Never expose a runtime-ready pose from a failed calibration.
        if not passed:
            result["dual_arm"].pop("left_base_pose")
    elif args.shared_camera_frame_id:
        raise ValueError("shared-camera-frame-id requires right-extrinsics")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {result['status']}: {args.output}")
    print(f"Fit max: {fit_stats['max_translation_m']*1000:.2f} mm, "
          f"{fit_stats['max_rotation_deg']:.2f} deg; holdout against FIT mounting: "
          f"{hold_stats['max_translation_m']*1000:.2f} mm, {hold_stats['max_rotation_deg']:.2f} deg")
    return 0 if passed else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    board_defaults = hand_eye.board_spec(DEFAULT_BOARD)
    board = commands.add_parser("make-board", help="Generate a board matching the existing checkerboard")
    board.add_argument("--spec", type=Path, required=True)
    board.add_argument("--image", type=Path, required=True)
    board.add_argument("--pattern", choices=("checkerboard", "charuco"), default="checkerboard")
    board.add_argument("--squares-x", type=int, default=board_defaults["squares_x"])
    board.add_argument("--squares-y", type=int, default=board_defaults["squares_y"])
    board.add_argument("--square-m", type=float, default=board_defaults["square_m"])
    board.add_argument("--marker-m", type=float, default=.011)
    board.add_argument("--pixels-per-square", type=int, default=200)
    board.set_defaults(action=hand_eye.make_board)
    capture = commands.add_parser("collect", help="Read-only left CAN and fixed front RGB capture")
    capture.add_argument("--board", type=Path, default=DEFAULT_BOARD,
                         help="Board JSON; default: existing 12x9 squares, 15 mm checkerboard")
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--mount-id", required=True, help="Same ID for one unchanged rigid board mounting")
    capture.add_argument("--can-interface", default="can2")
    capture.add_argument("--image-topic", default="/camera_f/color/image_raw")
    capture.add_argument("--info-topic", default="/camera_f/color/camera_info")
    capture.add_argument("--settle-s", type=float, default=.3)
    capture.set_defaults(action=collect)
    fit = commands.add_parser("solve", help="Offline solve and fixed-mount holdout validation")
    fit.add_argument("--fit", type=Path, required=True)
    fit.add_argument("--holdout", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--max-translation-m", type=float, default=.01)
    fit.add_argument("--max-rotation-deg", type=float, default=2.)
    fit.add_argument("--right-extrinsics", type=Path)
    fit.add_argument("--shared-camera-frame-id")
    fit.set_defaults(action=solve)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    sys.exit(main())
