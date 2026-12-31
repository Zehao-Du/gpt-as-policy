"""Load the shared front-camera calibration into the SDK's right-base world."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .depth_geometry import EXPECTED_FRONT_SERIAL, _transform


FRONT_FRAME = "camera_f_color_optical_frame"
LEFT_FRAME = "camera_l_color_optical_frame"


def configure_frames(args):
    """Resolve before either policy is built; never enable or connect an arm."""
    args.left_wrist_transform = None
    args.frame_calibration = None
    if args.arms != "both" or not args.left_front_extrinsics_path:
        return
    left_path = Path(args.left_front_extrinsics_path)
    right_path = Path(args.base_extrinsics_path)
    left = json.loads(left_path.read_text(encoding="utf-8"))
    right = json.loads(right_path.read_text(encoding="utf-8"))
    if (left.get("kind") != "aloha_left_front_shared_board_result_v1" or
            left.get("arm") != "left" or
            left.get("frame_convention") !=
            "p_left_base = T_left_base_camera @ p_camera; coordinates in meters" or
            left.get("camera_frame_id") != FRONT_FRAME):
        raise ValueError("Expected a left/front shared-board result in the front color optical frame")
    if left.get("validation_passed") is False:
        raise ValueError("Left/front calibration explicitly failed its independent validation")
    head = right["fixed_cameras"]["head"]
    if (right.get("frame_convention") !=
            "p_base = T_base_camera @ p_camera; coordinates in meters" or
            str(head.get("serial")) != EXPECTED_FRONT_SERIAL or
            head.get("camera_frame_id", FRONT_FRAME) != FRONT_FRAME):
        raise ValueError("Right and left calibrations must use the same front color optical camera")
    hand = left["hand_eye"]
    if (hand.get("arm") != "left" or hand.get("camera_frame_id") != LEFT_FRAME or
            hand.get("transform_convention") !=
            "p_link6 = T_flange_wrist @ p_color_optical; coordinates in meters"):
        raise ValueError("Expected the left-wrist optical-to-link6 hand-eye used by shared-board calibration")
    left_front = _transform(left["T_left_base_camera"])
    right_front = _transform(head["T_base_camera"])
    right_left = _transform(right_front @ np.linalg.inv(left_front))
    source = "explicit left_base_pose" if args.left_base_pose is not None else "shared front camera"
    if args.left_base_pose is None:
        args.left_base_pose = np.r_[right_left[:3, 3],
            Rotation.from_matrix(right_left[:3, :3]).as_euler("xyz", degrees=True)].tolist()
    # Use the embedded snapshot, so later edits to the source hand-eye cannot silently change the chain.
    args.left_wrist_transform = _transform(hand["T_flange_wrist"]).tolist()
    args.frame_calibration = dict(
        left_base_source=source, left_front_path=str(left_path.resolve()),
        right_front_path=str(right_path.resolve()), left_front_status=left.get("status"),
        right_front_status=right.get("status"),
        independent_validation=left.get("independent_validation", False),
        fit_summary=left.get("fit_summary"),
        left_wrist_source="left/front result hand_eye snapshot", left_wrist_sha256=hand.get("sha256"),
        left_wrist_status=hand.get("status"),
        camera_frames={"head": FRONT_FRAME, "left_wrist": LEFT_FRAME})
