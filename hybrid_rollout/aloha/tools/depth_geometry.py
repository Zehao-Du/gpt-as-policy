"""Read-only, candidate fingertip/table clearance from depth and Piper-X geometry."""

import json
from pathlib import Path

import numpy as np

from .gripper_geometry import fingertip_feedback
from .kinematics import forward


EXTRINSICS = (Path(__file__).resolve().parents[1] / "aloha_piperx" / "agx_arm_urdf" /
              "piper_x" / "urdf" / "base_extrinsics.json")
EXPECTED_FRONT_SERIAL = "263122071304"
# Temporary tabletop height in the robot base frame; None restores depth estimation.
FIXED_TABLE_BASE_Z_M = -0.022


def _transform(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6) or
            not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=0.02) or
            np.linalg.det(matrix[:3, :3]) < 0.98):
        raise ValueError("Invalid camera extrinsic matrix")
    return matrix


class CandidateClearanceEstimator:
    """Estimate a horizontal table plane; never use this candidate to command motion."""

    def __init__(self, path=EXTRINSICS, *, wrist_path=None):
        calibration = json.loads(Path(path).read_text(encoding="utf-8"))
        front = calibration["fixed_cameras"]["head"]
        if str(front["serial"]) != EXPECTED_FRONT_SERIAL:
            raise ValueError("Front camera serial does not match the active ALOHA setup")
        if calibration.get("frame_convention") != "p_base = T_base_camera @ p_camera; coordinates in meters":
            raise ValueError("Unexpected camera extrinsic frame convention")
        self.status = calibration.get("status", "unknown")
        self.front = _transform(front["T_base_camera"])
        self.right_wrist = _transform(calibration["T_flange_wrist"])
        self.holdout_max_m = float(calibration.get("holdout_max_translation_m", 0.02))
        if not np.isfinite(self.holdout_max_m) or self.holdout_max_m < 0:
            raise ValueError("Invalid extrinsic holdout error")
        self.wrist_source = "legacy"
        self.wrist_holdout_max_m = None
        if wrist_path is not None:
            wrist = json.loads(Path(wrist_path).read_text(encoding="utf-8"))
            if wrist.get("arm", "right") != "right":
                raise ValueError("Right-wrist clearance requires a right-arm calibration")
            if (wrist.get("frame_convention") != calibration["frame_convention"] or
                    wrist.get("camera_frame_id") != "camera_r_color_optical_frame" or
                    wrist.get("status") != "candidate_independent_board_reposition_checked"):
                raise ValueError("New right-wrist calibration has an unexpected frame or status")
            wrist_holdout = float(wrist["holdout_max_translation_m"])
            if not np.isfinite(wrist_holdout) or wrist_holdout < 0:
                raise ValueError("Invalid new right-wrist holdout error")
            self.right_wrist = _transform(wrist["T_flange_wrist"])
            self.wrist_source = "new"
            self.wrist_holdout_max_m = wrist_holdout
            # Front-camera calibration has not been independently checked.
            self.holdout_max_m = max(self.holdout_max_m, wrist_holdout)
            self.status += "; right_wrist=" + wrist["status"]

    @staticmethod
    def _depth_frame(message, camera_info, scale_m):
        if message is None or camera_info is None or message.encoding != "16UC1":
            return None
        if (message.width < 1 or message.height < 1 or
                camera_info.width != message.width or camera_info.height != message.height or
                message.step < message.width * 2 or
                len(message.data) != message.height * message.step):
            return None
        fx, fy, cx, cy = (camera_info.k[0], camera_info.k[4],
                          camera_info.k[2], camera_info.k[5])
        if not np.isfinite([fx, fy, cx, cy, scale_m]).all() or min(fx, fy, scale_m) <= 0:
            return None
        raw = np.frombuffer(message.data, dtype=np.uint8)
        dtype = ">u2" if message.is_bigendian else "<u2"
        depth = np.frombuffer(raw.reshape(message.height, message.step)[:, :message.width * 2].tobytes(),
                              dtype=dtype).reshape(message.height, message.width)
        return depth, fx, fy, cx, cy

    def to_world(self, camera, u, v, joints, geometry, scale_m):
        """Back-project one pixel from a captured raw depth frame. Candidate only."""
        if camera not in ("front_depth", "right_depth"):
            raise ValueError("Select front_depth or right_depth")
        prefix = camera.removesuffix("_depth")
        frame = self._depth_frame(geometry.get(camera), geometry.get(prefix + "_info"), scale_m)
        extrinsic = self._depth_to_color(geometry.get(camera + "_to_color"))
        if frame is None or extrinsic is None:
            raise ValueError("Missing depth or calibration")
        depth, fx, fy, cx, cy = frame
        if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
            raise ValueError("Pixel outside depth image")
        z = float(depth[v, u]) * scale_m
        if not 0 < z <= 2:
            raise ValueError("Invalid depth")
        transform = self.front
        if prefix == "right":
            position, rotation = forward(joints)
            base_flange = np.eye(4)
            base_flange[:3, :3] = rotation.as_matrix()
            base_flange[:3, 3] = position
            transform = base_flange @ self.right_wrist
        point = transform @ extrinsic @ [(u-cx)*z/fx, (v-cy)*z/fy, z, 1]
        return {"candidate_base_xyz_m": point[:3].tolist(), "depth_m": z}

    @classmethod
    def _depth_points(cls, message, camera_info, scale_m):
        frame = cls._depth_frame(message, camera_info, scale_m)
        if frame is None:
            return None
        depth, fx, fy, cx, cy = frame
        rows = np.arange(int(message.height * 0.28), int(message.height * 0.94), 6)
        cols = np.arange(int(message.width * 0.04), int(message.width * 0.96), 6)
        v, u = np.meshgrid(rows, cols, indexing="ij")
        z = depth[v, u].astype(np.float64) * scale_m
        valid = (z >= 0.12) & (z <= 2.0)
        if valid.sum() < 150:
            return None
        z = z[valid]
        return np.column_stack(((u[valid] - cx) * z / fx,
                                (v[valid] - cy) * z / fy, z))

    @staticmethod
    def _depth_to_color(message):
        if message is None:
            return None
        # librealsense stores its 3x3 rotation in column-major order.
        rotation = np.asarray(message.rotation, dtype=np.float64).reshape((3, 3), order="F")
        translation = np.asarray(message.translation, dtype=np.float64)
        if translation.shape != (3,):
            return None
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = translation
        try:
            return _transform(matrix)
        except ValueError:
            return None

    @classmethod
    def _table_plane(cls, message, camera_info, base_camera, scale_m):
        points = cls._depth_points(message, camera_info, scale_m)
        if points is None:
            return None
        world = points @ base_camera[:3, :3].T + base_camera[:3, 3]
        heights = world[:, 2]
        bins = np.arange(-0.5, 1.01, 0.01)
        counts, edges = np.histogram(heights, bins=bins)
        peak = int(np.argmax(counts))
        centre = (edges[peak] + edges[peak + 1]) / 2
        inliers = np.abs(heights - centre) <= 0.018
        fraction = float(inliers.mean())
        if inliers.sum() < 120 or fraction < 0.22:
            return None
        subset = world[inliers]
        _, _, vh = np.linalg.svd(subset - subset.mean(axis=0), full_matrices=False)
        normal = vh[-1]
        tilt_deg = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1))))
        if tilt_deg > 15:
            return None
        height = float(np.median(subset[:, 2]))
        spread = float(np.median(np.abs(subset[:, 2] - height)))
        if spread > 0.012:
            return None
        return {"table_base_z_m": height, "inlier_fraction": fraction,
                "height_mad_m": spread, "plane_tilt_deg": tilt_deg}

    def estimate(self, joints, opening_m, *, front_depth, front_info,
                 front_depth_to_color=None, right_depth=None, right_info=None,
                 right_depth_to_color=None, depth_scale_m=0.001,
                 fixed_table_base_z_m=FIXED_TABLE_BASE_Z_M):
        """Return a candidate range with explicit uncertainty or an unavailable reason."""
        tips = fingertip_feedback(joints, opening_m)
        lowest = min(value["lowest_surface_base_z_m"] for value in tips.values())
        front_extrinsic = self._depth_to_color(front_depth_to_color)
        right_extrinsic = self._depth_to_color(right_depth_to_color)
        front = (self._table_plane(front_depth, front_info,
                                  self.front @ front_extrinsic, depth_scale_m)
                 if front_extrinsic is not None else None)
        flange_position, flange_rotation = forward(joints)
        base_flange = np.eye(4)
        base_flange[:3, :3] = flange_rotation.as_matrix()
        base_flange[:3, 3] = flange_position
        right = (self._table_plane(right_depth, right_info,
                                   base_flange @ self.right_wrist @ right_extrinsic,
                                   depth_scale_m)
                 if right_extrinsic is not None else None)
        if fixed_table_base_z_m is not None:
            table_z = float(fixed_table_base_z_m)
            if not np.isfinite(table_z):
                raise ValueError("Fixed table height must be finite")
            return {"status": "candidate_only", "calibration_status": self.status,
                    "wrist_extrinsics_source": self.wrist_source,
                    "table_height_source": "fixed_manual",
                    "frame_chain": "robot-model fingertips relative to fixed base-frame table",
                    "table_base_z_m": table_z, "lowest_finger_base_z_m": lowest,
                    "estimated_clearance_m": float(lowest - table_z),
                    "uncertainty_m": max(0.01, self.holdout_max_m + 0.012),
                    "front_plane": front, "right_plane": right}
        if front is None and right is None:
            return {"status": "unavailable", "reason": "no reliable table plane in depth views",
                    "lowest_finger_base_z_m": lowest}
        if front is not None and right is not None and abs(
                front["table_base_z_m"] - right["table_base_z_m"]) > 0.035:
            return {"status": "inconsistent", "reason": "front and right table heights disagree",
                    "front_table_base_z_m": front["table_base_z_m"],
                    "right_table_base_z_m": right["table_base_z_m"],
                    "lowest_finger_base_z_m": lowest}
        # With the validated right-wrist candidate selected, use its table
        # height for the fingertip gap. Keep the front view as a consistency
        # check and fallback if the right table is not visible.
        use_right = right is not None and (front is None or self.wrist_source == "new")
        table_z = right["table_base_z_m"] if use_right else front["table_base_z_m"]
        disagreement = (abs(front["table_base_z_m"] - right["table_base_z_m"])
                        if front is not None and right is not None else 0.0)
        uncertainty = max(0.01, self.holdout_max_m + 0.012 + disagreement / 2)
        return {"status": "candidate_only", "calibration_status": self.status,
                "wrist_extrinsics_source": self.wrist_source,
                "table_height_source": "right_wrist" if use_right else "front",
                "wrist_holdout_max_translation_m": self.wrist_holdout_max_m,
                "frame_chain": "base<-RGB optical<-depth optical",
                "table_base_z_m": table_z, "lowest_finger_base_z_m": lowest,
                "estimated_clearance_m": float(lowest - table_z),
                "uncertainty_m": uncertainty,
                "front_plane": front, "right_plane": right}
