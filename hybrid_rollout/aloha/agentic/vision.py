"""Adapt captured ROS frames to HexaShell RGB-D views without treating RGB as depth."""

import time

import numpy as np
from hexashell.errors import Refused
from hexashell.real.urai.observation import Observation, robot_pixels
from hexashell.vision.cameras import Camera
from hexashell.vision.rgbd import DepthView

from ..tools.depth_geometry import CandidateClearanceEstimator
from ..tools.gripper_geometry import fingertip_feedback
from ..tools.kinematics import ORIGINS, forward
from scipy.spatial.transform import Rotation


VIEWS = {"head": ("front", 0), "left_wrist": ("left", 1), "right_wrist": ("right", 2)}


def align_depth(data, prefix, k, shape, scale):
    """Depth camera -> colour optical frame, keeping the nearest sample at each RGB pixel."""
    depth = np.full(shape, np.inf, np.float32)
    frame = CandidateClearanceEstimator._depth_frame(
        data.get(prefix + "_depth"), data.get(prefix + "_info"), scale)
    transform = CandidateClearanceEstimator._depth_to_color(data.get(prefix + "_depth_to_color"))
    if frame is not None and transform is not None:
        raw, fx, fy, cx, cy = frame
        v, u = np.nonzero(raw)
        z = raw[v, u].astype(float) * scale
        xyz = np.column_stack(((u-cx)*z/fx, (v-cy)*z/fy, z))
        rgb = xyz @ transform[:3, :3].T + transform[:3, 3]
        rgb = rgb[rgb[:, 2] > 0]
        uvz = rgb @ k.T
        x, y = np.rint(uvz[:, :2] / uvz[:, 2:]).astype(int).T
        valid = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
        np.minimum.at(depth, (y[valid], x[valid]), rgb[valid, 2])
    depth[~np.isfinite(depth)] = np.nan
    return depth


def capsules(q, *, side="right", base=None):
    """Approximate an arm in the shared world for depth masking, never path clearance."""
    points = [np.zeros(3)]
    r = Rotation.identity()
    for angle, (offset, fixed) in zip(q, ORIGINS):
        points.append(points[-1] + r.apply(offset))
        r = r * fixed * Rotation.from_rotvec([0, 0, angle])
    links = [dict(a=a, b=b, radius_m=.035) for a, b in zip(points, points[1:])
             if np.linalg.norm(b-a) > .001]
    for tip in fingertip_feedback(q[:6], q[6]).values():
        links.append(dict(a=points[-1], b=tip["tip_center_base_xyz_m"], radius_m=.009))
    if base is not None:
        links = [dict(a=base[:3, :3] @ link["a"] + base[:3, 3],
                      b=base[:3, :3] @ link["b"] + base[:3, 3],
                      radius_m=link["radius_m"]) for link in links]
    return {side: links}


def wrist_pose(joints, mount, base=None):
    pos, rot = forward(joints[:6])
    flange = np.eye(4)
    flange[:3, :3], flange[:3, 3] = rot.as_matrix(), pos
    pose = flange @ mount
    return pose if base is None else base @ pose


class Uncalibrated:
    def __getattr__(self, name):
        raise Refused("Camera has no calibrated pose or RGB intrinsics. Use image/look without world marks.")


def capture(client, cams, step):
    return capture_snapshot(client, cams, step)[0]


def capture_snapshot(client, cams, step):
    """Return views and the single joint/opening snapshot used to build them.

    This groups reads, without claiming hardware synchronization of RGB and CAN.
    """
    data = {}
    frames = client.controller.node.snapshot(geometry=data)
    if frames is None:
        raise RuntimeError("Missing camera frames")
    states = client.snapshot()
    q = states["right"]
    arms = client.arms(states)
    rig = client.estimator
    robot_links = capsules(q)
    if client.dual and client.left_base is not None:
        robot_links.update(capsules(states["left"], side="left", base=client.left_base))
    views = {}
    timestamp = time.monotonic()
    for cam in cams:
        prefix, index = VIEWS[cam]
        image = frames[index]
        shape = image.shape[:2]
        height, width = shape
        info = data.get(prefix + "_rgb_info")
        pose = None
        if rig and cam == "head":
            pose = rig.front
        if rig and cam == "right_wrist":
            pose = wrist_pose(q, rig.right_wrist)
        if cam == "left_wrist" and client.left_base is not None and client.left_wrist is not None:
            pose = wrist_pose(states["left"], client.left_wrist, client.left_base)
        camera = Uncalibrated()
        depth = np.full(shape, np.nan, np.float32)
        mask = np.zeros(shape, bool)
        if pose is not None and info and (info.width, info.height) == (width, height):
            calibration = getattr(client.args, "frame_calibration", None)
            expected = calibration["camera_frames"].get(cam) if calibration else None
            if expected and getattr(getattr(info, "header", None), "frame_id", None) != expected:
                raise Refused(f"{cam} CameraInfo must use the calibrated frame {expected}")
            k = np.asarray(info.k, float).reshape(3, 3)
            if np.isfinite(k).all() and min(k[0, 0], k[1, 1]) > 0:
                camera = Camera.from_cv(cam, k, pose, width, height)
                depth = align_depth(data, prefix, k, shape, client.args.depth_scale_m)
                mask = robot_pixels(depth, k, pose, robot_links)
        uid = f"{timestamp}-{cam}"
        view = DepthView(cam, image, depth, camera, mask, step=step, frame_id=uid)
        view.depth_warning = data.get("depth_status", {}).get(prefix + "_depth")
        # Retain RGB distortion for raw-image model overlays; depth registration
        # and existing point-query semantics are unchanged.
        view.rgb_distortion = dict(model=getattr(info, "distortion_model", ""),
                                   coefficients=list(getattr(info, "d", [])))
        views[cam] = Observation(uid, timestamp, view, arms)
    return views, states
