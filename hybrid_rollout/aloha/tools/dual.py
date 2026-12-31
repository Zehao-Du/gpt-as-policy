"""Paired PiPER-X commands. SDK order is always left[7], right[7]."""

import logging
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .actions import checked_target, interpolated_targets
from .sdk_robot import SIDES


def base_transform(pose):
    """Left base in right base coordinates. None means two independent local frames."""
    if pose is None:
        return None
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("Expected left base x y z (m) roll pitch yaw (deg)")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", pose[3:], degrees=True).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def transform_pose(matrix, position, rotation):
    if matrix is None:
        return position, rotation
    r = Rotation.from_matrix(matrix[:3, :3])
    return r.apply(position) + matrix[:3, 3], r * rotation


def read_arms(robot):
    states = robot.read_state()
    feedback = {}
    for side in SIDES:
        arm = states[side]
        q = np.r_[arm.joints, arm.width]
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError(f"Invalid {side} arm feedback")
        feedback[side] = q
    return feedback


def linear_path(start, target, args):
    return interpolated_targets(start, target, duration_s=args.waypoint_duration_s,
                                hz=args.hz, max_joint_speed=args.max_joint_speed,
                                max_gripper_speed=args.max_gripper_speed)


def synchronized_chunk(start, targets, args):
    """Align corresponding Direct rows, stretching the shorter move to the same tick."""
    segments = []
    before = np.concatenate([start[s] for s in SIDES])
    for row in targets:
        ticks = max(len(linear_path(before[i:i+7], row[i:i+7], args)) for i in (0, 7))
        segments.append(np.linspace(before, row, ticks + 1)[1:])
        before = row
    return np.vstack(segments)


def pair_paths(paths, start):
    """Align independent HexaShell motions. Hold the first arm to finish at its goal."""
    ticks = max(map(len, paths.values()))
    columns = []
    for side in SIDES:
        path = paths.get(side, start[side][None, :])
        columns.append(np.pad(path, ((0, ticks-len(path)), (0, 0)), mode="edge"))
    return np.hstack(columns)


class DualController:
    """Check both arms before enabling either, then send one 14-vector per tick."""

    def __init__(self, robot, node, args):
        self.robot, self.node, self.args = robot, node, args
        self.previous = {}
        self.previous_send = None

    def check_arm(self, side, targets, start):
        self.robot.check_joint_targets(pair_paths({side: targets}, start))

    def apply_chunk(self, targets, states):
        self.robot.check_joint_targets(targets)
        active = [side for i, side in enumerate(SIDES)
                  if not np.allclose(targets[:, 7*i:7*i+7], states[side], atol=1e-4, rtol=0)]
        if not active:
            return
        anchors = {s: self.previous.get(s, states[s]) if s in active else states[s] for s in SIDES}
        samples = synchronized_chunk(anchors, targets, self.args)
        self.send(samples, states, active)

    def _check(self, samples, start, active):
        if not active or not set(active) <= set(SIDES):
            raise ValueError("Invalid active arms")
        if samples.ndim != 2 or samples.shape[1] != 14 or not len(samples) or not np.isfinite(samples).all():
            raise ValueError("Expected finite paired samples")
        self.robot.check_joint_targets(samples)
        args = self.args
        limit = np.array([args.max_joint_speed]*6 + [args.max_gripper_speed]) / args.hz
        for i, side in enumerate(SIDES):
            if side not in active:
                continue
            path = samples[:, 7*i:7*i+7]
            previous = self.previous.get(side, start[side])
            if np.any(abs(np.diff(np.vstack([previous, path]), axis=0)) > limit + 1e-9):
                raise ValueError(f"{side} trajectory exceeds speed limits")
            checked_target(path[0], start[side], max_joint_step=args.max_joint_step,
                           max_gripper_step=args.max_gripper_step)

    def send(self, samples, start, active, *, preview=False):
        args = self.args
        self._check(samples, start, active)
        if preview or not args.execute:
            logging.info("Paired preview %s, %d ticks, final %s", tuple(active), len(samples),
                         samples[-1].round(5).tolist())
            return
        only = next(iter(active)) if len(active) == 1 else None
        try:
            for index, command in enumerate(samples):
                if self.previous_send is not None:
                    time.sleep(max(0., 1/args.hz - (time.monotonic()-self.previous_send)))
                if self.node.snapshot(decode_images=False) is None:
                    raise RuntimeError("Camera inputs disappeared during paired motion")
                measured = read_arms(self.robot)
                for i, side in enumerate(SIDES):
                    if index == 0 and not np.allclose(measured[side], start[side],
                                                      atol=[.01]*6+[.002], rtol=0):
                        raise ValueError(f"{side} feedback changed during planning")
                    if side in active:
                        checked_target(command[7*i:7*i+7], measured[side],
                                       max_joint_step=args.max_joint_step,
                                       max_gripper_step=args.max_gripper_step)
                if self.previous_send is None:
                    self.robot.arm(speed_percent=args.speed_percent, gripper_force=1., motion_mode="planned")
                self.robot.send_joint_targets(command, only_side=only)
                self.previous_send = time.monotonic()
                for i, side in enumerate(SIDES):
                    if side in active:
                        self.previous[side] = command[7*i:7*i+7].copy()
        except BaseException:
            self.robot.pause()
            self.previous_send = None
            raise
