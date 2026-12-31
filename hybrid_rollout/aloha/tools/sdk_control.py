"""Shared right-arm command validation and interpolation for SDK policies."""

import logging
import time

import numpy as np

from .actions import checked_target, interpolated_targets, limited_target


def checked_sdk_command(robot, desired, measured, previous, args):
    """Make one right-only SDK command after feedback, speed, and SDK bounds checks."""
    target = checked_target(desired, measured, max_joint_step=args.max_joint_step,
                            max_gripper_step=args.max_gripper_step)
    full_target = np.zeros(14, dtype=np.float64)
    full_target[7:14] = target
    robot.check_joint_targets(full_target)
    bounded = limited_target(measured if previous is None else previous, target,
        hz=args.hz, max_joint_speed=args.max_joint_speed,
        max_gripper_speed=args.max_gripper_speed)
    checked_target(bounded, measured, max_joint_step=args.max_joint_step,
                   max_gripper_step=args.max_gripper_step)
    command = np.zeros(14, dtype=np.float64)
    command[7:14] = bounded
    robot.check_joint_targets(command)
    return command


class SDKController:
    """Shared SDK validation, interpolation and feedback checks across decisions."""

    def __init__(self, robot, node, args):
        self.robot, self.node, self.args = robot, node, args
        self.dual = None
        if getattr(args, "arms", "right") == "both":
            from .dual import DualController
            self.dual = DualController(robot, node, args)
        self.previous_command = None
        self.previous_send = None

    def check_bounds(self, targets):
        for target in targets:
            full_target = np.zeros(14, dtype=np.float64)
            full_target[7:14] = target
            self.robot.check_joint_targets(full_target)

    def apply(self, targets, step, *, preview=False, sampled=False):
        if self.dual is not None:
            raise ValueError("Dual mode requires a paired plan")
        robot, node, args = self.robot, self.node, self.args
        # Check the whole chunk against firmware limits before the first command.
        self.check_bounds(targets)
        if preview or not args.execute:
            if node.snapshot(decode_images=False) is None:
                raise RuntimeError("Camera inputs disappeared after inference")
            fresh = robot.read_state()["right"]
            feedback = np.r_[fresh.joints, fresh.width]
            checked_sdk_command(robot, targets[0], feedback, None, args)
            for index, target in enumerate(targets):
                logging.info("Chunk %d preview target %d/%d right target %s", step,
                             index + 1, len(targets), np.round(target, 4).tolist())
            return
        # A timed goto is already one complete path, one sample per tick.
        path_count = 1 if sampled else len(targets)
        for index in range(path_count):
            if sampled:
                path = targets
            else:
                target = targets[index]
                if node.snapshot(decode_images=False) is None:
                    raise RuntimeError("Camera inputs disappeared after inference")
                fresh = robot.read_state()["right"]
                feedback = np.r_[fresh.joints, fresh.width]
                checked_target(target, feedback, max_joint_step=args.max_joint_step,
                               max_gripper_step=args.max_gripper_step)
                start = feedback if self.previous_command is None else self.previous_command
                path = interpolated_targets(start, target,
                    duration_s=args.waypoint_duration_s, hz=args.hz,
                    max_joint_speed=args.max_joint_speed,
                    max_gripper_speed=args.max_gripper_speed)
            if self.previous_send is None:
                self.previous_send = time.monotonic()
            for sub_index, waypoint in enumerate(path):
                time.sleep(max(0, 1 / args.hz - (time.monotonic() - self.previous_send)))
                # Re-read feedback before each interpolated physical command.
                if node.snapshot(decode_images=False) is None:
                    raise RuntimeError("Camera inputs disappeared during interpolation")
                fresh = robot.read_state()["right"]
                feedback = np.r_[fresh.joints, fresh.width]
                command = checked_sdk_command(robot, waypoint, feedback,
                                              self.previous_command, args)
                if sampled and not np.allclose(command[7:14], waypoint, atol=1e-10, rtol=0):
                    raise ValueError("Timed goto would require speed clipping")
                if self.previous_command is None:
                    robot.arm(speed_percent=args.speed_percent, gripper_force=1.0,
                              motion_mode="planned")
                robot.send_joint_targets(command)
                self.previous_command = command[7:14].copy()
                self.previous_send = time.monotonic()
                logging.info("Chunk %d waypoint %d/%d interpolation %d/%d sent %s",
                             step, index + 1, path_count, sub_index + 1, len(path),
                             np.round(self.previous_command, 4).tolist())
