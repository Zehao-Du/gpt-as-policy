"""Shared right-arm action constraints and interpolation."""

import numpy as np

MAX_AUTO_ACTION_CHUNK_STEPS = 15


def checked_target(target, feedback, *, max_joint_step=0.15, max_gripper_step=0.11):
    target = np.asarray(target, dtype=np.float64)
    feedback = np.asarray(feedback, dtype=np.float64)
    if target.shape != (7,) or feedback.shape != (7,) or not np.isfinite(target).all() or not np.isfinite(feedback).all():
        raise ValueError("Expected finite seven-position target and feedback")
    if not -0.01 <= target[6] <= 0.11:
        raise ValueError("Gripper target outside supported range")
    target = target.copy()
    target[6] = np.clip(target[6], 0, 0.1)
    if np.max(np.abs(target[:6] - feedback[:6])) > max_joint_step + 1e-9:
        raise ValueError("Joint target too far from feedback")
    if abs(target[6] - feedback[6]) > max_gripper_step + 1e-9:
        raise ValueError("Gripper target too far from feedback")
    return target


def checked_chunk(targets, feedback, *, steps, max_joint_step, max_gripper_step):
    """Validate every absolute waypoint before any action can be executed."""
    targets = np.asarray(targets, dtype=np.float64)
    valid_shape = (targets.ndim == 2 and targets.shape[1] == 7
                   and (targets.shape[0] == steps if steps is not None
                        else 1 <= targets.shape[0] <= MAX_AUTO_ACTION_CHUNK_STEPS))
    if not valid_shape or not np.isfinite(targets).all():
        count = str(steps) if steps is not None else f"1 to {MAX_AUTO_ACTION_CHUNK_STEPS}"
        raise ValueError(f"Expected {count} finite seven-position right-arm targets")
    previous = np.asarray(feedback, dtype=np.float64)
    checked = []
    for target in targets:
        current = checked_target(target, previous, max_joint_step=max_joint_step,
                                 max_gripper_step=max_gripper_step)
        checked.append(current)
        previous = current
    return np.asarray(checked)


def limited_target(previous, desired, *, hz, max_joint_speed, max_gripper_speed):
    previous = np.asarray(previous, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)
    if previous.shape != (7,) or desired.shape != (7,) or not np.isfinite(previous).all() or not np.isfinite(desired).all():
        raise ValueError("Invalid speed limit input")
    if min(hz, max_joint_speed, max_gripper_speed) <= 0:
        raise ValueError("Speed limits and frequency must be positive")
    limit = np.array([max_joint_speed / hz] * 6 + [max_gripper_speed / hz])
    return previous + np.clip(desired - previous, -limit, limit)


def interpolated_targets(start, target, *, duration_s, hz,
                         max_joint_speed, max_gripper_speed):
    """Linearly space a waypoint over at least duration_s and the speed limits."""
    start = np.asarray(start, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (start.shape != (7,) or target.shape != (7,) or
            not np.isfinite(start).all() or not np.isfinite(target).all() or
            not np.isfinite([duration_s, hz, max_joint_speed, max_gripper_speed]).all() or
            min(duration_s, hz, max_joint_speed, max_gripper_speed) <= 0):
        raise ValueError("Invalid interpolation inputs")
    delta = target - start
    intervals = max(1,
        int(np.ceil(duration_s * hz - 1e-9)),
        int(np.ceil(np.max(np.abs(delta[:6])) * hz / max_joint_speed - 1e-9)),
        int(np.ceil(abs(delta[6]) * hz / max_gripper_speed - 1e-9)))
    return start + np.arange(1, intervals + 1)[:, None] / intervals * delta
