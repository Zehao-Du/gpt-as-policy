"""Piper-X flange FK/IK adapted from yimeng's piperx_cartesian_terminal_ros2.py.

The frame is base_link -> link6 flange. Positions are metres and rotations are
rotation vectors in radians. The gripper is handled separately.
"""

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# Piper-X URDF joint origins and limits from yimeng/pi05_1126_ros2_deploy/piperx_common.py.
JOINTS = (
    ((0, 0, .123), (0, 0, 3.1415926), -2.6179938, 2.6179938),
    ((0, 0, 0), (-1.5707963, -3.005806, -3.1415926), 0, 3.1415926),
    ((.28503, 0, 0), (0, 0, 2.8380798), -2.9670597, 0),
    ((.27364, 0, 0), (0, 0, .0806342), -1.553343, 1.553343),
    ((.07466, 0, 0), (-1.5707963, 1.5707963, 0), -1.553343, 1.553343),
    ((0, -.035, 0), (1.5707963, 0, 0), -math.radians(165), math.radians(165)),
)
LOWER = np.array([item[2] for item in JOINTS])
UPPER = np.array([item[3] for item in JOINTS])
ORIGINS = tuple((np.array(xyz), Rotation.from_euler("xyz", rpy))
                for xyz, rpy, _, _ in JOINTS)
MAX_RADIUS = sum(np.linalg.norm(xyz) for xyz, _ in ORIGINS)


def forward(joints):
    """Return the flange's base-frame position and orientation."""
    joints = np.asarray(joints, dtype=np.float64)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError("Expected six finite Piper-X joint angles")
    position = np.zeros(3)
    rotation = Rotation.identity()
    for angle, (translation, fixed) in zip(joints, ORIGINS):
        position += rotation.apply(translation)
        rotation = rotation * fixed * Rotation.from_rotvec([0, 0, angle])
    return position, rotation


def inverse(seed_joints, goal_position, goal_rotation):
    """Solve a nearby joint state within Piper-X limits; require 1 mm / 0.5° accuracy."""
    seed_joints = np.asarray(seed_joints, dtype=np.float64)
    goal_position = np.asarray(goal_position, dtype=np.float64)
    if (seed_joints.shape != (6,) or goal_position.shape != (3,)
            or not np.isfinite(seed_joints).all() or not np.isfinite(goal_position).all()
            or not isinstance(goal_rotation, Rotation)):
        raise ValueError("Invalid Piper-X IK input")
    if np.linalg.norm(goal_position) > MAX_RADIUS + .001:
        raise ValueError("Flange target is outside the Piper-X reach bound")

    def residual(joints):
        position, rotation = forward(joints)
        return np.r_[position - goal_position,
                     .15 * (goal_rotation.inv() * rotation).as_rotvec()]

    middle = (LOWER + UPPER) / 2
    for seed in (seed_joints, .8 * seed_joints + .2 * middle, middle):
        solution = least_squares(residual, np.clip(seed, LOWER + 1e-8, UPPER - 1e-8),
                                 bounds=(LOWER, UPPER), max_nfev=140,
                                 ftol=1e-11, xtol=1e-11, gtol=1e-11)
        position, rotation = forward(solution.x)
        if (np.linalg.norm(position - goal_position) <= .001
                and (rotation.inv() * goal_rotation).magnitude() <= math.radians(.5)):
            return solution.x
    raise ValueError("No Piper-X joint solution within 1 mm / 0.5 deg and joint limits")


def flange_feedback(joints, gripper):
    position, rotation = forward(joints)
    return np.r_[position, rotation.as_rotvec(), gripper]


def check_sdk_model(joints, sdk_pose):
    """Reject EEF control if the copied URDF model disagrees with the live SDK FK."""
    sdk_pose = np.asarray(sdk_pose, dtype=np.float64)
    if sdk_pose.shape != (6,) or not np.isfinite(sdk_pose).all():
        raise ValueError("SDK returned an invalid flange pose")
    position, rotation = forward(joints)
    sdk_rotation = Rotation.from_euler("xyz", sdk_pose[3:])
    distance = np.linalg.norm(position - sdk_pose[:3])
    angle = (rotation.inv() * sdk_rotation).magnitude()
    if distance > .012 or angle > math.radians(4):
        raise ValueError(f"Piper-X kinematics disagree with SDK FK by {distance * 1000:.1f} mm / "
                         f"{math.degrees(angle):.1f} deg; EEF control is disabled")


def decode_eef_chunk(targets, feedback, *, mode, steps, max_translation_step,
                     max_rotation_step, max_joint_step, max_gripper_step):
    """Decode an entire EEF chunk to absolute joints before any command is sent."""
    from .actions import MAX_AUTO_ACTION_CHUNK_STEPS, checked_chunk

    targets = np.asarray(targets, dtype=np.float64)
    valid_length = (targets.ndim == 2 and targets.shape[1] == 7 and
                    (targets.shape[0] == steps if steps is not None else
                     1 <= targets.shape[0] <= MAX_AUTO_ACTION_CHUNK_STEPS))
    if not valid_length or not np.isfinite(targets).all():
        count = str(steps) if steps is not None else f"1 to {MAX_AUTO_ACTION_CHUNK_STEPS}"
        raise ValueError(f"Expected {count} finite seven-position EEF targets")
    if mode not in ("abs_eef", "rel_eef"):
        raise ValueError("Invalid EEF output mode")
    feedback = np.asarray(feedback, dtype=np.float64)
    if feedback.shape != (7,) or not np.isfinite(feedback).all():
        raise ValueError("Invalid right-arm feedback")
    anchor_position, anchor_rotation = forward(feedback[:6])
    previous_position, previous_rotation = anchor_position, anchor_rotation
    previous_joints = feedback[:6]
    joint_targets = []
    for row in targets:
        if not 0 <= row[6] <= .1:
            raise ValueError("EEF gripper target outside 0 to 0.1 m")
        if mode == "abs_eef":
            goal_position = row[:3]
            goal_rotation = Rotation.from_rotvec(row[3:6])
        else:
            goal_position = anchor_position + anchor_rotation.apply(row[:3])
            goal_rotation = anchor_rotation * Rotation.from_rotvec(row[3:6])
        if np.linalg.norm(goal_position - previous_position) > max_translation_step + 1e-9:
            raise ValueError("EEF translation step exceeds limit")
        if (previous_rotation.inv() * goal_rotation).magnitude() > max_rotation_step + 1e-9:
            raise ValueError("EEF rotation step exceeds limit")
        joints = inverse(previous_joints, goal_position, goal_rotation)
        joint_targets.append(np.r_[joints, row[6]])
        previous_position, previous_rotation, previous_joints = goal_position, goal_rotation, joints
    return checked_chunk(joint_targets, feedback, steps=steps,
                         max_joint_step=max_joint_step, max_gripper_step=max_gripper_step)
