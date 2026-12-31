"""Time a single goto on the SDK command clock."""

import math

import numpy as np
from scipy.interpolate import PchipInterpolator


def smooth_goto(start, targets, args, *, min_ticks=0):
    """Return one command per tick, excluding start and including the exact goal."""
    knots = np.vstack((start, targets))
    hz = args.hz
    speeds = np.array([args.max_joint_speed] * 6 + [args.max_gripper_speed])
    # Respect the existing minimum waypoint time and give larger moves more time.
    durations = np.maximum(args.waypoint_duration_s,
                           np.max(np.abs(np.diff(knots, axis=0)) / speeds, axis=1))
    times = np.r_[0., np.cumsum(durations)]
    # Shape-preserving cubics keep each joint within its adjacent IK values.
    curve = PchipInterpolator(times / times[-1], knots, axis=0)
    ticks = max(3, min_ticks, math.ceil(times[-1] * hz))
    while ticks <= 10000:
        u = np.arange(1, ticks + 1) / ticks
        # One quintic clock for the whole path, with zero endpoint velocity and acceleration.
        samples = curve(np.clip(u**3 * (10 + u * (-15 + 6*u)), 0., 1.))
        samples[-1] = knots[-1]
        # Include the transitions from and back to rest in the discrete limits.
        padded = np.pad(np.vstack((start, samples)), ((2, 2), (0, 0)), mode="edge")
        velocity = np.diff(padded, axis=0) * hz
        acceleration = np.diff(velocity[:, :6], axis=0) * hz
        jerk = np.diff(acceleration, axis=0) * hz
        stretch = max(np.max(np.abs(velocity) / speeds),
                      math.sqrt(np.max(np.abs(acceleration)) / args.max_joint_acceleration),
                      np.cbrt(np.max(np.abs(jerk)) / args.max_joint_jerk))
        if stretch <= 1:
            return samples
        ticks = max(ticks + 1, math.ceil(ticks * stretch))
    raise ValueError("Smooth goto exceeds 10000 commands")
