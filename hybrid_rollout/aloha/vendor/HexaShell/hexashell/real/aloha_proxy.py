"""ALOHA worker proxy. Retain HexaShell signatures and calls with accurate SDK help."""

from functools import wraps

from .urai.proxy import Robot as PiperRobot


def sdk_help(method, description):
    @wraps(method)
    def call(*args, **kwargs):
        return method(*args, **kwargs)

    call.__doc__ = description
    return call


class Robot(PiperRobot):
    """PiPER-X over SDK/CAN. Positions in task card frames, metres, angles in degrees."""

    goto = sdk_help(PiperRobot.goto, """Move the selected TCP or preview with dry_run=True.
        The TCP is the model fingertip midpoint shown on the task card. Use xyz or by in task card frame
        metres and pitch/yaw/roll in degrees. Omitted angles keep the last requested orientation.
        Alternatively hand_by and hand_turn use the last requested hand axes (forward, left, up).
        A line is sampled with IK, swing uses joint interpolation, auto tries line before swing.
        The SDK checks feedback and limits but does not perform URAI collision planning.
        Never infer grasp or task success from sending a command.""")
    both = sdk_help(PiperRobot.both, "Use left/right=dict(...) for connected arms. together aligns two goto motions. No inter-arm collision planner.")
    home = sdk_help(PiperRobot.home, "Return each selected arm to its starting joints within step limits.")
    state = sdk_help(PiperRobot.state, "Connected arms: TCP, angles, joints, gripper feedback and motion budget.")
    wait = sdk_help(PiperRobot.wait, "Hold the current command for n*0.04 seconds, n=1..200.")
    gripper = sdk_help(PiperRobot.gripper, "Selected gripper: open, close or 0..1. Holding is inferred from opening.")
    camera = sdk_help(PiperRobot.camera, "Intrinsics and pose for a calibrated head or right_wrist view.")

    def to_world_many(self, cam, pixels, *, z=None):
        """Measure up to 4096 pixels from one freshly captured RGB-D view.

        pixels: [(u,v), ...] or an N x 2 numpy array. Returns a list of Spots in input order,
        with the same xyz/source/warning/mm_per_px fields as to_world. z optionally specifies
        one known horizontal world plane for all points. Empty input returns []. Missing or
        stale depth returns xyz=None and a warning. Each call refreshes once; there is no cache
        shared with later calls. Use this for grids, outlines and multiple corners instead of
        calling to_world repeatedly. This does not move an arm.
        """
        return self._call("to_world_many", (cam, pixels), dict(z=z))
