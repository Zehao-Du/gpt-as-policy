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
        The TCP uses the task card's tcp_offset_mm in link6. Use xyz or by in task card frame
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

    def gripper_geometry(self, arm="right", *, cams=None, render=False, crop=None, zoom=None):
        """Read model geometry for left, right or both connected grippers, without motion.

        Returns a dict: arms[side] contains frame, tcp_xyz_m, joints_rad,
        opening_measured_m, opening_model_m, approach_direction_xyz, closing_axis_xyz,
        and fingers[name] with tip_center_xyz_m, tip_outline_xyz_m,
        bounds_corners_xyz_m, lowest_surface_xyz_m, highest_surface_xyz_m,
        closing_direction_xyz. All XYZ points and directions use that arm's frame:
        right_base_link when shared, otherwise left_base_link for an uncalibrated left base.
        F1/F2 identify fixed mesh links, never permanently upper/lower fingers.

        With no cams and render=False only feedback is read; no camera is needed.
        cams accepts a camera name, a list or 'all'; supplies views[cam] full-image
        pixel projections, status and warnings. render=True defaults to head and
        attaches at most ONE image, combining requested views side by side. crop
        requires one camera; zoom optionally enlarges. Pixel coordinates always
        refer to the original full image, including when cropped or enlarged.

        One query uses one feedback snapshot and one RGB batch for geometry, camera
        poses and overlays; these are not hardware synchronized. No depth is needed
        for projection. Uncalibrated views/left base are reported, not guessed.
        Bounds are enclosing boxes, distal outlines are mesh estimates, not calibrated
        contact pads. Dashed projections do not establish visibility, contact, clearance
        or holding. Compare with actual fingers and independently verify grasp success.
        """
        return self._call("gripper_geometry", (arm,),
                          dict(cams=cams, render=render, crop=crop, zoom=zoom))

    def __repr__(self):
        return super().__repr__() + " | gripper_geometry, to_world_many"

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
