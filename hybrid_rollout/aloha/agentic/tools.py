"""Local SDK implementation of the motion and measurement side of HexaShell."""

import json
import math
import time

import httpx
import numpy as np
from scipy.spatial.transform import Rotation

from hexashell.kernel.host import CallFailed, Stop
from hexashell.real.urai.host import UraiHost
from hexashell.real.urai.frames import from_rpy
from hexashell.errors import Refused
from hexashell.vision.overlay import side_by_side
from hexashell.vision.rgbd import spot

from ..tools.actions import checked_chunk, interpolated_targets
from ..tools.depth_geometry import FIXED_TABLE_BASE_Z_M
from ..tools.dual import base_transform, pair_paths, read_arms, transform_pose
from ..tools.gripper_geometry import BOX_EDGES, XACRO, fingertip_feedback
from ..tools.kinematics import forward, inverse
from ..tools.images import StaleCameraInputs
from .trajectory import smooth_goto
from .vision import VIEWS, capture, capture_snapshot
from .gripper import describe_arm, project_grippers, render_grippers


class CameraMotionInterrupted(Exception):
    """A partial motion whose camera input recovered; the host must request replanning."""

    def __init__(self, status):
        self.status = status
        super().__init__(status["execution"]["reason"])


def tcp_offset(z_mm=None):
    """Return the link6 offset in metres. Symmetric opening preserves the tip midpoint."""
    if z_mm is not None:
        return np.array([0., 0., z_mm / 1000])
    joints = np.zeros(6)
    p, r = forward(joints)
    tips = fingertip_feedback(joints, .05)
    return r.inv().apply(np.mean([v["tip_center_base_xyz_m"] for v in tips.values()], axis=0) - p)


class SDKClient:
    def __init__(self, controller, estimator):
        self.controller, self.estimator = controller, estimator
        self.args = controller.args
        self.dual = controller.dual
        self.left_base = base_transform(self.args.left_base_pose) if self.dual else None
        wrist = getattr(self.args, "left_wrist_transform", None)
        self.left_wrist = np.asarray(wrist, float) if self.dual and wrist is not None else None
        self.offset = tcp_offset(self.args.tcp_offset_z_mm)
        self.failure = None
        self.command_count = 0

    def close(self):
        # The caller owns CAN and the ROS executor.
        pass

    def model(self):
        arms = {"right": {"max_opening_mm": 100, "base": np.eye(4).tolist()}}
        world = "right base_link, Z up"
        if self.dual:
            arms["left"] = {"max_opening_mm": 100,
                            "base": None if self.left_base is None else self.left_base.tolist()}
            if self.left_base is None:
                world = "Separate base_link per arm. Camera geometry and table_z apply to right only."
        return dict(name="ALOHA Piper-X SDK/CAN", world=world,
                    table_z=FIXED_TABLE_BASE_Z_M,
                    table_source="manual estimate of the bare table only; measure local supports from current views",
                    arms=arms,
                    tcp_offset_mm=(self.offset*1000).tolist(), cameras=list(VIEWS),
                    max_tcp_translation_m=self.args.max_eef_translation_step,
                    max_rotation_rad=self.args.max_eef_rotation_step,
                    frame_calibration=getattr(self.args, "frame_calibration", None),
                    execution_enabled=bool(self.args.execute), collision_planner=False)

    def feedback(self):
        arm = self.controller.robot.read_state()["right"]
        q = np.r_[arm.joints, arm.width]
        if q.shape != (7,) or not np.isfinite(q).all():
            raise RuntimeError("Invalid right arm feedback")
        return q

    def pose(self, joints):
        p, r = forward(joints)
        return p + r.apply(self.offset), r

    def snapshot(self):
        return read_arms(self.controller.robot) if self.dual else {"right": self.feedback()}

    def arms(self, states):
        result = {}
        for side, q in states.items():
            base = self.left_base if side == "left" else None
            tcp, rot = transform_pose(base, *self.pose(q[:6]))
            result[side] = dict(xyz=tcp.tolist(), rpy_deg=rot.as_euler("xyz", degrees=True).tolist(),
                                joints_deg=np.degrees(q[:6]).tolist(), gripper_mm=float(q[6]*1000))
        return result

    def state(self):
        return {"arms": self.arms(self.snapshot())}

    def plan(self, observation_id, arms, *, planning_only=False, together=False):
        if not arms or not set(arms) <= set(self.model()["arms"]):
            raise CallFailed("NotExecuted", "Requested arm is not connected")
        states = self.snapshot()
        try:
            if not self.dual:
                return self._plan(states["right"], arms["right"], planning_only)
            return self._paired_plan(states, arms, planning_only, together)
        except ValueError as exc:
            if not any(spec["primitive"] == "goto" for spec in arms.values()):
                raise CallFailed("NotExecuted", str(exc)) from exc
            # UraiHost._route consumes planning conflicts to implement auto line/swing fallback.
            req = httpx.Request("POST", "http://sdk.local/preview")
            raise httpx.HTTPStatusError(str(exc), request=req,
                response=httpx.Response(409, request=req, json={"detail": str(exc)})) from exc

    def _paired_plan(self, states, specs, preview, together):
        if all(spec["primitive"] == "wait" for spec in specs.values()):
            return dict(start=states, preview=preview, targets=[],
                        duration_s=max(s["duration_s"] for s in specs.values()))
        if any(spec["primitive"] == "wait" for spec in specs.values()):
            raise ValueError("Wait cannot be mixed with motion")
        plans = {side: self._plan(states[side], spec, preview, side=side, states=states)
                 for side, spec in specs.items()}
        if together:
            ticks = max(len(p["targets"]) for p in plans.values())
            for side, plan in plans.items():
                if len(plan["targets"]) < ticks:
                    plans[side] = self._plan(states[side], specs[side], preview, side=side,
                                             states=states, min_ticks=ticks)
            if any(len(p["targets"]) != ticks for p in plans.values()):
                raise ValueError("Cannot align goto durations within motion limits")
        paths = {side: p["targets"] for side, p in plans.items()}
        samples = pair_paths(paths, states)
        self.dual.send(samples, states, tuple(paths), preview=True)
        return dict(start=states, preview=preview, targets=samples, active=tuple(paths),
                    duration_s=len(samples)/self.args.hz,
                    arms={side: p["arms"][side] for side, p in plans.items()},
                    pose_tolerance=dict(position_mm=3., orientation_deg=2.))

    def _plan(self, q, spec, preview, *, side="right", states=None, min_ticks=0):
        args = self.args
        primitive = spec["primitive"]
        if primitive == "wait":
            return dict(duration_s=spec["duration_s"], targets=[], start=q, preview=preview)
        previous = self.dual.previous.get(side) if self.dual else self.controller.previous_command
        if previous is not None and np.max(abs(q[:6] - previous[:6])) > .05:
            raise ValueError("Measured joints have not settled near the last command")
        hold = previous[6] if previous is not None else q[6]
        grip = spec.get("opening_mm", hold*1000) / 1000
        if not 0 <= grip <= .1:
            raise ValueError("Invalid opening")
        base = self.left_base if side == "left" else None
        pos, rot = self.pose(q[:6])
        if primitive == "goto":
            goal = np.array(spec["xyz"], dtype=float)
            end = Rotation.from_euler("xyz", spec["rpy_deg"], degrees=True)
            if base is not None:
                goal, end = transform_pose(np.linalg.inv(base), goal, end)
        elif primitive == "home":
            goal, end = self.pose(np.radians(spec["joints_deg"]))
        elif primitive == "gripper":
            goal, end = pos, rot
        else:
            raise ValueError("Unknown primitive")
        delta = (rot.inv() * end).as_rotvec()
        distance, angle = np.linalg.norm(goal-pos), np.linalg.norm(delta)
        if (not np.isfinite([distance, angle]).all() or
                distance > args.max_eef_translation_step + 1e-9 or angle > args.max_eef_rotation_step + 1e-9):
            raise ValueError("TCP step exceeds the task card limits. Use intermediate points.")
        speed = spec.get("speed_m_s", args.tcp_speed)
        count = max(1, math.ceil(distance / min(.005, speed*args.waypoint_duration_s)),
                    math.ceil(angle/.05))
        if count > 200:
            raise ValueError("Too many path segments")
        line = spec.get("motion") == "line"
        seed = q[:6]
        targets = []
        if not line:
            if primitive == "goto":
                last = inverse(seed, goal-end.apply(self.offset), end)
            elif primitive == "home":
                last = np.radians(spec["joints_deg"])
            else:
                last = seed
            count = max(count, math.ceil(np.max(abs(last-seed))/.05))
        for i in range(1, count+1):
            t = i/count
            if line:
                orientation = rot * Rotation.from_rotvec(t*delta)
                point = pos + t*(goal-pos)
                seed = inverse(seed, point-orientation.apply(self.offset), orientation)
            else:
                seed = q[:6] + t*(last-q[:6])
            targets.append(np.r_[seed, grip])
        targets = checked_chunk(targets, q, steps=count, max_joint_step=args.max_joint_step,
                                max_gripper_step=args.max_gripper_step)
        sampled = primitive == "goto"
        if self.dual:
            self.dual.check_arm(side, targets, states)
        elif sampled:
            self.controller.check_bounds(targets)
        before = q if previous is None else previous
        if sampled:
            targets = smooth_goto(before, targets, args, min_ticks=min_ticks)
        xyz, times, samples = [pos.tolist()], [0.], []
        for target in targets:
            path = (target,) if sampled else interpolated_targets(
                before, target, duration_s=args.waypoint_duration_s, hz=args.hz,
                max_joint_speed=args.max_joint_speed, max_gripper_speed=args.max_gripper_speed)
            for sample in path:
                tcp, orientation = self.pose(sample[:6])
                if (np.linalg.norm(tcp-pos) > args.max_eef_translation_step + .001 or
                        (rot.inv()*orientation).magnitude() > args.max_eef_rotation_step + .009):
                    raise ValueError("Interpolated motion leaves configured step limits")
                samples.append(sample)
                xyz.append(tcp.tolist())
                times.append((len(xyz)-1)/args.hz)
            before = target
        if self.dual:
            targets = np.asarray(samples)
            if base is not None:
                xyz = (np.asarray(xyz) @ base[:3,:3].T + base[:3,3]).tolist()
        else:
            self.controller.apply(targets, self.command_count, preview=True)
        return dict(duration_s=times[-1], targets=targets, sampled=sampled, start=q, preview=preview,
                    arms={side: dict(xyz=xyz, time_s=times)},
                    pose_tolerance=dict(position_mm=3., orientation_deg=2.))

    def execute(self, plan):
        if self.failure or not self.args.execute or plan["preview"]:
            raise CallFailed("NotExecuted", "SDK execution disabled")
        measured = self.snapshot()
        starts = plan["start"] if self.dual else {"right": plan["start"]}
        if any(not np.allclose(q, measured[side], atol=[.01]*6+[.002], rtol=0)
               for side, q in starts.items()):
            raise CallFailed("NotExecuted", "Feedback changed during planning")
        start = time.monotonic()
        try:
            if len(plan["targets"]):
                if self.dual:
                    self.dual.send(plan["targets"], starts, plan["active"])
                else:
                    self.controller.apply(plan["targets"], self.command_count, sampled=plan["sampled"])
                self.command_count += 1
            else:
                time.sleep(plan["duration_s"])
            result = self.state()
        except StaleCameraInputs as exc:
            elapsed = time.monotonic() - start
            try:
                result = self._recover_camera(exc, elapsed)
            except Exception as recovery_error:
                self.failure = f"{type(recovery_error).__name__}: {recovery_error}"
                raise
            raise CameraMotionInterrupted(result) from exc
        except Exception as exc:
            self.failure = f"{type(exc).__name__}: {exc}"
            raise
        result["execution"] = dict(state="completed", execution_time_s=time.monotonic()-start)
        return result

    def _recover_camera(self, error, elapsed):
        # The paired sender already called pause(); the single sender has no such handler.
        # pause clears software state, not a hardware emergency stop. Never resend the old path.
        if not self.dual:
            self.controller.robot.pause()
        deadline = time.monotonic() + 2.
        while True:
            try:
                if self.controller.node.snapshot(decode_images=False) is not None:
                    break
            except StaleCameraInputs:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Camera inputs did not recover within 2s after motion interruption: {error}")
            time.sleep(.05)
        result = self.state()
        # The next plan must start from live feedback, not the old trajectory's last command.
        if self.dual:
            self.dual.previous.clear()
            self.dual.previous_send = None
        else:
            self.controller.previous_command = None
            self.controller.previous_send = None
        result["execution"] = dict(state="interrupted", reason=str(error),
                                   camera_recovered=True, execution_time_s=elapsed)
        return result


class SDKHost(UraiHost):
    public = UraiHost.public + ("to_world_many", "gripper_geometry")

    def _execute(self, plan, goals=None):
        try:
            return super()._execute(plan, goals)
        except CameraMotionInterrupted as exc:
            status = exc.status
            self.arms = status["arms"]
            self.step += math.ceil(status["execution"]["execution_time_s"] / .04)
            for side, state in self.arms.items():
                self.asked[side] = from_rpy(state["rpy_deg"])
                self.aim[side] = state["rpy_deg"]
            self.record_state(dict(step=self.step, arms=self.arms, execution=status["execution"]))
            self.log(dict(kind="camera_motion_interrupted", **status))
            raise CallFailed("RobotError", "Motion interrupted; it may have partially executed. "
                             f"{status['execution']['reason']}. Fresh camera inputs are available again. "
                             "Remaining trajectory discarded; no motion was automatically retried. "
                             "The last sent hardware command may still finish. "
                             "Inspect fresh images with robot.look() and replan from measured state: "
                             + json.dumps(self.arms)) from None

    def _together(self, specs, plan):
        # Both paths can be resampled directly on the same local SDK clock.
        try:
            return self.client.plan(None, specs, together=True)
        except httpx.HTTPStatusError as exc:
            raise CallFailed("NotExecuted", exc.response.json()["detail"]) from exc

    def refresh(self, cams):
        observations = capture(self.client, cams, self.step)
        self.observations.update(observations)
        for observation in observations.values():
            self.arms = observation.arms
        return {cam: obs.view for cam, obs in observations.items()}

    def to_world(self, cam, xy, *, z=None, pair=None):
        point = super().to_world(cam, xy, z=z, pair=pair)
        if z is None and pair is None:
            self._depth_warning(point, self.observations[self.check_cam(cam)].view)
        return point

    @staticmethod
    def _depth_warning(point, view):
        warning = getattr(view, "depth_warning", None)
        if warning:
            point.warning = warning + ("; " + point.warning if point.warning else "")

    def to_world_many(self, cam, pixels, *, z=None):
        """Return ordered Spots using one capture, depth registration and arm snapshot per call."""
        cam = self.check_cam(cam)
        try:
            pixels = np.asarray(pixels, dtype=float)
        except (TypeError, ValueError):
            raise Refused("to_world_many: pixels must be an N x 2 array of finite (u,v) pairs") from None
        if pixels.shape == (0,):
            return []
        if (pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) > 4096 or
                not np.isfinite(pixels).all()):
            raise Refused("to_world_many: expected at most 4096 finite (u,v) pairs")
        if not len(pixels):
            return []
        views = self.refresh([cam])
        points = [spot(views, cam, xy, z=z) for xy in pixels]
        if z is None:
            for point in points:
                self._depth_warning(point, views[cam])
        return points

    def gripper_geometry(self, arm="right", *, cams=None, render=False, crop=None, zoom=None):
        """Read mesh-based finger geometry and optionally project it on one captured RGB batch."""
        if not isinstance(arm, str) or arm not in ("left", "right", "both"):
            raise Refused("gripper_geometry: arm must be left, right or both")
        connected = self.client.model()["arms"]
        sides = list(connected) if arm == "both" else [arm]
        if any(side not in connected for side in sides):
            raise Refused("gripper_geometry: requested arm is not connected")
        if not isinstance(render, bool):
            raise Refused("gripper_geometry: render must be True or False")
        if cams is None:
            names = ["head"] if render else []
        elif isinstance(cams, str):
            names = list(VIEWS) if cams == "all" else [self.check_cam(cams)]
        elif isinstance(cams, (list, tuple)) and len(cams) <= len(VIEWS):
            names = [self.check_cam(c) for c in cams]
        else:
            raise Refused("gripper_geometry: cams must be a camera name, all, or a list of up to three names")
        names = list(dict.fromkeys(names))
        if render and not names:
            raise Refused("gripper_geometry: render requires at least one camera")
        if crop is not None and (not render or len(names) != 1):
            raise Refused("gripper_geometry: crop requires render=True and exactly one camera")
        if zoom is not None and not render:
            raise Refused("gripper_geometry: zoom requires render=True")

        started = time.monotonic()
        if names:
            observations, states = capture_snapshot(self.client, names, self.step)
            self.observations.update(observations)
        else:
            observations, states = {}, self.client.snapshot()
        self.arms = self.client.arms(states)
        result = dict(
            sample_id=f"gripper-{time.monotonic_ns()}", units="metres",
            query_started_monotonic_s=started, hardware_synchronized=False,
            model=dict(source=XACRO.name, status="model_estimate", contact_pads_calibrated=False,
                       bounds_edges=[list(edge) for edge in BOX_EDGES],
                       tip_outline_definition="Convex boundary of the mesh's distal 1 mm slice"),
            arms={side: describe_arm(self.client, side, states[side]) for side in sides},
            views={}, images_attached=0,
            warnings=["Model geometry is not a measured contact surface or a collision/grasp guarantee. "
                      "Bounds enclose each whole finger; distal outlines are not calibrated contact pads.",
                      "RGB and feedback are grouped reads, not hardware synchronized. "
                      "Use while settled and re-query after motion; visibility and contact are unknown."],
        )
        rendered = []
        for side, geometry in result["arms"].items():
            if geometry["opening_measured_m"] != geometry["opening_model_m"]:
                result["warnings"].append(f"{side}: opening clipped to the model's 0..0.1 m range")
        for cam, observation in observations.items():
            projection = project_grippers(observation.view, result["arms"])
            result["views"][cam] = projection
            if render and projection["status"] == "available":
                image = render_grippers(observation.view, projection, crop=crop, zoom=zoom)
                rendered.append((cam, image))
        if rendered:
            image = rendered[0][1] if len(rendered) == 1 else side_by_side([img for _, img in rendered])
            self.attach("look", image, f"gripper_geometry {result['sample_id']}: "
                        + ", ".join(cam for cam, _ in rendered)
                        + "; MODEL PROJECTION; visibility/contact unknown")
            result["images_attached"] = 1
        result["query_finished_monotonic_s"] = time.monotonic()
        return result

    @property
    def over(self):
        return bool(self.client.failure) or super().over

    def dispatch(self, name, args, kwargs):
        if self.client.failure:
            raise Stop("SDK execution failed. Stop and inspect the arm.")
        if name in ("goto", "home", "gripper", "both", "wait"):
            arm = args[0] if args and name in ("goto", "home", "gripper") else "right"
            if arm not in self.arms and not (name == "home" and arm == "both"):
                raise CallFailed("NotExecuted", "Requested arm is not connected")
            if name == "both" and "left" not in self.arms and (
                    kwargs.get("left") is not None or (args and args[0] is not None)):
                raise CallFailed("NotExecuted", "Left arm is not connected")
            if not self.client.args.execute and not (name == "goto" and kwargs.get("dry_run") is True):
                raise CallFailed("NotExecuted", "Preview only. Use goto('right', ..., dry_run=True).")
        return super().dispatch(name, args, kwargs)
