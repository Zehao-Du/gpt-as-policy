"""Direct action generation and hybrid GPT review."""

import base64
from collections import deque
import io
import json
import urllib.error
import urllib.request
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from ..tools.actions import MAX_AUTO_ACTION_CHUNK_STEPS, checked_chunk
from ..tools.codex_transport import output_json
from ..tools.configuration import DEFAULT_CODEX_HOME, DEFAULT_GPT_BASE_URL, DEFAULT_GPT_MODEL, DEFAULT_GPT_PROXY

PIPER_X_URDF = (Path(__file__).resolve().parents[1] / "aloha_piperx" / "agx_arm_urdf" /
                "piper_x" / "urdf" / "piper_x_description.urdf")


def piper_x_urdf_description():
    """Extract the base-to-flange joint chain from the packaged Piper-X URDF."""
    root = ET.parse(PIPER_X_URDF).getroot()
    if root.get("name") != "piper_x":
        raise ValueError("Expected a Piper-X URDF")
    joints_by_name = {joint.get("name"): joint for joint in root.findall("joint")}
    joints = []
    parent_link = "base_link"
    for index in range(1, 7):
        name = f"joint{index}"
        joint = joints_by_name.get(name)
        if joint is None or joint.get("type") != "revolute":
            raise ValueError(f"Piper-X URDF missing revolute {name}")
        parent = joint.find("parent")
        child = joint.find("child")
        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        if any(item is None for item in (parent, child, origin, axis, limit)):
            raise ValueError(f"Incomplete Piper-X URDF {name}")
        child_link = f"link{index}"
        if parent.get("link") != parent_link or child.get("link") != child_link:
            raise ValueError(f"Unexpected Piper-X URDF chain at {name}")
        xyz = [float(value) for value in origin.get("xyz", "").split()]
        rpy = [float(value) for value in origin.get("rpy", "").split()]
        axis_xyz = [float(value) for value in axis.get("xyz", "").split()]
        lower = float(limit.get("lower"))
        upper = float(limit.get("upper"))
        if (len(xyz) != 3 or len(rpy) != 3 or len(axis_xyz) != 3 or
                not np.isfinite(xyz + rpy + axis_xyz + [lower, upper]).all() or
                lower >= upper):
            raise ValueError(f"Invalid Piper-X URDF geometry or limits at {name}")
        joints.append({"name": name, "parent": parent_link, "child": child_link,
                       "origin_xyz_m": xyz, "origin_rpy_rad": rpy,
                       "axis_xyz": axis_xyz, "lower_rad": lower, "upper_rad": upper})
        parent_link = child_link
    return {"source": PIPER_X_URDF.name, "base_link": "base_link",
            "end_link": "link6", "joints": joints}


def observation(front, wrist, left, right, prompt):
    """Use the right-arm checkpoint mapping from openpi/examples/aloha_piperx."""
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    if left.shape != (7,) or right.shape != (7,) or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Expected finite seven-position feedback for both arms")
    from openpi_client import image_tools

    def policy_image(rgb):
        return np.moveaxis(image_tools.resize_with_pad(rgb, 224, 224), -1, 0)

    return {"images": {"cam_high": policy_image(front),
                       "cam_right_wrist": policy_image(wrist)},
            "state": np.concatenate((np.zeros(7, dtype=np.float32), right)),
            "prompt": prompt}


def _image_data(rgb):
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    image.thumbnail((512, 512))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_review(response, proposed, *, max_correction=0.05):
    """A GPT correction cannot move farther than a small joint/gripper delta."""
    if response.get("status") != "completed":
        raise ValueError(f"GPT response status: {response.get('status')}")
    pieces = [part["text"] for item in response.get("output", [])
              if item.get("type") == "message" for part in item.get("content", [])
              if part.get("type") == "output_text"]
    if len(pieces) != 1:
        raise ValueError("Expected one GPT JSON output")
    decision = json.loads(pieces[0])
    if set(decision) != {"decision", "right_target"}:
        raise ValueError("Unexpected GPT decision fields")
    proposed = np.asarray(proposed, dtype=np.float64)
    target = np.asarray(decision["right_target"], dtype=np.float64)
    if proposed.shape != (7,) or target.shape != (7,) or not np.isfinite(target).all():
        raise ValueError("Invalid GPT target")
    if decision["decision"] == "accept":
        if not np.allclose(target, proposed, atol=1e-4, rtol=0):
            raise ValueError("Accept decision changed proposed target")
        return proposed.copy(), "accept"
    if decision["decision"] != "correct":
        raise ValueError("Invalid GPT decision")
    if np.max(np.abs(target - proposed)) > max_correction:
        raise ValueError("GPT correction exceeds permitted deviation")
    return target, "correct"


class GPTDirectPolicy:
    """Ask GPT for a bounded chunk of absolute right-arm targets."""

    def __init__(self, key_file, *, model=DEFAULT_GPT_MODEL, base_url=DEFAULT_GPT_BASE_URL,
                 proxy_url=None, trace_store=None, timeout=60,
                 max_joint_step=0.05, max_gripper_step=0.01, reasoning_effort="xhigh",
                 action_chunk_steps=3, output_mode="abs_joint",
                 max_eef_translation_step=0.005, max_eef_rotation_step=0.05,
                 control_hz=30, waypoint_duration_s=0.1,
                 observation_history=1, gpt_can_stop=True,
                 use_depth=False, right_depth_near_m=0.05, right_depth_far_m=0.45,
                 task_type="red_cube_frame", transport_mode="api", dual=False, left_base_pose=None,
                 codex_home=DEFAULT_CODEX_HOME, codex_model=None, codex_http_proxy=None,
                 codex_all_proxy=None, demonstration_path=None, demonstration_depth=False):
        if action_chunk_steps is not None and (type(action_chunk_steps) is not int or action_chunk_steps < 1):
            raise ValueError("action_chunk_steps must be a positive integer or None")
        if output_mode not in ("abs_joint", "abs_eef", "rel_eef"):
            raise ValueError("output_mode must be abs_joint, abs_eef, or rel_eef")
        from ..tools.tasks import TASK_PROMPTS
        if task_type not in TASK_PROMPTS:
            raise ValueError("Invalid ALOHA task type")
        if (not np.isfinite(max_eef_translation_step) or not np.isfinite(max_eef_rotation_step)
                or min(max_eef_translation_step, max_eef_rotation_step) <= 0):
            raise ValueError("EEF step limits must be positive")
        if not np.isfinite(control_hz) or control_hz <= 0:
            raise ValueError("control_hz must be positive")
        if not np.isfinite(waypoint_duration_s) or waypoint_duration_s <= 0:
            raise ValueError("waypoint_duration_s must be positive")
        if type(observation_history) is not int or observation_history < 1:
            raise ValueError("observation_history must be a positive integer")
        if type(gpt_can_stop) is not bool:
            raise ValueError("gpt_can_stop must be a boolean")
        if type(use_depth) is not bool:
            raise ValueError("use_depth must be a boolean")
        if type(demonstration_depth) is not bool or (demonstration_depth and not demonstration_path):
            raise ValueError("demonstration_depth requires a demonstration_path")
        if demonstration_depth and not use_depth:
            raise ValueError("demonstration_depth requires use_depth for a shared depth legend")
        if (not np.isfinite(right_depth_near_m) or not np.isfinite(right_depth_far_m)
                or right_depth_near_m <= 0 or right_depth_far_m <= right_depth_near_m):
            raise ValueError("Invalid right depth display range")
        self.transport = GPTReviewer(key_file, model=model, base_url=base_url,
                                     proxy_url=proxy_url, trace_store=trace_store, timeout=timeout,
                                     reasoning_effort=reasoning_effort,
                                     transport_mode=transport_mode, codex_home=codex_home, codex_model=codex_model,
                                     codex_http_proxy=codex_http_proxy,
                                     codex_all_proxy=codex_all_proxy)
        self.max_joint_step = max_joint_step
        self.max_gripper_step = max_gripper_step
        self.action_chunk_steps = action_chunk_steps
        self.output_mode = output_mode
        self.robot_description = (piper_x_urdf_description()
                                  if output_mode == "abs_joint" else None)
        from ..tools.gripper_geometry import gripper_description
        self.gripper_description = gripper_description()
        self.max_eef_translation_step = max_eef_translation_step
        self.max_eef_rotation_step = max_eef_rotation_step
        self.control_hz = control_hz
        self.waypoint_duration_s = waypoint_duration_s
        self.history = deque(maxlen=observation_history)
        self.dual = dual
        if dual:
            from ..tools.dual import base_transform
            self.left_base = base_transform(left_base_pose)
            self.left_history = deque(maxlen=observation_history)
            self.left_hold = self.left_last = self.left_attempt = None
        self.gpt_can_stop = gpt_can_stop
        self.use_depth = use_depth
        self.task_type = task_type
        self.right_depth_near_m = right_depth_near_m
        self.right_depth_far_m = right_depth_far_m
        self.last_stop_reason = None
        self.last_action_reason = None
        self.pending_grasp_attempt = None
        self.last_grasp_status = None
        self.last_table_relation = None
        self.last_executed_gripper_target_m = None
        self.gripper_hold_target_m = None
        self.reference_demonstration = None
        if demonstration_path:
            from .demonstration import load_reference
            self.reference_demonstration = load_reference(demonstration_path,
                task_type=task_type, encode_image=_image_data, include_depth=demonstration_depth,
                right_depth_near_m=right_depth_near_m, right_depth_far_m=right_depth_far_m)

    def record_executed_chunk(self, start_feedback, targets):
        """Remember executed gripper targets and mark large closes for assessment."""
        left_closed = False
        if self.dual:
            opening = float(start_feedback[6])
            self.left_last, self.left_hold = self._grip_targets(
                opening, targets[:, 6], self.left_last, self.left_hold)
            if self.left_last <= opening - .015:
                self.left_attempt = dict(opening_before_m=opening, commanded_opening_m=self.left_last)
                left_closed = True
            start_feedback, targets = start_feedback[7:], targets[:, 7:]
        start_width = float(np.asarray(start_feedback)[6])
        targets = np.asarray(targets)
        self.last_executed_gripper_target_m, self.gripper_hold_target_m = self._grip_targets(
            start_width, targets[:, 6], self.last_executed_gripper_target_m, self.gripper_hold_target_m)
        end_width = self.last_executed_gripper_target_m
        if end_width <= start_width - 0.015:
            self.pending_grasp_attempt = {
                "opening_before_m": start_width,
                "commanded_opening_m": end_width,
            }
            return True
        return left_closed

    @staticmethod
    def _grip_targets(opening, widths, last, hold):
        previous = opening if last is None else last
        for width in widths:
            if width < previous - 1e-6:
                hold = float(width)
            elif width > previous + 1e-6:
                hold = None
            previous = float(width)
        return previous, hold

    def infer(self, front, wrist, feedback, prompt, *, left=None, left_feedback=None,
              front_depth=None, left_depth=None, wrist_depth=None,
              depth_clearance=None):
        feedback = np.asarray(feedback, dtype=np.float64)
        if feedback.shape != (7,) or not np.isfinite(feedback).all():
            raise ValueError("Invalid right-arm feedback")
        depth_views = (front_depth, left_depth, wrist_depth)
        if self.use_depth and (left is None or any(view is None for view in depth_views)):
            raise ValueError("Left RGB and all three depth images are required when use_depth is enabled")
        if not self.use_depth and any(view is not None for view in depth_views):
            raise ValueError("Depth image supplied while use_depth is disabled")
        eef_feedback = None
        if self.output_mode != "abs_joint":
            from ..tools.kinematics import flange_feedback
            eef_feedback = flange_feedback(feedback[:6], feedback[6]).tolist()
        from ..tools.gripper_geometry import fingertip_feedback
        fingertips = fingertip_feedback(feedback[:6], feedback[6])
        images = {"front_rgb": np.asarray(front).copy()}
        if left is not None:
            images["left_rgb"] = np.asarray(left).copy()
        images["right_rgb"] = np.asarray(wrist).copy()
        if self.use_depth:
            for name, view in zip(("front_depth", "left_depth", "right_depth"), depth_views):
                images[name] = np.asarray(view).copy()
        grasp_attempt = None
        if self.pending_grasp_attempt is not None:
            grasp_attempt = {**self.pending_grasp_attempt,
                             "measured_opening_after_m": float(feedback[6]),
                             "aperture_hint": ("nearly_closed_possible_miss"
                                               if feedback[6] <= 0.01 else "inconclusive")}
        extra = {}
        if self.dual:
            from ..tools.dual import transform_pose
            from ..tools.kinematics import forward
            left_feedback = np.asarray(left_feedback, dtype=float)
            if left_feedback.shape != (7,) or not np.isfinite(left_feedback).all():
                raise ValueError("Invalid left-arm feedback")
            pose = None
            if self.output_mode != "abs_joint":
                p, r = transform_pose(self.left_base, *forward(left_feedback[:6]))
                pose = np.r_[p, r.as_rotvec(), left_feedback[6]].tolist()
            self.left_history.append(dict(left_feedback=left_feedback.tolist(), left_eef_feedback=pose,
                left_fingertips_base=fingertip_feedback(left_feedback[:6], left_feedback[6])))
            extra = dict(self.left_history[-1], arms="both",
                         left_base_in_right=None if self.left_base is None else self.left_base.tolist(),
                         left_gripper_hold_target_m=self.left_hold,
                         left_last_executed_gripper_target_m=self.left_last,
                         left_previous_grasp_attempt=(dict(self.left_attempt,
                             measured_opening_after_m=float(left_feedback[6])) if self.left_attempt else None))
        self.history.append((images, feedback.tolist(), eef_feedback, fingertips))
        observations = [{"right_feedback": state, "right_eef_feedback": pose,
                         "right_fingertips_base": tips}
                        for _, state, pose, tips in self.history]
        if self.dual:
            for observation, left_state in zip(observations, self.left_history):
                observation.update(left_state)
        images_per_observation = list(images)
        content = [{"type": "input_text", "text": json.dumps({
            **extra, "task": prompt, "output_mode": self.output_mode,
            "right_feedback": feedback.tolist(), "right_eef_feedback": eef_feedback,
            "right_fingertips_base": fingertips,
            "observations_oldest_to_newest": observations,
            "images_per_observation": images_per_observation,
            "piper_x_urdf": self.robot_description,
            "piper_x_gripper": self.gripper_description,
            "previous_grasp_attempt": grasp_attempt,
            "last_executed_gripper_target_m": self.last_executed_gripper_target_m,
            "gripper_hold_target_m": self.gripper_hold_target_m,
            "depth_clearance_estimate": depth_clearance,
            "depth_legend": (f"front/left: white=0.15 m or nearer, black=1.0 m or farther; "
                             f"right: white={self.right_depth_near_m:g} m or nearer, "
                             f"black={self.right_depth_far_m:g} m or farther; magenta=invalid; "
                             "depth views are not pixel-aligned with RGB")
                            if self.use_depth else None})}]
        for old_images, _, _, _ in self.history:
            for image in old_images.values():
                content.append({"type": "input_image", "image_url": _image_data(image),
                                "detail": "low"})
        if self.reference_demonstration is not None:
            from .demonstration import append_reference
            append_reference(content, self.reference_demonstration,
                             observations=len(self.history), views=images_per_observation)
        from .prompting import direct_instructions
        properties = {
            "action_reason": {"type": "string"},
            "right_targets": {"type": "array", "items": {"type": "array",
                "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
                "minItems": self.action_chunk_steps if self.action_chunk_steps is not None else 1,
                "maxItems": self.action_chunk_steps if self.action_chunk_steps is not None else MAX_AUTO_ACTION_CHUNK_STEPS},
        }
        if self.use_depth:
            properties["fingertip_table_relation"] = {"type": "string", "enum": [
                "clearly_above", "near_table", "possible_contact", "unknown"]}
        if grasp_attempt is not None:
            properties["grasp_status"] = {"type": "string", "enum": [
                "held", "missed_aligned", "missed_misaligned", "uncertain"]}
        if self.dual:
            properties["left_targets"] = properties["right_targets"]
            if self.use_depth:
                properties["left_fingertip_table_relation"] = properties["fingertip_table_relation"]
            if self.left_attempt:
                properties["left_grasp_status"] = {"type": "string", "enum": [
                    "held", "missed_aligned", "missed_misaligned", "uncertain"]}
        if self.gpt_can_stop:
            properties = {"done": {"type": "boolean"},
                          "stop_reason": {"type": "string", "enum": ["none", "task_complete"]},
                          **properties}
        body = {
            "model": self.transport.model,
            "reasoning": {"effort": self.transport.reasoning_effort},
            "instructions": direct_instructions(
                dual=self.dual, shared_frame=self.dual and self.left_base is not None,
                output_mode=self.output_mode, action_chunk_steps=self.action_chunk_steps,
                control_hz=self.control_hz, max_joint_step=self.max_joint_step,
                max_gripper_step=self.max_gripper_step,
                max_eef_translation_step=self.max_eef_translation_step,
                max_eef_rotation_step=self.max_eef_rotation_step,
                observation_count=len(self.history), gpt_can_stop=self.gpt_can_stop,
                waypoint_duration_s=self.waypoint_duration_s,
                has_left_camera=left is not None, has_depth=self.use_depth,
                right_depth_near_m=self.right_depth_near_m,
                right_depth_far_m=self.right_depth_far_m,
                assess_grasp=grasp_attempt is not None,
                has_candidate_clearance=(depth_clearance is not None and
                                         depth_clearance.get("status") == "candidate_only"),
                task_type=self.task_type),
            "input": [{"role": "user", "content": content}],
            "text": {"format": {"type": "json_schema", "name": "aloha_direct_action_chunk", "strict": True,
                "schema": {"type": "object", "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False}}}}
        if self.reference_demonstration is not None:
            from .demonstration import REFERENCE_INSTRUCTIONS
            body["instructions"] += "\n\n" + REFERENCE_INSTRUCTIONS
        decision = output_json(self.transport.request(body))
        if (set(decision) != set(properties)
                or not isinstance(decision["action_reason"], str)
                or not decision["action_reason"].strip()):
            raise ValueError("Invalid GPT direct decision")
        self.last_grasp_status = decision.get("grasp_status")
        self.last_table_relation = decision.get("fingertip_table_relation")
        if self.gpt_can_stop and (type(decision["done"]) is not bool
                or decision["stop_reason"] not in ("none", "task_complete")
                or decision["done"] != (decision["stop_reason"] != "none")):
            raise ValueError("Invalid GPT direct decision")
        targets = self._decode(decision["right_targets"], feedback)
        if self.dual:
            left_targets = self._decode(decision["left_targets"], left_feedback, left=True)
            if len(left_targets) != len(targets):
                raise ValueError("Left and right action chunks must have equal length")
            targets = np.hstack((left_targets, targets))
            feedback = np.r_[left_feedback, feedback]
            if decision.get("left_grasp_status") != "uncertain":
                self.left_attempt = None
        done = decision["done"] if self.gpt_can_stop else False
        if done and not np.allclose(targets, feedback, atol=1e-4, rtol=0):
            raise ValueError("Done decision must hold measured positions in every target")
        self.last_stop_reason = decision["stop_reason"] if self.gpt_can_stop else None
        self.last_action_reason = decision["action_reason"].strip()
        if self.last_grasp_status != "uncertain":
            self.pending_grasp_attempt = None
        return targets, done

    def _decode(self, rows, feedback, *, left=False):
        if left and self.output_mode == "abs_eef" and self.left_base is not None:
            from scipy.spatial.transform import Rotation
            from ..tools.dual import transform_pose
            rows = np.array(rows, dtype=float, copy=True)
            if rows.ndim != 2 or rows.shape[1] != 7 or not np.isfinite(rows).all():
                raise ValueError("Invalid left EEF targets")
            inverse_base = np.linalg.inv(self.left_base)
            for row in rows:
                pos, rot = transform_pose(inverse_base, row[:3], Rotation.from_rotvec(row[3:6]))
                row[:3], row[3:6] = pos, rot.as_rotvec()
        if self.output_mode == "abs_joint":
            targets = checked_chunk(rows, feedback,
                steps=self.action_chunk_steps, max_joint_step=self.max_joint_step,
                max_gripper_step=self.max_gripper_step)
            limits = self.robot_description["joints"]
            lower = np.array([joint["lower_rad"] for joint in limits])
            upper = np.array([joint["upper_rad"] for joint in limits])
            if np.any(targets[:, :6] < lower - 1e-6) or np.any(targets[:, :6] > upper + 1e-6):
                raise ValueError("Joint target outside Piper-X URDF limits")
        else:
            from ..tools.kinematics import decode_eef_chunk
            targets = decode_eef_chunk(rows, feedback,
                mode=self.output_mode, steps=self.action_chunk_steps,
                max_translation_step=self.max_eef_translation_step,
                max_rotation_step=self.max_eef_rotation_step,
                max_joint_step=self.max_joint_step,
                max_gripper_step=self.max_gripper_step)
        return targets


class GPTReviewer:
    def __init__(self, key_file, *, model=DEFAULT_GPT_MODEL, base_url=DEFAULT_GPT_BASE_URL,
                 proxy_url=None, trace_store=None, timeout=60, max_correction=0.05,
                 reasoning_effort="xhigh", right_depth_near_m=0.05, right_depth_far_m=0.45,
                 transport_mode="api", codex_home=DEFAULT_CODEX_HOME, codex_model=None,
                 codex_http_proxy=None, codex_all_proxy=None):
        if transport_mode not in ("api", "codex"):
            raise ValueError("transport_mode must be api or codex")
        self.codex_transport = None
        if transport_mode == "codex":
            from .codex_transport import CodexTransport
            self.codex_transport = CodexTransport(codex_home, model=codex_model, trace_store=trace_store,
                                                  timeout=timeout,
                                                  reasoning_effort=reasoning_effort,
                                                  http_proxy=codex_http_proxy,
                                                  all_proxy=codex_all_proxy)
        self.key_file = Path(key_file)
        self.model = model if transport_mode == "api" else (codex_model or "CODEX_HOME default")
        self.base_url = base_url.rstrip("/")
        self.proxy_url = proxy_url
        self.trace_store = trace_store
        self.timeout = timeout
        self.max_correction = max_correction
        self.reasoning_effort = reasoning_effort
        self.right_depth_near_m = right_depth_near_m
        self.right_depth_far_m = right_depth_far_m

    def request(self, body):
        if self.codex_transport is not None:
            return self.codex_transport.request(body)
        key_lines = self.key_file.read_text().splitlines()
        keys = dict(line.split(":", 1) for line in key_lines if ":" in line)
        api_key = keys.get("gpt", "").strip()
        if not api_key:
            raise ValueError("Key file must contain a gpt: entry")
        request = urllib.request.Request(self.base_url + "/responses",
            data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + api_key,
            "Content-Type": "application/json"}, method="POST")
        # No credential, image, or response body is logged on transport errors.
        event = self.trace_store.begin(body) if self.trace_store is not None else None
        started = time.monotonic()
        try:
            open_response = urllib.request.urlopen
            if self.proxy_url:
                handler = urllib.request.ProxyHandler({"https": self.proxy_url,
                                                       "http": self.proxy_url})
                open_response = urllib.request.build_opener(handler).open
            with open_response(request, timeout=self.timeout) as stream:
                response = json.load(stream)
        except urllib.error.HTTPError as exc:
            hint = " Check --gpt-base-url and the key's provider." if exc.code == 401 else ""
            error = RuntimeError(f"GPT API returned HTTP {exc.code} at {self.base_url}.{hint}")
            if event is not None:
                self.trace_store.finish(event, error=error, duration_s=time.monotonic() - started)
            raise error from None
        except Exception as exc:
            if event is not None:
                self.trace_store.finish(event, error=exc, duration_s=time.monotonic() - started)
            raise
        if event is not None:
            self.trace_store.finish(event, response=response, duration_s=time.monotonic() - started)
        return response

    def review(self, front, wrist, feedback, proposed, prompt, *, left=None,
               front_depth=None, left_depth=None, wrist_depth=None):
        depth_views = (front_depth, left_depth, wrist_depth)
        if any(view is not None for view in depth_views) and (
                left is None or any(view is None for view in depth_views)):
            raise ValueError("Reviewer requires left RGB and all three depth images together")
        images = {"front_rgb": front}
        if left is not None:
            images["left_rgb"] = left
        images["right_rgb"] = wrist
        if all(view is not None for view in depth_views):
            images.update(zip(("front_depth", "left_depth", "right_depth"), depth_views))
        content = [{"type": "input_text", "text": json.dumps({"task": prompt,
            "right_feedback": np.asarray(feedback).tolist(),
            "pi05_right_target": np.asarray(proposed).tolist(),
            "images_per_observation": list(images),
            "depth_legend": (f"front/left: white=0.15 m or nearer, black=1.0 m or farther; "
                             f"right: white={self.right_depth_near_m:g} m or nearer, "
                             f"black={self.right_depth_far_m:g} m or farther; "
                             "magenta=invalid; depth is not pixel-aligned with RGB")
                            if len(images) == 6 else None})}]
        content.extend({"type": "input_image", "image_url": _image_data(image),
                        "detail": "low"} for image in images.values())
        body = {
            "model": self.model,
            "reasoning": {"effort": self.reasoning_effort},
            "instructions": ("You review a pi05 right-arm action for an AgileX ALOHA Piper-X. "
                             "Use the images in images_per_observation order, task, measured "
                             "7-D right-arm state, and proposed 7-D absolute target. "
                             "Depth images are separate optical views and may not align with RGB pixels. "
                             "The first six numbers are radians; the last is gripper opening in metres. "
                             "Accept the proposal unless a small correction is clearly justified. "
                             "Return exactly one decision and a 7-number absolute target. "
                             f"For accept, copy the proposal exactly. For correct, change each number by at most {self.max_correction:g}."),
            "input": [{"role": "user", "content": content}],
            "text": {"format": {"type": "json_schema", "name": "aloha_review", "strict": True,
                "schema": {"type": "object", "properties": {
                    "decision": {"type": "string", "enum": ["accept", "correct"]},
                    "right_target": {"type": "array", "items": {"type": "number"},
                                     "minItems": 7, "maxItems": 7}},
                    "required": ["decision", "right_target"], "additionalProperties": False}}}}
        return parse_review(self.request(body), proposed, max_correction=self.max_correction)
