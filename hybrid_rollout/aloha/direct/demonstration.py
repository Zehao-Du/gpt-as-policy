"""Load one annotated reference episode for a policy request; never replay actions."""

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .prompting import read_prompt

REFERENCE_INSTRUCTIONS = read_prompt("09_demonstration")


def _local_file(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Demonstration image paths must be relative to its JSON file")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing demonstration image or path outside its directory: {relative}")
    return path


def load_reference(path, *, task_type, encode_image, include_depth=False,
                   right_depth_near_m=0.05, right_depth_far_m=0.45):
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("format") != "aloha_demo_keyframes_v1" or
            data.get("task_type") != task_type or data.get("episode_outcome") != "success"):
        raise ValueError("Expected a successful demonstration for the selected task_type")
    frames = data.get("keyframes")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Demonstration must contain annotated keyframes")
    cameras = data.get("images_per_keyframe")
    if (not isinstance(cameras, list) or not cameras or len(set(cameras)) != len(cameras)
            or any(name not in ("front", "left", "right") for name in cameras)):
        raise ValueError("Invalid demonstration camera order")
    reference = {"role": "reference_only", "task_type": task_type,
        "episode_outcome": "success", "includes_depth": include_depth,
        "source_manifest": str(path), "keyframes_oldest_to_newest": []}
    image_parts, manifest = [], []
    previous_time, previous_index = -math.inf, -1
    for frame in frames:
        index, stamp = frame.get("frame_index"), frame.get("t_s")
        if (type(index) is not int or index <= previous_index or
                type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0 or stamp <= previous_time):
            raise ValueError("Demonstration frames and times must be strictly increasing")
        previous_time, previous_index = stamp, index
        for field in ("stage", "action_to_next", "observed_result"):
            if not isinstance(frame.get(field), str) or (field == "stage" and not frame[field].strip()):
                raise ValueError(f"Invalid demonstration annotation: {field}")
        entry = {key: frame[key] for key in (
            "frame_index", "t_s", "stage", "action_to_next", "observed_result")}
        state = frame.get("right_state") or {}
        feedback = state.get("right_feedback") if state.get("status") == "ok" else None
        if feedback is not None:
            values = np.asarray(feedback, dtype=float)
            if values.shape != (7,) or not np.isfinite(values).all():
                raise ValueError("Invalid measured demonstration feedback")
            entry["measured_right_feedback"] = values.tolist()
        entry["image_indices"] = []
        views = [(name + "_rgb", name, False) for name in cameras]
        if include_depth:
            views += [(name + "_depth", name, True) for name in cameras]
        for view, camera, is_depth in views:
            if is_depth:
                from ..tools.images import ros_depth_image
                info = frame.get("depth", {}).get(camera)
                if not isinstance(info, dict):
                    raise ValueError(f"Missing reference depth for frame {index} camera {camera}")
                scale = info.get("scale_m")
                if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
                    raise ValueError("Invalid demonstration depth scale")
                with Image.open(_local_file(path.parent, info["path"])) as image:
                    if image.mode not in ("I;16", "I;16B", "I;16L", "I"):
                        raise ValueError("Reference depth must preserve 16-bit counts")
                    raw = np.asarray(image)
                if raw.ndim != 2 or raw.dtype.kind not in "ui" or raw.min() < 0 or raw.max() > 65535:
                    raise ValueError("Expected single-channel 16-bit reference depth counts")
                height, width = raw.shape
                message = SimpleNamespace(encoding="16UC1", width=width, height=height,
                    step=width * 2, data=raw.astype("<u2").tobytes(), is_bigendian=False)
                ranges = ({"near_m": right_depth_near_m, "far_m": right_depth_far_m}
                          if camera == "right" else {})
                rgb = ros_depth_image(message, scale_m=scale, **ranges)
            else:
                with Image.open(_local_file(path.parent, frame["images"][camera])) as image:
                    rgb = np.asarray(image.convert("RGB"))
            image_index = len(image_parts) + 1
            image_parts.append({"type": "input_image", "image_url": encode_image(rgb), "detail": "low"})
            manifest.append({"image_index": image_index, "source": "reference_demonstration",
                             "frame_index": index, "stage": frame["stage"], "view": view})
            entry["image_indices"].append(image_index)
        reference["keyframes_oldest_to_newest"].append(entry)
    return reference, image_parts, manifest


def append_reference(content, reference_bundle, *, observations, views):
    """Keep live images first for existing trace readers; append indexed reference images."""
    reference, images, reference_manifest = copy.deepcopy(reference_bundle)
    offset = observations * len(views)
    manifest = [{"image_index": index * len(views) + side + 1,
        "source": "current_observation", "observation_index": index,
        "view": name} for index in range(observations) for side, name in enumerate(views)]
    for frame in reference["keyframes_oldest_to_newest"]:
        frame["image_indices"] = [value + offset for value in frame["image_indices"]]
    for image in reference_manifest:
        image["image_index"] += offset
    metadata = json.loads(content[0]["text"])
    metadata.update(reference_demonstration=reference, image_manifest=manifest + reference_manifest,
                    current_observation_image_count=offset)
    content[0]["text"] = json.dumps(metadata)
    content.extend(images)
