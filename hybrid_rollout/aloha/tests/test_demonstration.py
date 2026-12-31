"""Reference/current separation and optional depth checks without model or hardware calls."""

import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ..direct.codex_transport import CodexTransport
from ..direct.demonstration import load_reference
from ..direct.policy import GPTDirectPolicy, _image_data
from ..run import configured_arguments, load_config
from ..tools.run_ros import parse_args as ros_args
from ..tools.run_sdk import parse_args as sdk_args


def make_reference(root):
    frames = []
    for index in range(2):
        images, depths = {}, {}
        for name in ("front", "left", "right"):
            filename = f"{index}_{name}.png"
            Image.fromarray(np.full((8, 8, 3), 180 + index * 20, dtype=np.uint8)).save(root / filename)
            images[name] = filename
            depth_name = f"{index}_{name}_depth.png"
            Image.fromarray(np.zeros((8, 8), dtype=np.uint16)).save(root / depth_name)
            depths[name] = {"path": depth_name, "scale_m": .001}
        frames.append({"frame_index": index, "t_s": 1. + index,
            "stage": "闭合前" if index == 0 else "完成",
            "action_to_next": "保持姿态闭合夹爪" if index == 0 else "",
            "observed_result": "夹爪夹住壳体" if index == 0 else "",
            "images": images, "depth": depths,
            "right_state": {"status": "ok", "right_feedback": [.1] * 6 + [.028]}})
    data = {"format": "aloha_demo_keyframes_v1", "task_type": "plug_insert_rightmost_socket",
        "episode_outcome": "success", "images_per_keyframe": ["front", "left", "right"],
        "keyframes": frames}
    path = root / "demonstration_selected.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, data


class DemonstrationTests(unittest.TestCase):
    def test_repeated_requests_keep_live_anchor_and_reference_indices_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, _ = make_reference(root)
            direct = GPTDirectPolicy("unused", task_type="plug_insert_rightmost_socket",
                action_chunk_steps=1, observation_history=2, gpt_can_stop=False,
                demonstration_path=path)
            direct.gripper_hold_target_m = .022
            measured = np.array([0.] * 6 + [.05])
            response = {"status": "completed", "output": [{"type": "message", "content": [{
                "type": "output_text", "text": json.dumps({"action_reason": "Observe current scene.",
                    "right_targets": [measured.tolist()]})}]}]}
            image = np.full((8, 8, 3), 20, dtype=np.uint8)
            with patch.object(direct.transport, "request", return_value=response) as requested:
                for _ in range(3):
                    direct.infer(image, image, measured, "insert", left=image)
            body = requested.call_args.args[0]
            content = body["input"][0]["content"]
            metadata = json.loads(content[0]["text"])
            self.assertEqual(metadata["right_feedback"], measured.tolist())
            self.assertEqual(metadata["gripper_hold_target_m"], .022)
            self.assertEqual(len(metadata["observations_oldest_to_newest"]), 2)
            self.assertEqual(metadata["current_observation_image_count"], 6)
            self.assertEqual(len(content) - 1, 12)
            manifest = metadata["image_manifest"]
            self.assertEqual([entry["image_index"] for entry in manifest], list(range(1, 13)))
            self.assertTrue(all(entry["source"] == "current_observation" for entry in manifest[:6]))
            self.assertTrue(all(entry["source"] == "reference_demonstration" for entry in manifest[6:]))
            frames = metadata["reference_demonstration"]["keyframes_oldest_to_newest"]
            self.assertEqual(frames[0]["image_indices"], [7, 8, 9])
            self.assertEqual(frames[0]["measured_right_feedback"][6], .028)
            self.assertEqual(direct.reference_demonstration[0]["keyframes_oldest_to_newest"][0]["image_indices"], [1, 2, 3])
            self.assertIn("newest CURRENT", body["instructions"])
            self.assertIn("no force-control output", body["instructions"])
            self.assertEqual(set(body["text"]["format"]["schema"]["properties"]),
                             {"action_reason", "right_targets"})
            prepared = root / "prepared"
            prepared.mkdir()
            _, attachments, prompt = CodexTransport._prepare(body, prepared)
            self.assertEqual(len(attachments), 12)
            self.assertIn("1-based image_index", prompt)
            with Image.open(attachments[0]) as live:
                self.assertAlmostEqual(live.getpixel((0, 0))[0], 20, delta=3)
            with Image.open(attachments[6]) as reference:
                self.assertAlmostEqual(reference.getpixel((0, 0))[0], 180, delta=3)

    def test_reference_depth_is_optional_and_uses_live_color_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data = make_reference(Path(directory))
            _, rgb, _ = load_reference(path, task_type=data["task_type"], encode_image=_image_data)
            reference, images, manifest = load_reference(path, task_type=data["task_type"],
                                                          encode_image=_image_data, include_depth=True)
            self.assertEqual(len(rgb), 6)
            self.assertEqual(len(images), 12)
            self.assertTrue(reference["includes_depth"])
            self.assertEqual([entry["view"] for entry in manifest[:6]],
                ["front_rgb", "left_rgb", "right_rgb", "front_depth", "left_depth", "right_depth"])
            with Image.open(io.BytesIO(base64.b64decode(images[3]["image_url"].split(",", 1)[1]))) as image:
                np.testing.assert_allclose(image.getpixel((0, 0)), [255, 0, 255], atol=3)
            (path.parent / data["keyframes"][0]["depth"]["front"]["path"]).unlink()
            load_reference(path, task_type=data["task_type"], encode_image=_image_data)
            with self.assertRaisesRegex(ValueError, "Missing demonstration image"):
                load_reference(path, task_type=data["task_type"], encode_image=_image_data, include_depth=True)

    def test_wrong_task_out_of_order_and_escaping_paths_fail_before_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, data = make_reference(root)
            with self.assertRaisesRegex(ValueError, "selected task_type"):
                load_reference(path, task_type="red_cube_frame", encode_image=_image_data)
            data["keyframes"].reverse()
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                load_reference(path, task_type=data["task_type"], encode_image=_image_data)
            data["keyframes"].reverse()
            data["keyframes"][0]["images"]["front"] = "../elsewhere.png"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "outside its directory"):
                load_reference(path, task_type=data["task_type"], encode_image=_image_data)

    def test_configuration_and_both_direct_backends_accept_reference_options(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps({"common": {"demonstration_path": "example.json",
                                                          "demonstration_depth": False}}))
            config = load_config(config_path)
            self.assertEqual(sdk_args(configured_arguments(config, "sdk", [])).demonstration_path, "example.json")
            self.assertEqual(ros_args(configured_arguments(config, "ros", [])).demonstration_path, "example.json")
            overridden = sdk_args(configured_arguments(config, "sdk", ["--demonstration-path", ""]))
            self.assertEqual(overridden.demonstration_path, "")


if __name__ == "__main__":
    unittest.main()
