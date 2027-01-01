"""Checks for local GPT trace storage and unlimited step defaults."""

import tempfile
import unittest
from pathlib import Path
import json

from ..tools.run_ros import parse_args as parse_ros_args
from ..tools.run_sdk import parse_args as parse_sdk_args
from ..run import DEFAULT_CONFIG, configured_arguments, load_config
from ..tools.tasks import TASK_PROMPTS
from ..agentic.ui import EpisodeStore, preview_episode
from ..direct.ui import TraceStore, summarize_event
from ..direct.ui_preview import preview_events


class UITests(unittest.TestCase):
    def test_preview_has_paired_images_and_both_action_displays(self):
        events = preview_events(summarize_event)
        self.assertEqual([event["output_mode"] if "output_mode" in event else "abs_joint"
                          for event in events], ["rel_eef", "abs_joint"])
        self.assertEqual(len(events[0]["eef_targets"]), 4)
        self.assertEqual(len(events[1]["right_targets"]), 3)
        self.assertIn("red cube", events[0]["action_reason"])
        self.assertEqual(events[0]["fingertip_table_relation"], "near_table")
        for event in events:
            parts = event["input"]["input"][0]["content"]
            images = [part for part in parts if part["type"] == "input_image"]
            request = json.loads(parts[0]["text"])
            self.assertEqual(len(images), 6 * len(request["observations_oldest_to_newest"]))
            self.assertTrue(all(part["image_url"].startswith("data:image/png;base64,")
                                for part in images))

    def test_agentic_live_and_finished_records(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EpisodeStore(Path(directory))
            self.assertEqual(store.runs(), [])
            run = store.directory / "aloha-test-001"
            (run / "pictures").mkdir(parents=True)
            (run / "pictures/001_look.jpg").write_bytes(b"jpeg")
            (run / "prompt.md").write_text('# Task card\n\nPick cube\n{"execution_enabled":false}')
            events = [dict(kind="start", card=dict(task="test"),
                           settings=dict(model="example", reasoning_effort="low", api_key="PRIVATE")),
                      dict(kind="reply", turn=1, text="Look", calls=["python"])]
            (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            (run / "cells.jsonl").write_text('{"turn":1,"cell":1,"code":"robot.look()"}\n{"turn":')
            (run / "states.jsonl").write_text('{"step":0,"arms":{}}\n')
            revision = store.runs()[0]["revision"]
            live = store.episode(run.name)
            self.assertIsNone(live["end"])
            self.assertFalse(live["execute"])
            self.assertEqual(live["instruction"], "Pick cube")
            self.assertEqual(live["model"], "example")
            self.assertNotIn("PRIVATE", json.dumps(live))
            self.assertEqual(len(live["cells"]), 1)
            self.assertEqual(live["states"][0]["step"], 0)
            self.assertEqual(live["replies"][0]["text"], "Look")
            self.assertEqual(live["images"], ["pictures/001_look.jpg"])
            (run / "transcript.json").write_text(json.dumps([
                dict(role="assistant"), dict(role="user", content=[
                    dict(type="picture", file="pictures/001_look.jpg")])]))
            result = run / "result.json"
            result.write_text('{"end":"finish","finish":{"status":"keep_partial"}}')
            import os
            os.utime(result, ns=(int(revision), int(revision) + 2_000_000_000))
            self.assertNotEqual(store.runs()[0]["revision"], revision)
            finished = store.episode(run.name)
            self.assertEqual(finished["turn_images"], {1: ["pictures/001_look.jpg"]})
            self.assertEqual(finished["finish"]["status"], "keep_partial")
            (run / "transcript.json").write_text("[]")
            self.assertFalse(store.episode(run.name)["turn_images"])

    def test_agentic_image_access_is_scoped_to_recorded_views(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EpisodeStore(Path(directory))
            run = store.directory / "run"
            frames = run / "frames"
            frames.mkdir(parents=True)
            (frames / "cell001_head.jpg").write_bytes(b"frame")
            (frames / "cell001_right_wrist.jpg").symlink_to(frames / "cell001_head.jpg")
            (run / "pictures").symlink_to(frames)
            (store.directory / "linked").symlink_to(run)
            self.assertEqual(store.image("run", "frames/cell001_head.jpg").read_bytes(), b"frame")
            self.assertIsNone(store.episode(".."))
            self.assertIsNone(store.episode("linked"))
            for path in ("frames/cell001_right_wrist.jpg", "pictures/001_look.jpg",
                         "frames/../prompt.md", "workspace/test.jpg", "events.jsonl"):
                self.assertIsNone(store.image("run", path))

    def test_agentic_preview(self):
        demo = preview_episode(preview_events(summarize_event))
        self.assertFalse(demo["execute"])
        self.assertEqual(len(demo["images"]), 3)
        self.assertEqual(demo["cells"][0]["calls"][0]["name"], "goto")

    def test_trace_records_request_response_without_key(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TraceStore(Path(directory) / "traces")
            body = {"model": "example", "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "pick"},
                {"type": "input_image", "image_url": "data:image/jpeg;base64,abcd"}]}]}
            event = store.begin(body)
            self.assertEqual(store.list_events()[0]["status"], "pending")
            store.finish(event, response={"status": "completed"}, duration_s=1.5)
            saved = store.list_events()[0]
            self.assertEqual(saved["input"], body)
            self.assertEqual(saved["output"], {"status": "completed"})
            self.assertNotIn("Authorization", str(saved))
            self.assertEqual((store.directory / (event["id"] + ".json")).stat().st_mode & 0o777, 0o600)

    def test_default_steps_unlimited_but_explicit_limit_kept(self):
        self.assertIsNone(parse_sdk_args([]).steps)
        self.assertIsNone(parse_ros_args([]).steps)
        self.assertEqual(parse_sdk_args(["--steps", "3"]).steps, 3)
        self.assertEqual(parse_ros_args(["--steps", "3"]).steps, 3)

    def test_task_switch_selects_both_goal_and_prompt_profile(self):
        config = load_config(DEFAULT_CONFIG)
        selected = parse_sdk_args(configured_arguments(config, "sdk", []))
        self.assertEqual(selected.task_type, config["common"]["task_type"])
        self.assertEqual(selected.prompt, TASK_PROMPTS[selected.task_type])
        for task_type in TASK_PROMPTS:
            alternate = parse_sdk_args(configured_arguments(config, "sdk", [
                "--task-type", task_type]))
            self.assertEqual(alternate.prompt, TASK_PROMPTS[task_type])
            self.assertEqual(parse_ros_args(["--task-type", task_type]).task_type,
                             task_type)

    def test_delta_and_response_cost(self):
        feedback = [0.1, 0, 0, 0, 0, 0, 0.02]
        target = [0.12, 0, 0, 0, 0, 0, 0.025]
        event = {"input": {"input": [{"role": "user", "content": [
            {"type": "input_text", "text": json.dumps({"right_feedback": feedback})}]}]},
            "output": {"usage": {"cost": "0.03177", "input_tokens": 722,
                                  "output_tokens": 491},
                       "output": [{"content": [{"type": "output_text", "text":
                                   json.dumps({"right_target": target})}]}]}}
        summary = summarize_event(event)
        self.assertAlmostEqual(summary["right_delta"][0], 0.02)
        self.assertAlmostEqual(summary["right_delta"][6] * 1000, 5.0)
        self.assertEqual(summary["cost_usd"], "0.03177")
        self.assertNotIn("cost_usd", summarize_event({"output": {"usage": {"cost": "NaN"}}}))

    def test_dual_targets_retained(self):
        event = preview_events(summarize_event)[1]
        part = event["output"]["output"][0]["content"][0]
        decision = json.loads(part["text"])
        decision["left_targets"] = [[0.1] * 7 for _ in decision["right_targets"]]
        part["text"] = json.dumps(decision)
        summary = summarize_event(event)
        self.assertEqual(summary["left_targets"], decision["left_targets"])
        self.assertEqual(summary["right_targets"], decision["right_targets"])

    def test_chunk_trace_contains_all_targets(self):
        feedback = [0.0] * 7
        targets = [[0.01] * 7, [0.02] * 7, [0.03] * 7]
        event = {"input": {"input": [{"role": "user", "content": [
            {"type": "input_text", "text": json.dumps({"right_feedback": feedback})}]}]},
            "output": {"output": [{"content": [{"type": "output_text", "text":
                json.dumps({"right_targets": targets})}]}]}}
        summary = summarize_event(event)
        self.assertEqual(summary["right_targets"], targets)
        self.assertEqual(summary["right_deltas"][2], [0.03] * 7)

    def test_trace_surfaces_grasp_assessment(self):
        event = {"input": {"input": [{"role": "user", "content": [
            {"type": "input_text", "text": json.dumps({"right_feedback": [0] * 7})}]}]},
            "output": {"output": [{"content": [{"type": "output_text", "text":
                json.dumps({"grasp_status": "missed_aligned", "right_targets": [[0] * 7]})}]}]}}
        self.assertEqual(summarize_event(event)["grasp_status"], "missed_aligned")

    def test_eef_trace_is_not_presented_as_joint_targets(self):
        pose = [0.2, 0, 0.3, 0, 0, 0, 0.05]
        event = {"input": {"input": [{"role": "user", "content": [
            {"type": "input_text", "text": json.dumps({"output_mode": "abs_eef",
                "right_feedback": [0] * 7, "right_eef_feedback": pose})}]}]},
            "output": {"output": [{"content": [{"type": "output_text", "text":
                json.dumps({"right_targets": [pose]})}]}]}}
        summary = summarize_event(event)
        self.assertEqual(summary["eef_targets"], [pose])
        self.assertNotIn("right_delta", summary)


if __name__ == "__main__":
    unittest.main()
