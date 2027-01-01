"""Hardware-free agent episode, CLI and projection tests."""

import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .. import run
from ..agentic.episode import run_episode
from ..agentic.tools import SDKClient, SDKHost
from ..agentic.trajectory import smooth_goto
from ..agentic.gateway import CodexGateway
from ..agentic.vision import align_depth
from hexashell.kernel.host import CallFailed
from ..tools.depth_geometry import CandidateClearanceEstimator
from ..tools.images import StaleCameraInputs
from ..tools.run_sdk import SDKController, parse_args


class AgentTests(unittest.TestCase):
    def setUp(self):
        with patch("hybrid_rollout.aloha.tools.run_sdk.main", side_effect=parse_args):
            self.args = run.main(["--policy", "agentic", "--steps", "4"])
        self.state = SimpleNamespace(joints=np.array([0., 1., -1., 0., .4, 0.]), width=.04)
        self.robot = Mock()
        self.robot.read_state.return_value = {"right": self.state}
        node = Mock()
        node.snapshot.return_value = (np.zeros((8, 8, 3), dtype=np.uint8),) * 6
        self.controller = SDKController(self.robot, node, self.args)
        self.client = SDKClient(self.controller, None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args.ui_trace_dir = self.root
        self.args.codex_home = self.root
        (self.root / "config.toml").touch()

    def test_config_isolation(self):
        self.assertFalse(self.args.execute)
        self.assertEqual(self.args.steps, 4)
        self.assertIsNone(self.args.demonstration_path)
        self.assertEqual(self.args.max_joint_speed, .2)
        direct = run.load_config(run.DEFAULT_CONFIG, task_type="cup_stack")
        self.assertNotIn("demonstration_path", direct["common"])
        with patch("hybrid_rollout.aloha.tools.run_sdk.main", side_effect=parse_args):
            self.assertTrue(run.main(["--policy=agentic", "--execute"]).execute)
        with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            run.main(["--policy=agentic", "--arm-backend=ros"])

    def assert_smooth(self, start, samples):
        padded = np.pad(np.vstack((start, samples)), ((2, 2), (0, 0)), mode="edge")
        velocity = np.diff(padded, axis=0) * self.args.hz
        self.assertLessEqual(np.max(abs(velocity[:, 6])), self.args.max_gripper_speed)
        derivatives = velocity[:, :6]
        for limit in (self.args.max_joint_speed, self.args.max_joint_acceleration,
                      self.args.max_joint_jerk):
            self.assertLessEqual(np.max(abs(derivatives)), limit + 1e-10)
            derivatives = np.diff(derivatives, axis=0) * self.args.hz

    def test_goto_reversal_and_gripper_limits(self):
        start = self.client.feedback()
        knots = np.tile(start, (3, 1))
        knots[:, 0] = [.01, .025, -.01]
        knots[:, 6] = [.05, .06, .06]
        samples = smooth_goto(start, knots, self.args)
        self.assert_smooth(start, samples)
        np.testing.assert_array_equal(samples[-1], knots[-1])
        self.assertGreater(samples[:, 0].max(), .024)
        self.assertLessEqual(samples[:, 0].max(), .025)
        self.assertGreaterEqual(samples[:, 0].min(), -.01)

    @patch("time.sleep")
    def test_goto_sends_preview_samples_once(self, sleep):
        self.args.execute = True
        for motion in ("line", "swing"):
            with self.subTest(motion=motion):
                self.robot.reset_mock()
                start = self.client.feedback()
                start[0] += .001
                self.controller.previous_command = start.copy()
                arm = self.client.state()["arms"]["right"]
                goal = np.array(arm["xyz"]) + [0, 0, .015]
                spec = dict(primitive="goto", motion=motion, xyz=goal, rpy_deg=arm["rpy_deg"])
                preview = self.client.plan("", {"right": spec}, planning_only=True)
                plan = self.client.plan("", {"right": spec})
                self.robot.send_joint_targets.assert_not_called()
                self.client.execute(plan)
                sent = np.array([call.args[0][7:] for call in self.robot.send_joint_targets.call_args_list])
                np.testing.assert_allclose(sent, preview["targets"], atol=1e-12)
                self.assert_smooth(start, sent)
                path = preview["arms"]["right"]
                self.assertEqual(len(path["xyz"]), len(sent) + 1)
                np.testing.assert_allclose(np.diff(path["time_s"]), 1/self.args.hz)
                self.assertAlmostEqual(plan["duration_s"], len(sent)/self.args.hz)
                np.testing.assert_allclose(path["xyz"][-1], goal, atol=.001)

    def test_goto_rejects_invalid_ik_knots_before_smoothing(self):
        arm = self.client.state()["arms"]["right"]
        spec = dict(primitive="goto", motion="line", xyz=np.array(arm["xyz"]) + [0, 0, .015],
                    rpy_deg=arm["rpy_deg"])
        self.robot.check_joint_targets.side_effect = [None, ValueError("joint limit")]
        with patch("hybrid_rollout.aloha.agentic.tools.smooth_goto") as smooth:
            with self.assertRaisesRegex(ValueError, "joint limit"):
                self.client._plan(self.client.feedback(), spec, False)
            smooth.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()

    def test_invalid_goto_limits(self):
        for flag in ("--max-joint-acceleration", "--max-joint-jerk"):
            with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                parse_args(["--policy", "agentic", flag, "0"])

    def test_projection(self):
        estimator = CandidateClearanceEstimator()
        estimator.front = np.eye(4)
        geometry = dict(front_depth=SimpleNamespace(encoding="16UC1", width=2, height=1,
                            step=4, data=b"\0\0\xe8\x03", is_bigendian=False),
                        front_info=SimpleNamespace(width=2, height=1, k=[2,0,0,0,2,0,0,0,1]),
                        front_depth_to_color=SimpleNamespace(rotation=np.eye(3), translation=[.1,0,0]))
        point = estimator.to_world("front_depth", 1, 0, None, geometry, .001)
        np.testing.assert_allclose(point["candidate_base_xyz_m"], [.6,0,1])
        for u in (-1, 0, 2):
            with self.assertRaises(ValueError):
                estimator.to_world("front_depth", u, 0, None, geometry, .001)

    def test_registered_depth(self):
        data = dict(front_depth=SimpleNamespace(encoding="16UC1", width=2, height=1,
                    step=4, data=np.array([0, 1000], "<u2").tobytes(), is_bigendian=False),
                    front_info=SimpleNamespace(width=2, height=1, k=np.eye(3).flatten()),
                    front_depth_to_color=SimpleNamespace(rotation=np.eye(3), translation=[-1,0,0]))
        depth = align_depth(data, "front", np.eye(3), (1,2), .001)
        np.testing.assert_allclose(depth, [[1., np.nan]])

    def test_preview_never_sends(self):
        plan = self.client.plan("", {"right": {"primitive": "gripper", "opening_mm": 30}})
        with self.assertRaises(CallFailed):
            self.client.execute(plan)
        self.robot.arm.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()

    @patch("time.sleep")
    def test_feedback_and_preview_guards(self, sleep):
        self.args.execute = True
        request = {"right": {"primitive": "gripper", "opening_mm": 30}}
        with self.assertRaises(CallFailed):
            self.client.execute(self.client.plan("", request, planning_only=True))
        plan = self.client.plan("", request)
        self.state.width = .05
        with self.assertRaises(CallFailed):
            self.client.execute(plan)
        self.robot.arm.assert_not_called()
        self.client.execute(self.client.plan("", request))
        self.robot.arm.assert_called_once()
        self.robot.send_joint_targets.assert_called()
        self.assertAlmostEqual(self.controller.previous_command[-1], .03)

    def test_script_persistent_kernel(self):
        script = self.root / "episode.py"
        script.write_text("""q = robot.state().right
help(robot.goto)
print(q)
robot.look('all', grid=True)
# %%
assert q.joints == robot.state().right.joints
print(robot.goto('right', by=(0,0,.001), dry_run=True))
# %%
robot.gripper('right', 'close')
""")
        self.args.script = str(script)
        ep = run_episode(self.controller, None)
        cells = [json.loads(x) for x in (ep.rec.dir/"cells.jsonl").read_text().splitlines()]
        self.assertEqual(ep.end, "finish")
        self.assertEqual(len(cells), 3)
        self.assertFalse(cells[0]["error"], cells[0])
        self.assertIn("does not perform URAI collision planning", cells[0]["output"])
        self.assertFalse(cells[1]["error"], cells[1])
        self.assertIn("NotExecuted", cells[2]["error"])
        self.assertEqual(ep.session.step, 0)
        self.robot.arm.assert_not_called()

    def test_codex_cli_and_native_tools(self):
        executable = self.root / "codex"
        executable.write_text("""#!/usr/bin/env python3
import json,sys,pathlib
argv=sys.argv
assert argv[argv.index('--model')+1] == 'gpt-6.3-astra'
assert 'model_reasoning_effort=medium' in argv
assert '--ephemeral' in argv and 'read-only' in argv
prompt=sys.stdin.read()
assert 'Task card' in prompt and 'Checking, recovering and finishing' in prompt
assert argv.count('--image') >= 3
if 'session_ok' in prompt:
    assert argv.count('--image') == 4
    calls=[dict(name='finish',arguments=dict(status='done',summary='verified'))]
else:
    calls=[dict(name='python',arguments=dict(code='a = 3')),
           dict(name='python',arguments=dict(code="print('session_' + 'ok' if a == 3 else 'fail'); robot.look()"))]
pathlib.Path(argv[argv.index('--output-last-message')+1]).write_text(json.dumps(dict(text='',calls=calls)))
print(json.dumps(dict(type='turn.completed', usage=dict(input_tokens=35,output_tokens=8))))
""")
        executable.chmod(0o700)
        with patch("shutil.which", return_value=str(executable)):
            ep = run_episode(self.controller, None)
        result = json.loads((ep.rec.dir / "result.json").read_text())
        self.assertEqual(result["agent_report"]["status"], "done")
        self.assertIsNone(result["success"])
        self.assertEqual(result["tokens"]["prompt"], 70)
        self.assertEqual(result["cells"], 2)
        self.assertEqual(result["robot_calls"]["look"], 1)
        self.robot.send_joint_targets.assert_not_called()

    def test_motion_budget_and_left_arm_refusal(self):
        self.args.execute = True
        host = SDKHost(self.client, "test", log=Mock(), attach=Mock(), record_state=Mock(),
                       step_limit=1)
        with self.assertRaises(CallFailed):
            host.dispatch("goto", ("left", None), {})
        with self.assertRaises(CallFailed):
            host.dispatch("both", (), {"left": {"grip": "open"}})
        far = host.dispatch("goto", ("right", None), dict(by=(1,0,0), dry_run=True))
        self.assertFalse(far.reached)
        self.assertEqual(host.step, 0)
        host.dispatch("wait", (1,), {})
        self.assertTrue(host.over)
        self.robot.arm.assert_not_called()

    def test_failure_latches_episode(self):
        self.args.execute = True
        self.args.script = str(self.root/"fault.py")
        Path(self.args.script).write_text("robot.gripper('right', 0.4)\n# %%\nrobot.gripper('right', 0.3)")
        self.robot.send_joint_targets.side_effect = RuntimeError("mock CAN failure")
        with self.assertRaisesRegex(RuntimeError, "mock CAN failure"):
            run_episode(self.controller, None)
        self.robot.send_joint_targets.assert_called_once()
        result = json.loads(next(self.root.rglob("result.json")).read_text())
        self.assertIn("mock CAN failure", result["sdk_failure"])

    @patch("time.sleep")
    def test_camera_interruption_discards_remaining_path_and_replans_from_feedback(self, sleep):
        self.args.execute = True
        host = SDKHost(self.client, "test", log=Mock(), attach=Mock(), record_state=Mock())
        start = self.client.feedback()
        targets = np.tile(start, (3, 1))
        targets[:, 0] += [.001, .002, .003]
        plan = dict(start=start, preview=False, targets=targets, sampled=True)
        self.controller.node.snapshot.side_effect = [True, StaleCameraInputs("Stale camera inputs: right"),
                                                    StaleCameraInputs("Stale camera inputs: right"), True]

        def send(command):
            self.state.joints = np.asarray(command[7:13]).copy()

        self.robot.send_joint_targets.side_effect = send
        with self.assertRaisesRegex(CallFailed, "Remaining trajectory discarded"):
            host._execute(plan)
        self.assertIsNone(self.client.failure)
        self.assertFalse(host.over)
        self.assertEqual(self.robot.send_joint_targets.call_count, 1)
        self.robot.pause.assert_called_once()
        self.assertIsNone(self.controller.previous_command)
        self.assertIsNone(self.controller.previous_send)
        np.testing.assert_allclose(host.arms["right"]["joints_deg"], np.degrees(targets[0,:6]))
        self.assertEqual(host.record_state.call_args.args[0]["execution"]["state"], "interrupted")
        self.assertEqual(host.log.call_args.args[0]["kind"], "camera_motion_interrupted")
        # A subsequent request is independently planned from actual feedback.
        self.controller.node.snapshot.side_effect = None
        self.controller.node.snapshot.return_value = True
        state = self.client.state()["arms"]["right"]
        goal = np.array(state["xyz"]) + [0, 0, .001]
        replanned = self.client.plan(None, {"right": dict(primitive="goto", motion="line",
                                    xyz=goal, rpy_deg=state["rpy_deg"])})
        np.testing.assert_allclose(replanned["start"], targets[0])
        host._execute(replanned)
        np.testing.assert_allclose(self.client.state()["arms"]["right"]["xyz"], goal, atol=.001)

    @patch("time.sleep")
    def test_camera_recovery_timeout_still_latches_failure(self, sleep):
        self.args.execute = True
        plan = self.client.plan(None, {"right": dict(primitive="gripper", opening_mm=30)})
        self.controller.node.snapshot.side_effect = StaleCameraInputs("Stale camera inputs: right")
        # Advance a fake clock: no actual waiting and a finite recovery deadline.
        with patch("hybrid_rollout.aloha.agentic.tools.time.monotonic", side_effect=range(100)):
            with self.assertRaisesRegex(TimeoutError, "did not recover within 2s"):
                self.client.execute(plan)
        self.assertIn("TimeoutError", self.client.failure)
        self.robot.send_joint_targets.assert_not_called()
        self.robot.pause.assert_called_once()

    @patch("time.sleep")
    def test_camera_recovery_feedback_error_is_fatal(self, sleep):
        self.args.execute = True
        plan = self.client.plan(None, {"right": dict(primitive="gripper", opening_mm=30)})
        self.controller.node.snapshot.side_effect = [StaleCameraInputs("Stale camera inputs: right"), True]
        self.robot.read_state.side_effect = [dict(right=self.state), ValueError("CAN feedback unavailable")]
        with self.assertRaisesRegex(ValueError, "CAN feedback unavailable"):
            self.client.execute(plan)
        self.assertIn("CAN feedback unavailable", self.client.failure)
        self.robot.send_joint_targets.assert_not_called()

    def test_camera_recovery_crosses_worker_and_episode_continues(self):
        self.args.execute = True
        frames = self.controller.node.snapshot.return_value
        interrupted = False
        waiting = False

        def snapshot(*, decode_images=True, geometry=None):
            nonlocal interrupted, waiting
            if not decode_images and not interrupted and self.robot.send_joint_targets.call_count:
                interrupted, waiting = True, True
                raise StaleCameraInputs("Stale camera inputs: right")
            if waiting:
                # No extra command may be sent while waiting for the new camera frame.
                self.assertEqual(self.robot.send_joint_targets.call_count, 1)
                waiting = False
                raise StaleCameraInputs("Stale camera inputs: right")
            return frames if decode_images else True

        def send(command):
            self.state.joints = np.asarray(command[7:13]).copy()

        self.controller.node.snapshot.side_effect = snapshot
        self.robot.send_joint_targets.side_effect = send
        script = self.root / "recover.py"
        script.write_text("""initial = robot.state().right.at
robot.goto('right', by=(0,0,.005))
print('MUST NOT RUN AFTER INTERRUPTED MOVE')
# %%
print('next decision after interruption')
print(robot.state())
robot.look('head')
robot.goto('right', by=(0,0,.001))
""")
        self.args.script = str(script)
        episode = run_episode(self.controller, None)
        cells = [json.loads(s) for s in (episode.rec.dir/"cells.jsonl").read_text().splitlines()]
        self.assertEqual(episode.end, "finish")
        self.assertEqual(len(cells), 2)
        self.assertIn("Motion interrupted", cells[0]["error"])
        self.assertNotIn("MUST NOT RUN", cells[0]["output"])
        self.assertFalse(cells[1]["error"], cells[1])
        self.assertIsNone(episode.session.client.failure)
        events = [json.loads(s) for s in (episode.rec.dir/"events.jsonl").read_text().splitlines()]
        self.assertTrue(any(e.get("kind") == "camera_motion_interrupted" for e in events))

    def test_world_projection_uses_registered_rgb_pixels(self):
        rig = CandidateClearanceEstimator()
        rig.front = np.eye(4)
        rig.front[2, 3] = 2.
        self.client.estimator = rig
        info = SimpleNamespace(width=8, height=8, k=[10,0,4,0,10,4,0,0,1])
        frames = self.controller.node.snapshot.return_value

        def snapshot(*, geometry):
            geometry.update(front_info=info, front_rgb_info=info,
                front_depth=SimpleNamespace(encoding="16UC1", width=8, height=8, step=16,
                    data=np.full((8,8), 500, dtype="<u2").tobytes(), is_bigendian=False),
                front_depth_to_color=SimpleNamespace(rotation=np.eye(3), translation=[0,0,0]))
            return frames

        self.controller.node.snapshot.side_effect = snapshot
        host = SDKHost(self.client, "test", log=Mock(), attach=Mock(), record_state=Mock())
        point = host.to_world("head", (4,4))
        np.testing.assert_allclose(point.xyz, [0,0,2.5])
        np.testing.assert_allclose(host.to_pixel(point.xyz), [4,4])
        with self.assertRaises(CallFailed):
            host.dispatch("camera", ("left_wrist",), {})

    def test_compaction_retains_python_variables(self):
        self.args.compact_limit = 1
        self.args.steps = 2

        def reply(text, calls=None):
            body = {"text": text}
            if calls is not None:
                body["calls"] = calls
            return {"status": "completed", "output": [{"type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(body)}]}]}

        with patch("shutil.which", return_value="codex"), patch.object(
                CodexGateway, "request", side_effect=[
                    reply("", [{"name": "python", "arguments": {"code": "number = 41"}}]),
                    reply("Saved the number."),
                    reply("", [{"name": "python", "arguments": {"code": "print(number + 1)"}},
                               {"name": "finish", "arguments": {"status": "keep_partial",
                                                                 "summary": "checked"}}])
                ]) as ask:
            ep = run_episode(self.controller, None)
        self.assertTrue(ask.call_args_list[1].args[0]["summary"])
        self.assertEqual(ep.compactions, 1)
        self.assertIn("Saved the number.", str(ask.call_args.args[0]["messages"]))
        cells = (ep.rec.dir/"cells.jsonl").read_text().splitlines()
        self.assertIn("42", json.loads(cells[-1])["output"])

    def test_pixel_batch_api_crosses_the_persistent_worker(self):
        rig = CandidateClearanceEstimator()
        rig.front = np.eye(4)
        rig.front[2,3] = 2.
        info = SimpleNamespace(width=8, height=8, k=[10,0,4,0,10,4,0,0,1])
        frames = self.controller.node.snapshot.return_value

        def snapshot(*, geometry):
            geometry.update(front_rgb_info=info, front_info=info,
                front_depth=SimpleNamespace(encoding="16UC1", width=8, height=8, step=16,
                    data=np.full((8,8), 500, dtype="<u2").tobytes(), is_bigendian=False),
                front_depth_to_color=SimpleNamespace(rotation=np.eye(3), translation=[0,0,0]))
            return frames

        self.controller.node.snapshot.side_effect = snapshot
        script = self.root / "batch.py"
        script.write_text("""help(robot.to_world_many)
pixels = np.array([[4,4],[5,4],[-1,4]])
points = robot.to_world_many('head', pixels)
assert len(points) == 3
assert points[0].xyz == (0., 0., 2.5)
assert points[1].xyz == (0.05, 0., 2.5)
assert points[2].xyz is None
print('batch query passed')
# %%
assert len(points) == 3
assert robot.to_world_many('head', []) == []
print('batch variables retained')
""")
        self.args.script = str(script)
        episode = run_episode(self.controller, rig)
        cells = [json.loads(s) for s in (episode.rec.dir / "cells.jsonl").read_text().splitlines()]
        self.assertEqual(len(cells), 2)
        self.assertTrue(all(not cell["error"] for cell in cells), cells)
        self.assertIn("batch query passed", cells[0]["output"])
        self.assertIn("batch variables retained", cells[1]["output"])
        self.robot.arm.assert_not_called()
        self.robot.send_joint_targets.assert_not_called()
