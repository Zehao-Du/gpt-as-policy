import importlib.util
import struct
import uuid
from pathlib import Path
import tempfile
import time
import sys
from contextlib import nullcontext
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import h5py

from arm import DemoArm, MotionError, SdkArm, TargetRejected, read_firmware, verify_start
from preview import fit_preview_size, reference_images
from run import confirm_replay_can_mode, interactive, load_replay, main, move_to_replay_start, run_replay, wait_gripper_target


class ToolsTests(unittest.TestCase):
    def setUp(self):
        bringup = patch('run.prepare_can')
        self.prepare_can = bringup.start()
        self.addCleanup(bringup.stop)

    def test_near_zero_gate_is_per_arm(self):
        from arm import StartMisaligned
        from run import APPROACH_LIMITS
        left, right = DemoArm(), DemoArm()
        left.q, right.q = [.04]*6, [.2]*6
        track = [[1.]*6 + [0.]]
        verify_start({'right': right}, {'right': track}, **APPROACH_LIMITS['safe'])
        with self.assertRaisesRegex(StartMisaligned, 'left'):
            verify_start({'right': right, 'left': left}, {'right': track, 'left': track}, **APPROACH_LIMITS['safe'])

    def test_jog_and_gripper_interactions(self):
        arm = DemoArm()
        with patch('builtins.input', side_effect=['x 5', 'z -3', 'quit']):
            interactive(arm, SimpleNamespace(command='jog', motion='p', side='right', speed_percent=10))
        self.assertAlmostEqual(arm.pose()[0], .205)
        self.assertAlmostEqual(arm.pose()[2], .267)
        with patch('builtins.input', side_effect=['25', 'quit']):
            interactive(arm, SimpleNamespace(command='gripper'))
        self.assertEqual(arm.width(), .025)

    def test_replay_uses_follower_positions_and_both_grippers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'episode.hdf5'
            with h5py.File(path, 'w') as file:
                base = file.create_group('arm/jointStatePosition')
                for side, movement in (('Left', .003), ('Right', -.004)):
                    base[f'puppet{side}'] = [[0.] * 7, [movement] * 6 + [-.0003]]
                    base[f'master{side}'] = [[0.] * 7, [1.] * 6 + [.015]]
                file['timestamp'] = [1000., 1000.01]
            tracks, times = load_replay(path, None)
        self.assertAlmostEqual(times[-1], .01)
        arms = {side: DemoArm() for side in tracks}
        run_replay(arms, tracks, times, 1.)
        self.assertEqual(arms['left'].joints(), [.003] * 6)
        self.assertEqual(arms['right'].joints(), [-.004] * 6)
        self.assertEqual(arms['right'].width(), .015)

    def test_fixed_replay_resamples_joints_and_preserves_gripper_times(self):
        clock = [10.]
        arm = DemoArm()
        issued = []

        def joint(target, **kwargs):
            issued.append(('joint', clock[0] - 10., target[0]))
            arm.q = list(target)

        def grip(width):
            issued.append(('grip', clock[0] - 10., width))
            arm.grip = width

        rows = [[0.] * 7, [.006] * 6 + [.01], [.024] * 6 + [.02]]
        with patch.object(arm, 'move_j', side_effect=joint), patch.object(arm, 'move_gripper', side_effect=grip), patch(
            'run.time.monotonic', side_effect=lambda: clock[0]
        ), patch('run.time.sleep', side_effect=lambda delay: clock.__setitem__(0, clock[0] + delay)):
            run_replay({'right': arm}, {'right': rows}, [0., .02, .08], .5, send_hz=30)
        joint_events = [(round(stamp, 6), round(target, 6)) for kind, stamp, target in issued if kind == 'joint']
        grip_events = [(round(stamp, 6), width) for kind, stamp, width in issued if kind == 'grip']
        self.assertEqual(joint_events, [(0., 0.), (.033333, .005), (.066667, .01),
                                       (.1, .015), (.133333, .02), (.166667, .024)])
        self.assertEqual(grip_events, [(0., 0.), (.04, .01), (.16, .02)])

    def test_recorded_replay_keeps_source_joint_frames(self):
        arm = DemoArm()
        rows = [[0.] * 7, [.006] * 6 + [.01], [.024] * 6 + [.02]]
        with patch.object(arm, 'move_j', wraps=arm.move_j) as move:
            run_replay({'right': arm}, {'right': rows}, [0., .01, .02], 1., send_hz=None)
        self.assertEqual([call.args[0] for call in move.call_args_list], [row[:6] for row in rows])

    def test_fixed_replay_stops_sending_after_missed_deadline(self):
        clock = [0.]
        arm = DemoArm()
        rows = [[0.] * 7, [.02] * 6 + [.01]]
        with patch('run.time.monotonic', side_effect=lambda: clock[0]), patch(
            'run.time.sleep', side_effect=lambda delay: clock.__setitem__(0, clock[0] + delay + .05)
        ), patch.object(arm, 'move_j', wraps=arm.move_j) as move, patch.object(arm, 'hold_joints') as hold:
            with self.assertRaisesRegex(MotionError, '调度落后'):
                run_replay({'right': arm}, {'right': rows}, [0., .1], 1., send_hz=30)
        move.assert_called_once_with([0.] * 6, check_limits=True)
        hold.assert_called_once()

    def test_replay_rejects_misaligned_start(self):
        arm = DemoArm()
        arm.move_j([.2] * 6)
        with self.assertRaisesRegex(MotionError, '距首帧过远'):
            verify_start({'left': arm}, {'left': [[0.] * 7]})

    def test_controller_rejection_is_reported_without_waiting_for_timeout(self):
        arm = SdkArm(Mock(), None)
        status = SimpleNamespace(ctrl_mode=1, arm_status=4, err_code='0x0000')
        with patch('arm.fresh', return_value=status):
            with self.assertRaisesRegex(MotionError, '目标超限.*err_code=0x0000'):
                arm.inspect()

    @unittest.skipUnless(importlib.util.find_spec('pyAgxArm'), 'requires installed official SDK')
    def test_official_sdk_encodes_goals_on_virtual_can(self):
        import can
        from pyAgxArm import AgxArmFactory, create_agx_arm_config

        channel = f'aloha-test-{uuid.uuid4().hex}'
        config = create_agx_arm_config(robot='piper_x', interface='virtual', channel=channel)
        robot = AgxArmFactory.create_arm(config)
        with can.Bus(interface='virtual', channel=channel) as receiver:
            try:
                grip = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
                robot.connect()
                robot.move_p([.2, .05, .27, 0., 0., 0.])
                robot.move_j([0.] * 6)
                SdkArm(robot, grip).move_gripper(.025)
                ids = []
                while True:
                    frame = receiver.recv(timeout=.05)
                    if frame is None:
                        break
                    ids.append(frame.arbitration_id)
                self.assertTrue(set(range(0x151, 0x158)).issubset(ids), ids)
                self.assertIn(0x159, ids)
            finally:
                robot.disconnect()

    @unittest.skipUnless(importlib.util.find_spec('pyAgxArm'), 'requires installed official SDK')
    def test_replay_joint_limit_targets_on_virtual_can(self):
        import can
        from pyAgxArm import AgxArmFactory, create_agx_arm_config

        channel = f'aloha-test-{uuid.uuid4().hex}'
        config = create_agx_arm_config(robot='piper_x', interface='virtual', channel=channel)
        robot = AgxArmFactory.create_arm(config)
        arm = SdkArm(robot, None, joint_limits=config['joint_limits'])
        target = [0., 0., .0095644043, 0., 0., 0.]
        with can.Bus(interface='virtual', channel=channel) as receiver:
            try:
                robot.connect()
                with self.assertRaisesRegex(MotionError, 'J3.*未发送'):
                    arm.move_j(target)
                self.assertIsNone(receiver.recv(timeout=.05))
                for mode, expected_mdeg in (('clip', 0), ('off', 548)):
                    with self.subTest(mode=mode):
                        clip = mode == 'clip'
                        robot.set_joint_limits_enabled(clip)
                        joints = arm.clip_joint_target(target) if clip else target
                        arm.move_j(joints, check_limits=clip)
                        frame = receiver.recv(timeout=.1)
                        while frame is not None and frame.arbitration_id != 0x156:
                            frame = receiver.recv(timeout=.1)
                        self.assertIsNotNone(frame)
                        self.assertEqual(struct.unpack_from('>i', frame.data)[0], expected_mdeg)
            finally:
                robot.disconnect()

    def test_firmware_query_waits_for_receive_rate(self):
        robot = Mock()
        robot.get_arm_status.return_value = SimpleNamespace(msg=object(), timestamp=time.time())
        robot.get_fps.side_effect = [0, 0, 200]
        robot.get_firmware.return_value = {'software_version': 'S-V1.9-1'}
        with patch('arm.time.sleep'):
            self.assertEqual(read_firmware(robot, 'right', 'can1')['software_version'], 'S-V1.9-1')
        names = [call[0] for call in robot.mock_calls]
        self.assertEqual(names.count('get_fps'), 3)
        self.assertEqual(names[-1], 'get_firmware')

    def test_hold_refuses_out_of_range_feedback_instead_of_clamping(self):
        robot = Mock()
        limits = {f'joint{i}': (-3., 3.) for i in range(1, 7)}
        limits.update(joint2=(0., 3.141593), joint3=(-2.96706, 0.))
        arm = SdkArm(robot, None, joint_limits=limits)
        robot.get_arm_status.return_value = SimpleNamespace(
            timestamp=time.time(), msg=SimpleNamespace(ctrl_mode=1, arm_status=4)
        )
        robot.get_joint_angles.return_value = SimpleNamespace(
            timestamp=time.time(), msg=[.01, -.009267, .016249, .25, -.38, -.097]
        )
        with self.assertRaisesRegex(MotionError, 'J2.*未发送'):
            arm.hold_joints()
        robot.move_j.assert_not_called()

    def test_jog_continues_after_rejection_and_applies_speed_change(self):
        arm = DemoArm()
        arm.set_speed(10)
        rejected = SimpleNamespace(arm_status=4)
        motions = []

        def move(target):
            motions.append((arm.speed_percent, list(target)))
            if len(motions) > 1:
                arm.xyz = list(target)

        def status(*, allow_target_error=False):
            if len(motions) == 1:
                if allow_target_error:
                    return rejected
                raise TargetRejected('目标超限，arm_status=0x04')
            return None

        with patch.object(arm, 'move_p', side_effect=move), patch.object(arm, 'inspect', side_effect=status), patch.object(
            arm, 'hold_joints'
        ) as hold, patch('builtins.input', side_effect=['x 5', 'speed 4', 'z -3', 'quit']), patch('builtins.print') as output:
            interactive(arm, SimpleNamespace(command='jog', motion='p', side='right', speed_percent=10))
        self.assertEqual([speed for speed, _ in motions], [10, 4])
        self.assertAlmostEqual(arm.pose()[2], .267)
        self.assertTrue(any('目标超限' in str(c) for c in output.call_args_list))
        hold.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec('pyAgxArm'), 'requires installed official SDK')
    def test_diagnostics_format_official_sdk_enums(self):
        from pyAgxArm.protocols.can_protocol.msgs.piper.default.feedback.arm_feedback_status import (
            ArmMsgFeedbackStatusEnum as Codes,
        )

        arm = SdkArm(Mock(), None)
        status = SimpleNamespace(
            ctrl_mode=Codes.CtrlMode.TEACHING_MODE,
            arm_status=Codes.ArmStatus.NORMAL,
            err_code=0,
        )
        with patch('arm.fresh', return_value=status):
            with self.assertRaisesRegex(MotionError, '示教模式.*0x02'):
                arm.inspect(allow_target_error=True)
            status.ctrl_mode = Codes.CtrlMode.CAN_CTRL
            status.arm_status = Codes.ArmStatus.TARGET_POS_EXCEEDS_LIMIT
            with self.assertRaisesRegex(TargetRejected, '目标超限.*0x04'):
                arm.inspect()

    def test_mode_command_uses_only_sdk_mode_request_and_checks_feedback(self):
        robot = Mock()
        arm = SdkArm(robot, None, firmware='S-V1.9-1')
        before = SimpleNamespace(ctrl_mode=2, arm_status=0, teach_status=2)
        after = SimpleNamespace(ctrl_mode=1, arm_status=0, teach_status=0)
        with patch('arm.fresh', side_effect=[before, after]):
            arm.switch_to_can()
        robot.set_motion_mode.assert_called_once_with('p')
        robot.enable.assert_not_called()
        robot.reset.assert_not_called()
        robot.move_p.assert_not_called()

    def test_mode_command_does_not_switch_while_teaching_record_is_active(self):
        robot = Mock()
        arm = SdkArm(robot, None, firmware='S-V1.9-1')
        with patch('arm.fresh', return_value=SimpleNamespace(ctrl_mode=2, arm_status=0, teach_status=1)):
            with self.assertRaisesRegex(MotionError, '示教仍在进行'):
                arm.switch_to_can()
        robot.set_motion_mode.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec('pyAgxArm'), 'requires installed official SDK')
    def test_sdk_mode_request_only_encodes_can_mode_frame(self):
        import can
        from pyAgxArm import AgxArmFactory, create_agx_arm_config

        channel = f'aloha-test-{uuid.uuid4().hex}'
        config = create_agx_arm_config(
            robot='piper_x', firmeware_version='v189', interface='virtual', channel=channel
        )
        robot = AgxArmFactory.create_arm(config)
        with can.Bus(interface='virtual', channel=channel) as receiver:
            try:
                robot.connect()
                robot.set_motion_mode('p')
                frame = receiver.recv(.5)
                self.assertIsNotNone(frame)
                self.assertEqual(frame.arbitration_id, 0x151)
                self.assertEqual(bytes(frame.data[:2]), bytes([1, 0]))
                self.assertIsNone(receiver.recv(.05))
            finally:
                robot.disconnect()

    def test_mode_status_reads_without_confirming_or_switching(self):
        arm = Mock()
        arm.mode_status.return_value = SimpleNamespace(
            ctrl_mode=2, teach_status=2, mode_feedback=0, arm_status=0, err_code=0
        )
        with patch.object(sys, 'argv', ['run.py', 'mode', 'status', '--side', 'right']), patch(
            'run.connect', return_value=nullcontext({'right': arm})
        ) as connect_arm, patch('builtins.input') as confirm:
            self.assertEqual(main(), 0)
        connect_arm.assert_called_once_with({'right': 'can1'}, 'piper_x', False, grippers=False)
        arm.mode_status.assert_called_once_with()
        arm.switch_to_can.assert_not_called()
        arm.ready.assert_not_called()
        confirm.assert_not_called()

    def test_jog_confirms_then_switches_before_enabling(self):
        argv = ['run.py', '--speed-percent', '1', 'jog', '--side', 'right']
        for should_switch in (True, False):
            with self.subTest(should_switch=should_switch):
                arm = Mock()
                if not should_switch:
                    arm.switch_to_can.side_effect = MotionError('示教仍在进行')
                with patch.object(sys, 'argv', argv), patch('run.sys.stdin.isatty', return_value=True), patch(
                    'run.connect', return_value=nullcontext({'right': arm})
                ), patch('builtins.input', return_value='OK'), patch('run.interactive') as jog:
                    self.assertEqual(main(), 0 if should_switch else 1)
                calls = [call[0] for call in arm.mock_calls]
                self.assertEqual(calls, ['switch_to_can', 'ready'] if should_switch else ['switch_to_can'])
                if should_switch:
                    arm.ready.assert_called_once_with(
                        1, enable_arm=True, allow_target_error=True, sdk_joint_limits=True
                    )
                    jog.assert_called_once()
                else:
                    jog.assert_not_called()

    def test_gripper_waits_for_stable_opening_without_resending(self):
        arm = Mock()
        arm.width.return_value = .005
        arm.width_sample.side_effect = [
            (.0085, 100.05), (.0092, 100.10), (.0092, 100.10),
            (.0092, 100.19), (.0092, 100.31),
        ]
        with patch('run.time.time', return_value=100.), patch('run.time.sleep'), patch(
            'builtins.input', side_effect=['10', 'quit']
        ), patch('builtins.print') as output:
            interactive(arm, SimpleNamespace(command='gripper'))
        arm.move_gripper.assert_called_once_with(.01)
        self.assertEqual(arm.width_sample.call_count, 5)
        self.assertTrue(any('实测 9.20 mm' in str(call) for call in output.call_args_list))

    def test_gripper_timeout_does_not_mark_large_error_as_reached(self):
        arm = Mock()
        arm.width_sample.return_value = (.0183, 100.01)
        with patch('run.time.monotonic', side_effect=[0., 5.1]):
            self.assertIsNone(wait_gripper_target(arm, .020, 100.))

    @unittest.skipUnless(importlib.util.find_spec('pyAgxArm'), 'requires installed official SDK')
    def test_replay_joint_limit_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'episode.hdf5'
            row = [0., 0., .08, 0., 0., 0., .01]
            with h5py.File(path, 'w') as file:
                file['arm/jointStatePosition/puppetRight'] = [row, row]
                file['arm/jointStatePosition/masterRight'] = file['arm/jointStatePosition/puppetRight']
                file['timestamp'] = [100., 100.01]
            for mode, expected in (('clip', 0.), ('off', .08)):
                with self.subTest(mode=mode):
                    argv = ['run.py', '--demo', 'replay', str(path), '--side', 'right',
                            '--joint-limits', mode, '--execute', '--no-preview']
                    arm = DemoArm()
                    with patch.object(sys, 'argv', argv), patch(
                        'run.connect', return_value=nullcontext({'right': arm})
                    ):
                        self.assertEqual(main(), 0)
                    self.assertEqual(arm.joints()[2], expected)
            with h5py.File(path, 'r') as file:
                self.assertEqual(file['arm/jointStatePosition/puppetRight'][0, 2], .08)

    def test_replay_approach_stops_before_gripper_on_joint_timeout(self):
        arm = Mock()
        arm.joints.return_value = [.1] + [0.] * 5
        arm.width.return_value = .069
        with patch('run.wait_for', side_effect=MotionError('等待反馈或到位超时')):
            with self.assertRaisesRegex(MotionError, '首帧关节就位失败'):
                move_to_replay_start({'right': arm}, {'right': [[0.] * 7]}, check_limits=True)
        arm.move_j.assert_called_once()
        arm.move_gripper.assert_not_called()
        arm.hold_joints.assert_called_once()

    def test_replay_moves_to_start_at_low_speed_before_playing(self):
        class RecordingArm(DemoArm):
            def __init__(self):
                super().__init__()
                self.events = []
                self.q[2] = .54
                self.grip = .069

            def move_j(self, joints, **kwargs):
                self.events.append(('joint', self.speed_percent, joints[2]))
                super().move_j(joints, **kwargs)

            def move_gripper(self, width):
                self.events.append(('gripper', width))
                super().move_gripper(width)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'episode.hdf5'
            with h5py.File(path, 'w') as file:
                file['arm/jointStatePosition/puppetRight'] = [[0.] * 7, [.004] * 6 + [.02]]
                file['arm/jointStatePosition/masterRight'] = file['arm/jointStatePosition/puppetRight']
                file['timestamp'] = [100., 100.01]
            for override, expected in ((None, 3), (7, 7)):
                with self.subTest(override=override):
                    arm = RecordingArm()
                    argv = ['run.py', '--speed-percent', '12', 'replay', str(path),
                            '--side', 'right', '--execute', '--no-preview']

                    if override is not None:
                        argv.extend(['--start-speed-percent', str(override)])
                    alignment_checks = 0

                    def confirm(prompt):
                        nonlocal alignment_checks
                        if '开始回放' in prompt:
                            self.assertEqual(arm.events, [('joint', expected, 0.), ('gripper', 0.)])
                            return ''
                        self.assertEqual(arm.events, [])
                        if '断开' in prompt:
                            self.assertEqual(alignment_checks, 1)
                            return 'OK'
                        self.assertIn('30°', prompt)
                        alignment_checks += 1
                        self.assertEqual(alignment_checks, 1)
                        return ''

                    with patch.object(sys, 'argv', argv), patch('run.sys.stdin.isatty', return_value=True), patch(
                        'run.connect', return_value=nullcontext({'right': arm})
                    ), patch('builtins.input', side_effect=confirm):
                        self.assertEqual(main(), 0)
                    self.assertEqual(arm.events[:3], [('joint', expected, 0.), ('gripper', 0.), ('joint', 12, 0.)])
                    self.assertEqual(arm.joints(), [.004] * 6)
                    self.assertEqual(arm.width(), .02)

    def test_replay_teaching_switch_waits_until_recording_stops(self):
        arm = Mock()
        arm.mode_status.side_effect = [
            SimpleNamespace(ctrl_mode=2, teach_status=1),
            SimpleNamespace(ctrl_mode=2, teach_status=2),
            SimpleNamespace(ctrl_mode=1, teach_status=0),
        ]
        with patch('builtins.input', side_effect=['s', 's']) as confirm:
            self.assertTrue(confirm_replay_can_mode({'right': arm}))
        self.assertEqual(confirm.call_count, 2)
        arm.switch_to_can.assert_called_once_with()

    def test_camera_preview_fit_waits_for_layout_and_keeps_nonzero_pixels(self):
        self.assertIsNone(fit_preview_size((640, 360), (1, 1)))
        self.assertIsNone(fit_preview_size((640, 360), (1280, 1)))
        self.assertEqual(fit_preview_size((640, 360), (1280, 720)), (1280, 720))
        self.assertEqual(fit_preview_size((640, 360), (1366, 768)), (1365, 768))
        self.assertEqual(fit_preview_size((10000, 1), (2, 2)), (2, 1))

    def test_camera_reference_resolves_vendor_first_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'front.jpg'
            image.touch()
            path = root / 'episode.hdf5'
            with h5py.File(path, 'w') as file:
                file['camera/color/front'] = [b'front.jpg', b'other.jpg']
            self.assertEqual(reference_images(path), {'front': str(image.resolve())})

    def test_direct_approach_allows_large_offset_and_pauses_before_replay(self):
        arm = DemoArm()
        arm.q[3] = 1.4
        arm.grip = .069
        tracks = {'right': [[0.] * 7, [.004] * 6 + [.02]]}
        argv = ['run.py', 'replay', 'unused.hdf5', '--side', 'right',
                '--start-mode', 'direct', '--execute', '--no-preview']

        def confirm(prompt):
            if '断开' in prompt:
                self.assertEqual(arm.joints()[3], 1.4)
                return 'OK'
            if '开始回放' in prompt:
                self.assertEqual(arm.joints(), [0.] * 6)
                self.assertEqual(arm.width(), 0.)
                return 'Q'
            return ''

        with patch.object(sys, 'argv', argv), patch('run.sys.stdin.isatty', return_value=True), patch(
            'run.connect', return_value=nullcontext({'right': arm})
        ), patch('run.load_replay', return_value=(tracks, [0., .01])), patch(
            'builtins.input', side_effect=confirm
        ), patch('run.run_replay') as replay:
            self.assertEqual(main(), 0)
        replay.assert_not_called()

    def test_replay_right_uses_only_right_track_and_can(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'episode.hdf5'
            with h5py.File(path, 'w') as file:
                file['arm/jointStatePosition/puppetRight'] = [[0.] * 7, [.004] * 6 + [.02]]
                file['arm/jointStatePosition/masterRight'] = file['arm/jointStatePosition/puppetRight']
                file['timestamp'] = [100., 100.01]
            argv = ['run.py', 'replay', str(path), '--side', 'right', '--no-move-to-start', '--execute']
            arm = DemoArm()
            with patch.object(sys, 'argv', argv), patch('run.sys.stdin.isatty', return_value=True), patch(
                'run.connect', return_value=nullcontext({'right': arm})
            ) as connect_arm, patch('run.preview_scene', return_value=True) as preview, patch('builtins.input') as confirm:
                arm.q[2] = .455
                arm.grip = .069

                def respond(prompt):
                    if confirm.call_count in (2, 4):
                        arm.q[2] = 0.
                        arm.grip = 0.
                    elif confirm.call_count == 3:
                        arm.q[2] = .2
                    self.assertIsNone(getattr(arm, 'speed_percent', None))
                    return 'OK' if '断开' in prompt else ''

                confirm.side_effect = respond
                self.assertEqual(main(), 0)
            self.prepare_can.assert_called_once_with({'right': 'can1'})
            connect_arm.assert_called_once_with({'right': 'can1'}, 'piper_x', False, grippers=True)
            preview.assert_called_once_with(str(path), demo=False, start_frame=0)
            self.assertEqual(confirm.call_count, 5)
            self.assertIn('保留', confirm.call_args_list[0].args[0])
            self.assertIn('断开 右侧 主臂', confirm.call_args.args[0])
            self.assertEqual(arm.joints(), [.004] * 6)
            self.assertEqual(arm.width(), .02)
