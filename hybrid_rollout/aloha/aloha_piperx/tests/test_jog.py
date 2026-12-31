"""Exercise locked commands and one-sided stop without moving hardware."""
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from aloha_piperx.examples import jog_prompt, main, paced_jog, run_jog
from aloha_piperx.ros_backend import RosBackend


class JogTests(unittest.TestCase):
    def test_locked_prompt_rejects_other_arm(self):
        backend = Mock()
        with patch('builtins.input', side_effect=['right x 2', 'x 5', 'quit']), patch(
            'aloha_piperx.examples.run_jog'
        ) as jog:
            jog_prompt(backend, 'left', False)
        jog.assert_called_once_with(backend, 'left', 'x', .005, demo=False)

    def test_stop_and_feedback_loss_hold_only_selected_arm(self):
        for stop in (True, False):
            with self.subTest(space=stop):
                backend = Mock()
                backend.pose_reached.side_effect = RuntimeError('feedback unavailable')
                listener = Mock()

                def make_listener(callback):
                    if stop:
                        backend.jog.side_effect = lambda *args, **kwargs: (callback(), (1, 2, 3))[1]
                    return listener

                with patch('aloha_piperx.examples.SpaceListener', side_effect=make_listener):
                    if stop:
                        run_jog(backend, 'right', 'x', .005)
                    else:
                        with self.assertRaises(RuntimeError):
                            run_jog(backend, 'right', 'x', .005)
                backend.hold_arm.assert_called_once_with('right')
                backend.send_joints.assert_not_called()
                listener.close.assert_called_once()

    def test_single_arm_hold_checks_and_publishes_only_that_side(self):
        backend = RosBackend.__new__(RosBackend)
        backend.lock = threading.Lock()
        backend.closed = False
        backend.spin_error = None
        backend.config = {}
        backend.q = {'left': ([.01] * 7, time.monotonic())}
        backend.publishers = {}
        backend.pose_publishers = {}
        backend.node = Mock()
        backend.node.count_publishers.return_value = 0
        backend.node.count_subscribers.return_value = 1
        backend._joint_publisher = Mock()
        backend._publish_joint_target = Mock()
        backend.hold_arm('left')
        backend._joint_publisher.assert_called_once_with('left')
        backend._publish_joint_target.assert_called_once_with(backend._joint_publisher.return_value, [.01] * 7)
        checked_topics = [call.args[0] for call in backend.node.count_publishers.call_args_list]
        self.assertNotIn('/joint_right_states', checked_topics)
        self.assertNotIn('/pos_right_cmd', checked_topics)

    def test_jog_accepts_pending_hold_verification(self):
        backend = Mock()
        argv = ['examples', 'jog', '--side', 'right', '--config', 'config.json']
        config = {'hold_verified': False, 'jog_verified': True}
        with patch.object(sys, 'argv', argv), patch(
            'aloha_piperx.examples.load_config', return_value=config
        ), patch('aloha_piperx.ros_backend.RosBackend', return_value=backend), patch(
            'builtins.input', side_effect=['OK', 'quit']
        ):
            self.assertIsNone(main())
        backend.prepare_arm.assert_called_once_with('right')
        backend.prepare_devices.assert_not_called()
        backend.jog.assert_not_called()
        backend.close.assert_called_once()

    def test_verify_reprompts_invalid_input_and_executes_multiple_moves(self):
        backend = Mock()
        backend.get_end_position.side_effect = [
            (0, 0, 0), (.005, 0, 0), (.005, 0, 0),
            (.005, 0, 0), (.005, 0, .003), (.005, 0, .003),
        ]
        backend.jog.side_effect = [(.005, 0, 0), (.005, 0, .003)]
        argv = ['examples', 'jog', '--side', 'right', '--verify', '--config', 'config.json']
        config = {'hold_verified': False, 'jog_verified': False}
        with patch.object(sys, 'argv', argv), patch(
            'aloha_piperx.examples.load_config', return_value=config
        ), patch('aloha_piperx.ros_backend.RosBackend', return_value=backend), patch(
            'builtins.input', side_effect=['OK', 'x x 5', 'x', 'x hello', 'q 5', 'x nan', 'x 1', 'x 21', 'x 5', 'z 3', 'quit']
        ), patch('aloha_piperx.examples.SpaceListener'), patch(
            'aloha_piperx.examples.time.monotonic', side_effect=[0., .1, .31, 1., 1.1, 1.31]
        ):
            self.assertIsNone(main())
        self.assertEqual([call.args for call in backend.jog.call_args_list], [
            ('right', 'x', .005), ('right', 'z', .003),
        ])
        backend.hold_arm.assert_not_called()
        backend.prepare_devices.assert_not_called()
        backend.prepare_arm.assert_called_once_with('right')
        self.assertEqual(config, {'hold_verified': False, 'jog_verified': False})

    def test_paced_jog_waits_between_millimeter_targets(self):
        backend = Mock()
        backend.get_jog_reference.return_value = ((.1, .2, .3), (0., 0., 0.), .02)
        actual = [.1, .2, .3]
        backend.get_end_position.side_effect = lambda side: tuple(actual)
        sends = []
        now = 0.

        def send(side, point, orientation, gripper, *, cancelled):
            sends.append((now, side, point, gripper))
            actual[:] = point
            return point

        def wait(seconds):
            nonlocal now
            now += seconds
            return False

        backend.send_jog_target.side_effect = send
        stopped = SimpleNamespace(wait=wait, is_set=lambda: False)
        with patch('aloha_piperx.examples.time.monotonic', side_effect=lambda: now):
            result = paced_jog(backend, 'right', 'z', -.003, 2., stopped)
        self.assertEqual(result, (.1, .2, .297))
        self.assertEqual(sends, [
            (.5, 'right', (.1, .2, .299), .02),
            (1., 'right', (.1, .2, .298), .02),
            (1.5, 'right', (.1, .2, .297), .02),
        ])
        backend.hold_arm.assert_not_called()

    def test_paced_jog_cancellation_prevents_later_targets(self):
        backend = Mock()
        backend.get_jog_reference.return_value = ((0., 0., 0.), (0., 0., 0.), .01)
        backend.get_end_position.side_effect = [(0., 0., 0.), (.001, 0., 0.)]
        backend.send_jog_target.return_value = (.001, 0., 0.)
        stopped = Mock()
        stopped.is_set.return_value = False
        stopped.wait.side_effect = [False, True]
        self.assertIsNone(paced_jog(backend, 'right', 'x', .003, 2., stopped))
        backend.send_jog_target.assert_called_once()
        backend.hold_arm.assert_called_once_with('right')

    def test_prepare_arm_reuses_existing_selected_driver(self):
        backend = Mock()
        backend.node.count_subscribers.return_value = 1
        RosBackend.prepare_arm(backend, 'right')
        backend._launch.assert_not_called()
        backend.check_control.assert_called_once_with('right')
        backend.get_arm_state.assert_called_once_with('right')
        backend.get_end_position.assert_called_once_with('right')
        self.assertNotIn('/joint_left_states', [c.args[0] for c in backend.node.count_subscribers.call_args_list])

    def test_prepare_arm_starts_only_selected_driver_when_absent(self):
        backend = Mock()
        backend.config = {'single_arm_script': '/example/start_single_arm.sh'}
        configured = False
        backend.node.get_node_names.return_value = []
        backend.node.count_publishers.return_value = 0
        backend.node.count_subscribers.side_effect = lambda topic: int(configured)
        process = Mock()
        process.poll.return_value = None
        backend._launch.return_value = process, '/example/right.log'

        def configure(argv):
            nonlocal configured
            self.assertEqual(argv, ['bash', '/example/start_single_arm.sh', 'configure', 'right'])
            return SimpleNamespace(returncode=0)

        def launch(key, *, argv):
            nonlocal configured
            configured = True
            return process, '/example/right.log'

        backend._launch.side_effect = launch
        with patch('aloha_piperx.ros_backend.time.monotonic', side_effect=[0, 2, 3]), patch(
            'aloha_piperx.ros_backend.subprocess.run', side_effect=configure
        ):
            RosBackend.prepare_arm(backend, 'right')
        backend._launch.assert_called_once_with(
            'arm_right_command', argv=['bash', '/example/start_single_arm.sh', 'run', 'right']
        )
        backend.check_control.assert_called_once_with('right')
        self.assertNotIn('/joint_left_states', [c.args[0] for c in backend.node.count_subscribers.call_args_list])

    def test_paced_timeout_reports_measured_pose_before_hold(self):
        backend = Mock()
        origin = (.08239, .01943, .14968)
        backend.get_jog_reference.return_value = (origin, (0., 0., 0.), .001)
        backend.get_end_position.return_value = origin
        backend.send_jog_target.return_value = (.083, .019, .150)
        backend.get_arm_diagnostics.return_value = 'arm_status=0x02 (无逆解)'
        now = 0.

        def wait(seconds):
            nonlocal now
            now += seconds
            return False

        stopped = SimpleNamespace(wait=wait, is_set=lambda: False)
        with patch('aloha_piperx.examples.time.monotonic', side_effect=lambda: now):
            with self.assertRaisesRegex(RuntimeError, '第 1 步.*82.39.*0.812.*无逆解'):
                paced_jog(backend, 'right', 'x', .003, 3., stopped)
        backend.send_jog_target.assert_called_once()
        backend.hold_arm.assert_called_once_with('right')

    def test_verify_timeout_reads_driver_status_before_sending_hold(self):
        backend = Mock()
        backend.get_end_position.return_value = (.08239, .01943, .14968)
        backend.jog.return_value = (.08739, .01943, .14968)
        backend.get_arm_diagnostics.return_value = 'motion_status=0x01'
        with patch('aloha_piperx.examples.SpaceListener'), patch(
            'aloha_piperx.examples.time.monotonic', side_effect=[0., 11.]
        ):
            with self.assertRaisesRegex(RuntimeError, '发送保持前.*5.000.*motion_status=0x01'):
                run_jog(backend, 'right', 'x', .005, verify=True)
        calls = [call[0] for call in backend.mock_calls]
        self.assertLess(calls.index('get_arm_diagnostics'), calls.index('hold_arm'))

    def test_fixed_move_p_uses_same_units_without_switching_after_send(self):
        from aloha_piperx.fixed_cartesian_driver import send_fixed_move_p
        from unittest.mock import call
        piper = Mock()
        send_fixed_move_p(piper, (.087635, .019484, .149651), (0, 0, 0), .0003, has_gripper=True)
        self.assertEqual(piper.mock_calls, [
            call.MotionCtrl_1(0, 0, 0),
            call.MotionCtrl_2(1, 0, 50, 0),
            call.EndPoseCtrl(88000, 19000, 150000, 0, 0, 0),
            call.GripperCtrl(300, 1000, 1, 0),
        ])

    def test_comparison_refuses_existing_driver(self):
        backend = Mock()
        backend.node.count_subscribers.return_value = 1
        with self.assertRaisesRegex(RuntimeError, '已有驱动'):
            RosBackend.prepare_arm(backend, 'right', fixed_move_p=True)
        backend._launch.assert_not_called()

    def test_verify_rejects_a_transient_in_tolerance_sample(self):
        backend = Mock()
        backend.get_end_position.side_effect = [
            (0., 0., 0.), (.005, 0., 0.), (.0044, -.0008, -.0011), (.0044, -.0008, -.0011)
        ]
        backend.jog.return_value = (.005, 0., 0.)
        backend.get_arm_diagnostics.return_value = 'motion_status=0x01'
        with patch('aloha_piperx.examples.SpaceListener'), patch(
            'aloha_piperx.examples.time.monotonic', side_effect=[0., .1, 10.1]
        ):
            with self.assertRaisesRegex(RuntimeError, '末端到位超时'):
                run_jog(backend, 'right', 'x', .005, verify=True)
        backend.hold_arm.assert_called_once_with('right')

    def test_jog_backend_accepts_20_mm_and_rejects_larger_step(self):
        backend = Mock()
        backend.get_jog_reference.return_value = ((.2, .05, .27), (0., 0., 0.), .01)
        RosBackend.jog(backend, 'right', 'x', .020)
        side, xyz, _, _ = backend.send_jog_target.call_args.args
        self.assertEqual(side, 'right')
        self.assertAlmostEqual(xyz[0], .22)
        with self.assertRaises(ValueError):
            RosBackend.jog(backend, 'right', 'x', .021)
        backend.send_jog_target.assert_called_once()
