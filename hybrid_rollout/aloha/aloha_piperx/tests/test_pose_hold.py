import sys
import unittest
from unittest.mock import Mock, patch

from aloha_piperx.examples import main


class PoseHoldTests(unittest.TestCase):
    def test_routes_only_selected_arm_to_cartesian_hold(self):
        backend = Mock()
        argv = ['examples', 'hold_check', '--pose', '--side', 'right', '--config', 'config.json']
        with patch.object(sys, 'argv', argv), patch(
            'aloha_piperx.examples.load_config', return_value={}
        ), patch('aloha_piperx.ros_backend.RosBackend', return_value=backend), patch(
            'builtins.input', return_value='OK'
        ), patch('aloha_piperx.examples.run_pose_hold') as hold:
            main()
        hold.assert_called_once_with(backend, 'right', demo=False)
        backend.prepare_arm.assert_called_once_with('right')
        backend.prepare_devices.assert_not_called()
        backend.send_joints.assert_not_called()

    def test_republishes_snapshot_and_reports_measured_deviations(self):
        from aloha_piperx.examples import run_pose_hold

        backend = Mock()
        start = ((.18, .04, .32), (.3, .2, -.1), .026)
        backend.get_jog_reference.side_effect = [start, ((.181, .04, .32), start[1], .027)]
        backend.get_arm_state.side_effect = [{'position': [0.] * 7}, {'position': [.01] + [0.] * 6}]
        with patch('aloha_piperx.examples.SpaceListener'), patch(
            'aloha_piperx.examples.time.monotonic', side_effect=[0., 0., 3.]
        ), patch('builtins.print') as output:
            run_pose_hold(backend, 'left')
        backend.send_jog_target.assert_called_once()
        self.assertEqual(backend.send_jog_target.call_args.args, ('left', *start))
        backend.send_joints.assert_not_called()
        self.assertIn('1.000 mm', output.call_args.args[0])
        self.assertIn('0.010000 rad', output.call_args.args[0])
