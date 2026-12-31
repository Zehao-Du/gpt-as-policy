"""Read the same SDK fields used for /master/joint_* without enabling the arms."""
import argparse
import time
from contextlib import ExitStack
import os
import sys
from pathlib import Path
from read_master import channel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', choices=('left', 'right', 'both'), default='both')
    args = parser.parse_args()
    try:
        from piper_sdk import C_PiperInterface_V3
    except ImportError:
        if sys.executable == '/usr/bin/python3':
            raise
        os.execv('/usr/bin/python3', ['/usr/bin/python3', str(Path(__file__).resolve()), *sys.argv[1:]])
    arms = {}
    with ExitStack() as stack:
        for side in (('left', 'right') if args.side == 'both' else (args.side,)):
            arm = C_PiperInterface_V3(can_name=channel(side))
            arm.ConnectPort(piper_init=False)
            stack.callback(arm.DisconnectPort)
            arms[side] = arm
        time.sleep(5)
        for side, arm in arms.items():
            joints = arm.GetArmJointCtrl()
            grip = arm.GetArmGripperCtrl()
            feedback = arm.GetArmJointMsgs()
            angles = [getattr(joints.joint_ctrl, f'joint_{i}')/1000 for i in range(1, 7)]
            width = grip.gripper_ctrl.grippers_angle/1000
            print(f'{side} 主臂关节缓存 (°)：{angles}  SDK 时间戳 {joints.time_stamp}')
            print(f'{side} 主臂夹爪缓存：{width:.3f} mm  SDK 时间戳 {grip.time_stamp}')
            print(f'{side} 从臂关节反馈时间戳：{feedback.time_stamp}')
            if not joints.time_stamp or not grip.time_stamp:
                print('时间戳为 0 的字段尚未收到指令，其缓存值不能当作实测。')


if __name__ == '__main__':
    main()
