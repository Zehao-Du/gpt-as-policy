"""用官方 pyAgxArm 查看 Piper X 关节状态，或低速移动一个关节。"""

import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pyAgxArm'))
from pyAgxArm import AgxArmFactory, create_agx_arm_config, resolve_firmware_profile


CHANNELS = {'left': 'can2', 'right': 'can1'}
JOINTS = range(1, 7)
SPEED_PERCENT = 3


@contextmanager
def connected(channel, profile, joint_limits=None):
    config = create_agx_arm_config(
        robot='piper_x', firmeware_version=profile, channel=channel, auto_connect=False,
        joint_limits=joint_limits,
    )
    arm = AgxArmFactory.create_arm(config)
    try:
        arm.connect()
        yield arm
    finally:
        arm.disconnect()


def fresh(message):
    if message is not None and 0 <= time.time() - message.timestamp <= 0.5:
        return message.msg


def wait_for(read, label, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = read()
        if value is not None:
            return value
        time.sleep(0.02)
    raise RuntimeError(f'{label}超时')


def read_joints(arm):
    # SDK 汇总关节角时，尚未收到的关节可能仍为初始值 0。
    groups = ('joint_12', 'joint_34', 'joint_56')
    if all(fresh(getattr(arm._parser, group, None)) is not None for group in groups):
        return fresh(arm.get_joint_angles())


def read_limits(arm):
    limits = []
    for joint in JOINTS:
        result = arm.get_joint_angle_vel_limits(joint, timeout=2.0)
        if result is None:
            raise RuntimeError(f'控制器未返回 J{joint} 限位')
        low, high = result.msg.min_angle_limit, result.msg.max_angle_limit
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise RuntimeError(f'控制器返回的 J{joint} 限位无效')
        limits.append((low, high))
    return limits


def check_status(arm):
    status = wait_for(lambda: fresh(arm.get_arm_status()), '读取控制器状态')
    if status.ctrl_mode == 2:
        raise RuntimeError('所选从臂仍处于示教模式，请先退出示教')
    error = int(str(status.err_code), 0)
    if status.ctrl_mode not in (0, 1) or status.arm_status != 0 or error != 0:
        raise RuntimeError(
            f'控制器状态不允许发送动作：ctrl_mode=0x{int(status.ctrl_mode):02x}，'
            f'arm_status=0x{int(status.arm_status):02x}，err_code=0x{error:x}'
        )


def move_joint(arm, side, joint, goal_deg, *, clip=True):
    check_status(arm)
    print(f'{side} J{joint} 输入 {goal_deg:.3f}°（绝对角度），SDK 速度 {SPEED_PERCENT}%')
    if clip:
        print('SDK 裁剪开启，六轴目标按两列限位的交集裁剪。')
    else:
        print('SDK 裁剪关闭，六轴目标按原值编码。控制器限位配置保持原样。')
    if input('请断开所选侧主臂，退出同侧其他控制程序并确认工作区。输入 OK 执行 > ').strip().upper() != 'OK':
        print('已取消。')
        return

    check_status(arm)
    wait_for(lambda: read_joints(arm), '读取当前关节角')
    wait_for(lambda: True if arm.enable() else None, 'SDK 使能')
    check_status(arm)
    target = list(wait_for(lambda: read_joints(arm), '读取使能后的关节角'))
    target[joint - 1] = math.radians(goal_deg)
    arm.set_joint_limits_enabled(clip)
    arm.set_speed_percent(SPEED_PERCENT)
    result = arm.move_j(target)
    sent_at = time.time()
    print(f'move_j() 返回 {result!r}。')
    time.sleep(0.5)

    def new_status():
        message = arm.get_arm_status()
        if message is not None and message.timestamp >= sent_at:
            return fresh(message)

    status = wait_for(new_status, '读取发送后的控制器状态')
    angles = wait_for(lambda: read_joints(arm), '读取发送后的关节角')
    print(f'发送后 J{joint} 实测 {math.degrees(angles[joint - 1]):.3f}°，'
          f'arm_status=0x{int(status.arm_status):02x}，'
          f'motion_status=0x{int(status.motion_status):02x}，err_code={status.err_code}')


def probe_sdk(joint, goal_deg):
    version = 'S-V1.9-1'
    profile = resolve_firmware_profile('piper_x', version)
    config = create_agx_arm_config(
        robot='piper_x', firmeware_version=profile, channel='vcan0', auto_connect=False,
    )
    arm = AgxArmFactory.create_arm(config)
    target = [0.0] * 6
    target[joint - 1] = math.radians(goal_deg)
    print(f'离线测试 SDK {profile} · J{joint} 输入 {goal_deg:+g}°')
    for enabled, label in ((False, '关闭'), (True, '开启')):
        arm.set_joint_limits_enabled(enabled)
        # 截获公开 move_j() 生成的消息。驱动始终未连接。
        with patch.object(arm, '_send_msg') as send:
            result = arm.move_j(target.copy())
        messages = (call.args[0] for call in send.call_args_list)
        value = next(getattr(msg, f'joint_{joint}') for msg in messages if hasattr(msg, f'joint_{joint}'))
        print(f'SDK 裁剪{label} · 编码目标 {value / 1000:+g}° · move_j() 返回 {result!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', choices=CHANNELS, help='left 使用 can2，right 使用 can1')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--move', nargs=2, metavar=('JOINT', 'DEG'), help='关节号 1–6 和绝对目标角度（度）')
    action.add_argument('--probe-sdk', nargs=2, metavar=('JOINT', 'DEG'), help='离线测试 SDK 处理目标角的结果')
    parser.add_argument('--joint-limits', choices=('clip', 'off'),
                        help='与 --move 一起使用，clip（默认）开启 SDK 裁剪，off 关闭')
    args = parser.parse_args()
    if args.joint_limits is not None and not args.move:
        parser.error('--joint-limits 需要与 --move 一起使用')
    requested = args.move or args.probe_sdk
    if requested:
        try:
            joint, angle = int(requested[0]), float(requested[1])
            if joint not in JOINTS or not math.isfinite(angle):
                raise ValueError
        except ValueError:
            parser.error('需要关节号 1–6 和有限的角度，例如 --probe-sdk 3 1')

    try:
        if args.probe_sdk:
            probe_sdk(joint, angle)
            return
        if args.side is None:
            parser.error('真机查看或运动需要指定 --side left 或 --side right')
        channel = CHANNELS[args.side]
        with connected(channel, 'default') as arm:
            wait_for(lambda: fresh(arm.get_arm_status()) if arm.get_fps() > 0 else None, '读取 CAN 状态')
            version = (arm.get_firmware(timeout=2.0) or {}).get('software_version')
            if not version:
                raise RuntimeError('控制器未返回固件版本')
        profile = resolve_firmware_profile('piper_x', version)
        with connected(channel, profile) as arm:
            controller_limits = read_limits(arm)
            current = wait_for(lambda: read_joints(arm), '读取六个关节角')
            sdk_limits = arm.get_config()['joint_limits']
            print(f'{args.side} · {channel} · {version} · SDK {profile}（单位：度）')
            print('关节   实测角度       控制器限位              SDK 限位')
            limits = {}
            for i, value, (low, high) in zip(JOINTS, current, controller_limits):
                sdk_low, sdk_high = sdk_limits[f'joint{i}']
                limits[f'joint{i}'] = (max(low, sdk_low), min(high, sdk_high))
                print(f'J{i}    {math.degrees(value):8.3f}    [{math.degrees(low):8.3f}, {math.degrees(high):8.3f}]'
                      f'    [{math.degrees(sdk_low):8.3f}, {math.degrees(sdk_high):8.3f}]')
        if args.move:
            clip = args.joint_limits != 'off'
            if clip:
                for name, (low, high) in limits.items():
                    if low > high:
                        raise RuntimeError(f'{name} 的控制器限位与 SDK 限位没有交集')
            with connected(channel, profile, joint_limits=limits if clip else None) as arm:
                move_joint(arm, args.side, joint, angle, clip=clip)
    except (OSError, RuntimeError, ValueError, OverflowError) as error:
        parser.exit(1, f'{error}\n')
    except (EOFError, KeyboardInterrupt):
        parser.exit(130, '\n已退出程序。\n')


if __name__ == '__main__':
    main()
