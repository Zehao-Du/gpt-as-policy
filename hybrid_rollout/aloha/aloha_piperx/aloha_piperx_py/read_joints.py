"""读取采集用 ROS 2 从臂反馈。"""
import argparse
import math
import subprocess
from pathlib import Path
import sys
import time


def report(angles, source):
    width = angles[6] if len(angles) >= 7 else None
    angles = angles[:6]
    if len(angles) != 6 or not all(map(math.isfinite, angles)):
        return False
    print(f'{source}  ' + '  '.join(
        f'J{i} {math.degrees(q):+.3f}°' for i, q in enumerate(angles, 1)) +
          (f'  夹爪 {width*1000:.2f} mm' if width is not None else ''), flush=True)
    return True


def read_ros(pending):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    masters = set(pending)
    def master(msg, side):
        if side in masters and len(msg.position) >= 7 and math.isfinite(msg.position[6]):
            print(f'{side} 主臂夹爪指令 {msg.position[6]*1000:.2f} mm', flush=True)
            masters.remove(side)

    def receive(msg, side):
        if side in pending and report(msg.position, "/puppet/joint_" + side):
            pending.remove(side)

    rclpy.init()
    node = rclpy.create_node('aloha_read_joints')
    try:
        for side in sorted(pending):
            node.create_subscription(JointState, '/master/joint_' + side,
                                     lambda msg, s=side: master(msg,s), qos_profile_sensor_data)
            node.create_subscription(JointState, '/puppet/joint_' + side,
                                     lambda msg, s=side: receive(msg, s), qos_profile_sensor_data)
        deadline = time.monotonic() + 2
        while (pending or masters) and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
        for side in sorted(masters):
            print(f'{side} 主臂 ROS 夹爪指令暂无反馈')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def read_can(sides):
    from read_master import channel as resolve_channel
    from arm import SdkArm, wait_for
    from can_bringup import prepare_can
    from pyAgxArm import AgxArmFactory, create_agx_arm_config

    for side in sides:
        channel = resolve_channel(side)
        channels = {side: channel}
        flags = int(Path('/sys/class/net', channel, 'flags').read_text().strip(), 16)
        if not flags & 1:
            if not sys.stdin.isatty() or input(f'{channel} 未启用，输入 Y 激活接口并读取：').strip().lower() != 'y':
                raise RuntimeError(f'{channel} 未启用')
            prepare_can(channels)
        config = create_agx_arm_config(
            robot='piper_x', firmeware_version='default', channel=channel,
            interface='socketcan', bitrate=1_000_000, auto_connect=False,
        )
        robot = AgxArmFactory.create_arm(config)
        gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        try:
            robot.connect()
            arm = SdkArm(robot, gripper)
            if not report(wait_for(arm.joints), f'{side} {channel} SDK'):
                raise RuntimeError(f'{channel} 六轴反馈无效')
            print(f'{side} {arm.gripper_readout()}')
        finally:
            robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description='优先读取采集话题，缺少反馈时直接从 CAN 读取')
    parser.add_argument('--side', choices=['left', 'right', 'both'], default='right')
    parser.add_argument('--sdk-read', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    pending = set(('left', 'right') if args.side == 'both' else [args.side])
    if args.sdk_read:
        read_can(sorted(pending))
        return 0
    try:
        read_ros(pending)
    except ImportError:
        pass
    if pending:
        print('采集话题未提供反馈，自动读取从臂 CAN。', flush=True)
        side = 'both' if len(pending) == 2 else pending.pop()
        python = Path.home() / 'miniforge3/envs/piperx/bin/python'
        return subprocess.run([str(python), str(Path(__file__).resolve()), '--side', side, '--sdk-read']).returncode
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
