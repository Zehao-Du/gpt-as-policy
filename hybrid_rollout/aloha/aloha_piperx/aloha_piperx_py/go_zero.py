"""交互查看六轴反馈，指定单关节绝对角度或六轴回零。"""
import argparse
import math
import sys
import time

from arm import MotionError, connect, wait_for
from can_bringup import prepare_can
from run import hold


def joint_feedback(arm, *, wait=False):
    if wait:
        try:
            values = wait_for(arm.joints, timeout=5)
        except MotionError as exc:
            raise MotionError("等待了 5 秒，仍未收到新鲜的六轴关节反馈，请检查从臂反馈和 CAN 状态") from exc
    else:
        values = arm.joints()
    if values is None or len(values) != 6 or not all(map(math.isfinite, values)):
        raise MotionError('未收到新鲜有效的六轴关节反馈')
    return values


def go_zero(arm, side, speed, demo, joint=None, angle_deg=None):
    angles = joint_feedback(arm)
    def make_target(feedback):
        target = [0.] * 6 if joint is None else list(feedback)
        if joint is not None:
            target[joint - 1] = math.radians(angle_deg)
        arm.check_joint_target(target)
        return target

    try:
        target = make_target(angles)
    except MotionError as exc:
        print(f'目标未发送：{exc}')
        return
    goal = '六轴均为 0°' if joint is None else f'J{joint} → {angle_deg:g}°（绝对角），其他轴保持实测角度'
    print(f'{side} 目标：{goal}，SDK 速度档 {speed}%。')
    if not demo and input('确认已断开对应主臂、退出其他控制程序且运动空间畅通。输入 OK 自动准备 CAN 控制并使能移动：').strip().upper() != 'OK':
        print('已取消。')
        return
    arm.switch_to_can()
    state = arm.mode_status()
    if state.ctrl_mode != 1 or state.teach_status not in (0, 2) or state.arm_status != 0:
        raise MotionError(f'未确认可执行的 CAN 状态：ctrl_mode={state.ctrl_mode}，'
                          f'teach_status={state.teach_status}，arm_status={state.arm_status}')
    arm.ready(speed)
    if joint is not None:
        target = make_target(joint_feedback(arm))
    settled = None
    next_report = 0.

    def arrived():
        nonlocal settled, next_report
        status = arm.inspect()
        values = joint_feedback(arm)
        index = max(range(6), key=lambda axis: abs(values[axis] - target[axis]))
        now = time.monotonic()
        if now >= next_report:
            print(f'距目标偏差最大：J{index + 1} {math.degrees(values[index] - target[index]):+.2f}°', flush=True)
            next_report = now + 1
        if abs(values[index] - target[index]) > .02 or (not demo and status.motion_status != 0):
            settled = None
        elif settled is None:
            settled = now
        elif now - settled >= .2:
            return True
        return None

    try:
        arm.move_j(target)
        wait_for(arrived, timeout=90)
    except (Exception, KeyboardInterrupt):
        hold(arm, side)
        raise
    print('关节零位已就位。' if joint is None else f'J{joint} 已到达 {angle_deg:g}° 目标容差内。')


def interactive(arm, side, speed, demo):
    while True:
        angles = joint_feedback(arm, wait=True)
        print('当前关节角：', '  '.join(
            f'J{i} {math.degrees(q):+.3f}°' for i, q in enumerate(angles, 1)))
        if not demo:
            print(arm.gripper_readout())
        print('【Z】六轴全部回零')
        print('【1–6】选择单关节    【回车】刷新角度    【Q】退出')
        choice = input('请选择并按回车 > ').strip().lower()
        if choice == 'q':
            return
        if not choice:
            continue
        if choice == 'z':
            go_zero(arm, side, speed, demo)
            continue
        if choice not in ('1', '2', '3', '4', '5', '6'):
            print('请输入 1–6、Z 或 Q。')
            continue
        raw = input(f'J{choice} 绝对目标角度（度，回车取消）> ').strip()
        if not raw:
            continue
        try:
            angle = float(raw)
            if not math.isfinite(angle):
                raise ValueError
        except ValueError:
            print('请输入有限的角度数值，例如 -5.5。')
            continue
        go_zero(arm, side, speed, demo, int(choice), angle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', choices=('left', 'right'), required=True)
    parser.add_argument('--speed-percent', type=int, default=3)
    parser.add_argument('--demo', action='store_true', help='使用模拟臂')
    args = parser.parse_args()
    if not 1 <= args.speed_percent <= 100:
        parser.error('速度档范围为 1–100')
    print('六轴回零快捷键：Z + 回车（进入菜单后可用）', flush=True)
    print('正在连接并读取六轴反馈…', flush=True)
    channels = {args.side: {'left': 'can2', 'right': 'can1'}[args.side]}
    try:
        if not args.demo:
            if not sys.stdin.isatty():
                raise MotionError('请在现场交互终端运行')
            prepare_can(channels)
        with connect(channels, 'piper_x', args.demo, grippers=True) as arms:
            interactive(arms[args.side], args.side, args.speed_percent, args.demo)
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print('已中断。')
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
