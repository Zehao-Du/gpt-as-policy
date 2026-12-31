"""Standalone terminal verifier for the official AgileX Python SDK."""
import argparse
from bisect import bisect_right
from heapq import merge
from itertools import groupby
import math
from operator import itemgetter
import sys
import time

from arm import MotionError, StartMisaligned, TARGET_ERRORS, TargetRejected, connect, verify_start, wait_for
from can_bringup import prepare_can
from contextlib import nullcontext, contextmanager
from threading import Event, Thread
from preview import episode_file, open_preview, playback_overlay


def load_replay(path, fps, sides=('left', 'right'), start_frame=0, *, clip_gripper=False):
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError('读取 HDF5 需要安装 h5py') from exc
    with h5py.File(episode_file(path), 'r') as data:
        tracks = {}
        for side in sides:
            key = f'arm/jointStatePosition/puppet{side.title()}'
            if key not in data:
                raise ValueError(f'缺少 {side} 从臂轨迹：{key}')
            master = f'arm/jointStatePosition/master{side.title()}'
            if master not in data:
                raise ValueError(f'缺少主臂夹爪目标：{master}，无法按主臂开度回放')
            puppet, leader = data[key], data[master]
            if puppet.ndim != 2 or puppet.shape[1] != 7 or leader.shape != puppet.shape:
                raise ValueError(f'{key} {puppet.shape} 与 {master} {leader.shape} 需要相同的 N×7 形状')
            rows = puppet[:].tolist()
            widths = leader[:, 6].tolist()
            outside = 0
            clipped = 0
            first_clip = None
            for i, (row, width) in enumerate(zip(rows, widths)):
                if not all(math.isfinite(q) for q in row[:6]):
                    raise ValueError(f'{key} 帧索引 {i}：关节角含无效数值')
                if clip_gripper and -.0001 <= width < 0:
                    if first_clip is None:
                        first_clip = (i, width)
                    clipped += 1
                    width = 0.
                if not 0 <= width <= .1:
                    raise ValueError(f'{master} 帧索引 {i}：主臂夹爪目标 {1000*width:.3f} mm 超出 0–100 mm')
                outside += not 0 <= row[6] <= .1
                row[6] = width
            label = {'right': '右', 'left': '左'}[side]
            print(f'【{label}侧回放 · 录制数据来源】')
            print(f'  J1–J6 目标 ← {label}从臂实测关节角（{key} 前 6 列）')
            print(f'  夹爪目标   ← {label}主臂夹爪指令（{master} 第 7 列）')
            print(f'  执行对象   → {label}从臂及其夹爪')
            if first_clip is not None:
                index, raw = first_clip
                print(f'  clip：主臂闭合附近负开度共 {clipped} 帧按 0 mm 回放，'
                      f'首处帧索引 {index}（{raw*1000:.3f} mm → 0 mm）。')
            if outside:
                print(f'  {label}从臂录制开度有 {outside} 帧不在 0–100 mm，仅作反馈。')
            tracks[side] = rows
        count = len(next(iter(tracks.values())))
        if count < 2 or any(len(track) != count for track in tracks.values()):
            raise ValueError('所选从臂轨迹每条至少两帧，双臂回放时帧数须一致')
        if fps is not None:
            times = [i / fps for i in range(count)]
        elif 'timestamp' in data:
            times = data['timestamp'][:].tolist()
            if (len(times) != count or not all(math.isfinite(t) for t in times)
                    or any(b <= a for a, b in zip(times, times[1:]))):
                raise ValueError('时间戳无效，请显式指定 --fps')
            times = [stamp - times[0] for stamp in times]
        else:
            raise ValueError('文件没有时间戳，请指定 --fps')
        if not 0 <= start_frame < count:
            raise ValueError(f'--start-frame 须在 0 至 {count - 1} 之间')
        return ({side: track[start_frame:] for side, track in tracks.items()},
                [stamp - times[start_frame] for stamp in times[start_frame:]])


DEFAULT_SEND_HZ = 30
DEFAULT_APPROACH_SPEED_PERCENT = 3
APPROACH_MAX_DEGREES = 30
NEAR_ZERO_DEGREES = 5
APPROACH_LIMITS = {
    'safe': {'near_zero_tol': math.radians(NEAR_ZERO_DEGREES), 'joint_tol': math.radians(APPROACH_MAX_DEGREES), 'grip_tol': None},
    'direct': {'joint_tol': None, 'grip_tol': None},
    'manual': {},
}


def preview_scene(episode, *, demo=False, start_frame=0):
    try:
        open_preview(episode, demo=demo, start_frame=start_frame)
        return True
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'无法打开相机预览：{exc}', file=sys.stderr)
        return False


def confirm_replay_start(arms, tracks, side, *, start_mode, episode, start_frame=0):
    limits = APPROACH_LIMITS[start_mode]
    steps = 2 if start_mode == 'manual' else 3
    guidance = {
        'safe': f'仅当该臂六轴均在零位 ±{NEAR_ZERO_DEGREES}° 内时，要求每轴距回放起点不超过 {APPROACH_MAX_DEGREES}°，夹爪初始开度不限。',
        'direct': '直接归位不限制与首帧的角度差，请确认当前位置到首帧的运动空间。',
        'manual': '手动对齐从臂和夹爪。',
    }[start_mode]
    while True:
        answer = input(f'[1/{steps}] 保留 {side} 主臂连接，按现场遥操作或示教流程调整。{guidance}'
                       '回车读取从臂当前姿态并与回放起点比对（只读）；P 查看相机叠图，Q 退出 > ').strip().lower()
        if answer == 'q':
            return False
        if answer == 'p':
            preview_scene(episode, start_frame=start_frame)
        if answer:
            continue
        try:
            verify_start(arms, tracks, **limits)
        except StartMisaligned as exc:
            print(exc)
            continue

        print('起点检查通过。下一步输入 OK 并通过复查后，从臂将慢速移到首帧，再调整夹爪。' if start_mode != 'manual'
              else '首帧对齐通过。')
        answer = input(f'[2/{steps}] 结束示教，按现场流程断开 {side} 主臂，退出对应侧 ROS/CAN 控制程序，'
                       '确认工作区。输入 OK 开始；回车返回对齐，Q 退出 > ').strip().lower()
        while answer not in ('ok', '', 'q'):
            answer = input('请输入 OK 开始，或按回车返回对齐，Q 退出 > ').strip().lower()
        if answer == 'q':
            return False
        if answer == 'ok':
            try:
                verify_start(arms, tracks, **limits)
            except StartMisaligned as exc:
                print(f'断开后姿态有变化，请按现场流程恢复遥操作，再重新对齐。\n{exc}')
            else:
                return True


def confirm_replay_can_mode(arms):
    for side, arm in arms.items():
        while True:
            status = arm.mode_status()
            if status.ctrl_mode in (0, 1) and status.teach_status in (0, 2):
                break
            if status.ctrl_mode != 2 and status.teach_status in (0, 2):
                raise MotionError(f'{side} 控制模式 {status.ctrl_mode}，请按厂商流程切换到 CAN')
            answer = input(f'{side} 仍处于示教状态。S 请求切换到 CAN，回车重新检查，Q 退出 > ').strip().lower()
            if answer == 'q':
                return False
            if answer != 's':
                continue
            if status.teach_status not in (0, 2):
                print(f'{side} 示教操作仍在进行，请先用现场示教控制结束，再输入 S。')
                continue
            try:
                arm.switch_to_can()
            except MotionError as exc:
                print(f'{side} 切换未完成：{exc}')
    return True


def confirm_playback(episode, start_frame=0):
    while True:
        answer = input('[3/3] 首帧已就位。回车开始回放，P 查看相机，Q 退出 > ').strip().lower()
        if not answer or answer == 'q':
            return not answer
        if answer == 'p':
            preview_scene(episode, start_frame=start_frame)


def move_to_replay_start(arms, tracks, *, check_limits, speed_percent=DEFAULT_APPROACH_SPEED_PERCENT,
                         start_mode='safe'):
    # Revalidate after enabling and before commanding any joint.
    verify_start(arms, tracks, **APPROACH_LIMITS[start_mode])
    joint_timeout = 90
    for side, arm in arms.items():
        target = tracks[side][0]

        def joints_arrived():
            arm.inspect()
            joints = arm.joints()
            if joints is not None and all(abs(a - b) <= .02 for a, b in zip(joints, target[:6])):
                return True
            return None

        def gripper_arrived():
            arm.inspect()
            width = arm.width()
            return True if width is not None and abs(width - target[6]) <= .002 else None

        arm.inspect()
        phase = '关节'
        try:
            print(f'{side} 正以 SDK {speed_percent}% 速度档就位。')
            arm.move_j(target[:6], check_limits=check_limits)
            wait_for(joints_arrived, timeout=joint_timeout)
            phase = '夹爪'
            arm.move_gripper(target[6])
            wait_for(gripper_arrived, timeout=10)
        except KeyboardInterrupt:
            hold(arm, side)
            raise
        except Exception as exc:
            hold(arm, side)
            raise MotionError(f'{side} 首帧{phase}就位失败：{exc}') from exc
        print(f'{side} 关节和夹爪已就位。')
    verify_start(arms, tracks, joint_tol=.02, grip_tol=.002)


def joint_sample_count(duration, send_hz):
    ticks = duration * send_hz
    if not math.isfinite(ticks):
        raise ValueError('按指定倍率计算的回放时长无效')
    # Round the final target up to a tick so the last two sends remain spaced.
    return math.ceil(ticks) + 1


def joint_events(tracks, times, send_hz):
    if send_hz is None:
        for index, stamp in enumerate(times):
            yield stamp, 'joint', {side: track[index][:6] for side, track in tracks.items()}
        return

    count = joint_sample_count(times[-1], send_hz)
    for tick in range(count - 1):
        stamp = tick / send_hz
        right = bisect_right(times, stamp)
        left = right - 1
        if stamp == times[left]:
            yield stamp, 'joint', {side: track[left][:6] for side, track in tracks.items()}
            continue
        weight = (stamp - times[left]) / (times[right] - times[left])
        targets = {
            side: [a if a == b else (1 - weight) * a + weight * b
                   for a, b in zip(track[left][:6], track[right][:6])]
            for side, track in tracks.items()
        }
        yield stamp, 'joint', targets
    yield (count - 1) / send_hz, 'joint', {side: track[-1][:6] for side, track in tracks.items()}


def gripper_events(tracks, times):
    for index, stamp in enumerate(times):
        widths = {
            side: track[index][6] for side, track in tracks.items()
            if index == 0 or track[index][6] != track[index - 1][6]
        }
        if widths:
            yield stamp, 'gripper', widths


@contextmanager
def gripper_monitor(arms):
    stopped = Event()
    def report():
        while not stopped.wait(.5):
            for side, arm in arms.items():
                try:
                    print(f'{side} {arm.gripper_readout()}', flush=True)
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f'{side} 夹爪反馈不可用：{exc}', flush=True)
    thread = Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()


def run_replay(arms, tracks, times, rate, *, check_limits=True, send_hz=DEFAULT_SEND_HZ, on_start=None):
    # Enable can change the live state, so recheck before sending targets.
    verify_start(arms, tracks)
    playback_times = [stamp / rate for stamp in times]
    by_time = itemgetter(0)
    events = merge(joint_events(tracks, playback_times, send_hz),
                   gripper_events(tracks, playback_times), key=by_time)
    max_delay = .2 if send_hz is None else min(.2, 1 / send_hz)
    if on_start:
        start = time.monotonic() + .05
        on_start(start)
    else:
        start = time.monotonic()
    sent = set()
    count = 0
    try:
        for stamp, batch in groupby(events, key=by_time):
            deadline = start + stamp
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            for side, arm in arms.items():
                arm.inspect()
                if arm.joints() is None:
                    raise MotionError(f'{side} 关节反馈过期')
            if time.monotonic() - deadline > max_delay:
                raise MotionError(f'回放调度落后超过 {max_delay * 1000:.1f} ms，已停止发送后续目标')
            for _, kind, targets in batch:
                for side, target in targets.items():
                    arm = arms[side]
                    sent.add(side)
                    if kind == 'joint':
                        arm.move_j(target, check_limits=check_limits)
                    else:
                        arm.move_gripper(target)
                if kind == 'joint':
                    count += 1
        print(f'已发送 {count} 组关节目标，正在等待末帧到位。')

        def reached_last():
            for side, arm in arms.items():
                arm.inspect()
                joints = arm.joints()
                width = arm.width()
                target = tracks[side][-1]
                if joints is None or width is None:
                    return None
                if math.dist(joints, target[:6]) > .03 or abs(width - target[6]) > .002:
                    return None
            return True

        wait_for(reached_last)
        side_label = {'left': '左', 'right': '右'}[next(iter(arms))] if len(arms) == 1 else '左右'
        print(f'{side_label}侧从臂和夹爪已进入末帧容差。')
    except (Exception, KeyboardInterrupt):
        for side in sent:
            hold(arms[side], side)
        raise


def hold(arm, side):
    try:
        arm.hold_joints()
        print(f'{side} 已发送当前关节位置作为保持目标。')
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'{side} 保持目标发送失败：{exc}', file=sys.stderr)


def wait_gripper_target(arm, target, sent_at):
    deadline = time.monotonic() + 5
    inside_since = None
    last_stamp = sent_at
    while True:
        arm.inspect(gripper=True)
        sample = arm.width_sample()
        if sample is not None and sample[1] > last_stamp:
            width, last_stamp = sample
            if abs(width - target) <= .001 + 1e-12:
                if inside_since is None:
                    inside_since = last_stamp
                if last_stamp - inside_since >= .2:
                    return width
            else:
                inside_since = None
        if time.monotonic() >= deadline:
            if sample is None or sample[1] <= sent_at:
                raise MotionError('夹爪没有收到命令后的新反馈')
            return None
        time.sleep(.02)


def interactive(arm, args):
    print('输入 state 查看反馈，quit 退出。')
    if args.command == 'jog':
        print(f'初始速度 {args.speed_percent}%。输入 speed 5 可把后续动作速度设为 5%。')
        print('执行 Jog 时 Ctrl+C 请求保持并退出。')
    while True:
        try:
            line = input('开度 mm > ' if args.command == 'gripper' else '方向与距离 mm（如 x 5）> ').strip()
        except EOFError:
            return
        if line == 'quit':
            return
        if args.command == 'jog' and line.lower().split()[:1] == ['speed']:
            try:
                _, value = line.split()
                speed = int(value)
                if not 1 <= speed <= 100:
                    raise ValueError
            except ValueError:
                print('请输入 speed 加 1–100 的整数，例如 speed 5。')
                continue
            arm.inspect(allow_target_error=True)
            arm.set_speed(speed)
            print(f'后续 Jog 速度已设为 {speed}%。')
            continue
        if line == 'state':
            if args.command == 'gripper':
                width = wait_for(arm.width)
                print(f'开度 {width*1000:.2f} mm')
            else:
                print(f'法兰 XYZ/RPY (m/rad) {wait_for(arm.pose)}')
            continue
        try:
            if args.command == 'gripper':
                width = float(line) / 1000
                if not 0 <= width <= .07:
                    raise ValueError('夹爪开度请输入 0–70 mm')
            else:
                axis, mm = line.lower().split()
                distance = float(mm) / 1000
                if axis not in 'xyz' or len(axis) != 1 or not 0 < abs(distance) <= .020:
                    raise ValueError('请输入 x/y/z 和不超过 20 mm 的非零位移')
        except ValueError as exc:
            print(f'输入无效，请重输。{exc}')
            continue
        if args.command == 'gripper':
            arm.inspect(gripper=True)
            wait_for(arm.width)
            sent_at = time.time()
            arm.move_gripper(width)
            actual = wait_gripper_target(arm, width, sent_at)
            if actual is None:
                measured = arm.width()
                if measured is None:
                    raise MotionError('夹爪已超时且反馈过期')
                print(f'等待 5 秒仍未稳定到位，目标 {width*1000:.2f} mm，实测 {measured*1000:.2f} mm。')
            else:
                print(f'已稳定到位，目标 {width*1000:.2f} mm，实测 {actual*1000:.2f} mm。')
            continue


        start = wait_for(arm.pose)
        target = list(start)
        target['xyz'.index(axis)] += distance
        prior = arm.inspect(allow_target_error=True)
        prior_rejection = prior is not None and prior.arm_status in TARGET_ERRORS
        sender = arm.robot.move_p if args.motion == 'p' else arm.robot.move_l
        print(f'目标 XYZ (mm) {tuple(round(v*1000, 3) for v in target[:3])}')
        try:
            sender(target)
            ignore_previous_until = time.monotonic() + .2 if prior_rejection else 0

            def at_target():
                status = arm.inspect(allow_target_error=time.monotonic() < ignore_previous_until)
                if status is not None and status.arm_status in TARGET_ERRORS:
                    return None
                actual = arm.pose()
                if actual is not None and math.dist(actual[:3], target[:3]) <= .001:
                    return actual

            actual = wait_for(at_target, timeout=10)
        except TargetRejected as exc:
            print(f'控制器拒绝此目标：{exc}。可输入其他方向、距离或 quit。')
            continue
        except (Exception, KeyboardInterrupt):
            hold(arm, args.side)
            raise
        print(f'实测位移 XYZ (mm) {tuple(round((b-a)*1000, 3) for a,b in zip(start[:3], actual[:3]))}')


def show_mode(arm, side):
    status = arm.mode_status()
    control = {0: '待机', 1: 'CAN 控制', 2: '示教'}.get(status.ctrl_mode, '其他模式')
    teaching = {0: '关闭', 1: '正在录制', 2: '录制已停止'}.get(status.teach_status, '其他状态')
    print(f'{side} 控制模式 {control}（ctrl_mode=0x{int(status.ctrl_mode):02x}），'
          f'示教{teaching}（teach_status=0x{int(status.teach_status):02x}）。')
    print(f'运动模式 {status.mode_feedback}，控制器状态 {status.arm_status}，故障码 {status.err_code}。')


def main():
    parser = argparse.ArgumentParser(
        description='通过官方 pyAgxArm 控制左右从臂，支持夹爪、Jog、状态与 HDF5 回放。',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""用法：python run.py [全局参数] 子命令 [子命令参数]
全局参数放在子命令之前，例如 --demo、--speed-percent 和 --left-can。

本机默认左臂 can2，右臂 can1。接口名是 Linux 网卡名，可用 ip -br link show type can 查看。
使用默认接口时，不需要填写 --left-can 或 --right-can。真机回放会按所选侧准备 1 Mbps CAN 接口。

示例：
  python run.py gripper --side right                    # 控制右夹爪
  python run.py --demo gripper --side left              # 模拟左夹爪
  python run.py --left-can can2 gripper --side left      # 指定左臂接口为 can2
  python run.py --speed-percent 5 jog --side right       # 以 5% 控制器速度 Jog
  python run.py mode status --side right                # 只读查看右臂模式
  python run.py replay EPISODE.hdf5                      # 打开场景叠图
  python run.py --demo replay EPISODE.hdf5 --execute     # 模拟回放
  python run.py replay EPISODE.hdf5 --side right --rate 0.5 --execute  # 只回放右侧，半速调度

查看具体输入方法：python run.py gripper -h 或 python run.py replay -h
""",
    )
    parser.add_argument('--model', choices=['piper_x', 'piper', 'piper_h', 'piper_l'], default='piper_x',
                        help='使用现场机型对应的 SDK 驱动（默认 piper_x）')
    parser.add_argument('--left-can', metavar='接口名', default='can2',
                        help='左从臂 Linux SocketCAN 接口，例如 can2（默认 can2）')
    parser.add_argument('--right-can', metavar='接口名', default='can1',
                        help='右从臂 Linux SocketCAN 接口，例如 can1（默认 can1）')
    parser.add_argument('--demo', action='store_true', help='使用模拟设备，无需启用 CAN')
    parser.add_argument('--speed-percent', type=int, metavar='百分比', default=10,
                        help='Jog 或回放的机械臂速度百分比，1–100（默认 10）；夹爪不使用此参数')
    commands = parser.add_subparsers(dest='command', required=True, metavar='子命令')
    gripper = commands.add_parser(
        'gripper', help='按毫米控制指定侧的夹爪',
        description='选定夹爪后输入 0–70 的毫米开度，例如 20 或 0。输入 state 读开度，quit 退出。',
    )
    gripper.add_argument('--side', choices=['left', 'right'], required=True,
                         help='操作左夹爪（left）或右夹爪（right）')
    jog = commands.add_parser(
        'jog', help='交互控制指定侧法兰的相对位移',
        description='输入方向和距离，例如 x 5 或 z -3，单位毫米。输入 speed 5 调整后续速度，state 查看位置，quit 退出。',
    )
    jog.add_argument('--side', choices=['left', 'right'], help='操作侧，省略时在终端选择')
    jog.add_argument('--motion', choices=['p', 'l'], default='p',
                     help='p 为点到点，l 为末端直线（默认 p）')
    mode = commands.add_parser('mode', help='查看控制状态或请求切换到 CAN 控制')
    mode.add_argument('action', choices=['status', 'switch'],
                      help='status 只读取当前模式；switch 请求切换到 CAN 控制')
    mode.add_argument('--side', choices=['left', 'right'], required=True, help='要查询或切换的从臂')
    replay = commands.add_parser(
        'replay', help='检查或回放 HDF5 中的单侧或双侧从臂轨迹',
        description='按记录时间调度所选从臂的六关节和夹爪开度。默认打开所选起始帧的场景叠图；加 --execute 后确认并慢速就位，再开始回放。',
    )
    replay.add_argument('episode', metavar='数据路径',
                        help='HDF5 文件路径，或包含同名 HDF5 的 episode 目录，例如 data/episode0')
    replay.add_argument('--side', choices=['left', 'right', 'both'], default='both',
                        help='选择左侧、右侧或双侧（默认 both）。单侧只连接所选臂')
    replay.add_argument('--start-frame', type=int, default=0, help='回放起始帧索引，从 0 开始；叠图使用同一帧')
    advanced = replay.add_argument_group('高级：时间覆盖、发点与就位')
    advanced.add_argument('--source-fps', '--fps', dest='fps', type=float, metavar='Hz',
                        help='只在需要覆盖采集时间时指定，如 --fps 30；默认使用记录时间戳')
    replay.add_argument('--playback-speed', '--rate', dest='rate', type=float, metavar='倍率', default=1.,
                        help='轨迹发送倍率，0.5 为半速调度，1 为原始时间（默认 1）')
    timing = advanced.add_mutually_exclusive_group()
    timing.add_argument('--command-hz', '--send-hz', dest='send_hz', type=int, metavar='Hz', default=DEFAULT_SEND_HZ,
                        help='插值后发送关节目标的固定频率，范围 1–200 Hz')
    timing.add_argument('--recorded-timing', action='store_true',
                        help='按录制帧的时间发关节目标，频率随 --rate 改变')
    replay.add_argument('--joint-limits', choices=['strict', 'clip', 'off'], default='strict',
                        help='strict 越限即拒绝（默认）；clip 用官方 SDK 裁剪；'
                             'off 跳过机型限位，仍受 SDK 基础范围及真机控制器约束')
    advanced.add_argument('--move-to-start', action=argparse.BooleanOptionalAction, default=True,
                        help=f'默认慢速就位，接近零位时各关节与起点最多相差 {APPROACH_MAX_DEGREES}°，夹爪初始开度不限。'
                             '关闭时手动对齐关节和夹爪')
    advanced.add_argument('--start-mode', choices=['safe', 'direct'], default='safe',
                        help='safe 仅在当前六轴均接近零位时检查 30° 起点差值；direct 不限制初始角度差，仍低速就位')
    replay.add_argument('--live-overlay', action='store_true', help='回放执行期间实时叠加当前相机和同步录制帧')
    replay.add_argument('--preview', action=argparse.BooleanOptionalAction, default=True,
                        help='默认打开起始帧场景预览；--no-preview 跳过')
    advanced.add_argument('--approach-speed-percent', '--start-speed-percent', dest='start_speed_percent', type=int, metavar='百分比',
                        default=DEFAULT_APPROACH_SPEED_PERCENT,
                        help='首帧关节就位的 SDK 速度档，范围 1–100，仅慢速就位时生效')
    replay.add_argument('--execute', action='store_true',
                        help='执行真机回放。省略时仅检查数据和预览；全局加 --demo 时仅模拟执行')
    args = parser.parse_args()
    if not 1 <= args.speed_percent <= 100:
        parser.error('--speed-percent 范围 1–100')
    channels = {'left': args.left_can, 'right': args.right_can}
    try:
        if args.command == 'jog' and args.side is None:
            if not args.demo and not sys.stdin.isatty():
                raise ValueError('请在现场终端选择 Jog 的手臂')
            while args.side is None:
                side = input('选择 Jog 的手臂（left / right，或 quit）> ').strip().lower()
                if side == 'quit':
                    return 0
                if side in channels:
                    args.side = side
                else:
                    print('请输入 left 或 right。')
        if args.command == 'replay':
            if args.start_mode == 'direct' and not args.move_to_start:
                raise ValueError('--start-mode direct 需要启用 --move-to-start')
            if not 1 <= args.send_hz <= 200:
                raise ValueError('--send-hz 范围 1–200 Hz')
            send_hz = None if args.recorded_timing else args.send_hz
            if not 1 <= args.start_speed_percent <= 100:
                raise ValueError('--start-speed-percent 范围 1–100')
            if args.fps is not None and not 0 < args.fps <= 200:
                raise ValueError('--fps 须在 (0, 200]')
            if not math.isfinite(args.rate) or args.rate <= 0:
                raise ValueError('--rate 必须为正有限数')
            if args.side != 'both':
                channels = {args.side: channels[args.side]}
            tracks, times = load_replay(args.episode, args.fps, sides=tuple(channels), start_frame=args.start_frame,
                                        clip_gripper=args.joint_limits == 'clip')
            duration = times[-1] / args.rate
            if not math.isfinite(duration):
                raise ValueError('按指定倍率计算的回放时长无效')
            print(f'从原始帧索引 {args.start_frame} 开始，剩余轨迹 {len(times)} 帧，调度时长 {duration:.2f}s，回放侧 {args.side}。')
            if send_hz is None:
                print('关节按录制帧发送，夹爪按录制时间发送。')
            else:
                count = joint_sample_count(duration, send_hz)
                print(f'关节以 {send_hz} Hz 线性插值发送，共 {count} 组目标；夹爪按录制时间发送。')
            for side, track in tracks.items():
                print(f'{side} 起点关节(rad) {track[0][:6]}，主臂夹爪目标 {track[0][6]*1000:.2f} mm')
            if args.preview:
                print('先对照录制首帧摆放物体。滑块调节首帧占比，Esc 关闭窗口后返回终端。', flush=True)
                if not preview_scene(args.episode, demo=args.demo, start_frame=args.start_frame):
                    return 1
            if not args.execute:
                return 0
            print(f'回放关节限位模式 {args.joint_limits}。')
            if len(set(channels.values())) != len(channels):
                raise ValueError('左右臂需要不同的 CAN 接口')
        else:
            channels = {args.side: channels[args.side]}

        reading_mode = args.command == 'mode' and args.action == 'status'
        if not args.demo and not reading_mode:
            if not sys.stdin.isatty():
                raise ValueError('真机测试需要在现场终端人工确认')
            side_label = {'left': '左侧', 'right': '右侧', 'both': '双侧'}[args.side]
            if args.command == 'replay':
                prepare_can(channels)
                print(f'请先保留 {side_label} 主臂连接，接下来检查对齐，再提示断开。')
            else:
                if args.command in ('mode', 'jog'):
                    print('若需切换控制模式，请先确认机械臂稳定且工作区无人。')
                if input(f'请按现场流程断开 {side_label} 主臂，退出对应侧的 ROS/CAN 控制程序，确认工作区。输入 OK：').strip().upper() != 'OK':
                    return 0
        with connect(channels, args.model, args.demo, grippers=args.command in ('gripper', 'replay')) as arms:
            if args.command == 'mode':
                if reading_mode:
                    show_mode(arms[args.side], args.side)
                else:
                    arms[args.side].switch_to_can()
                return 0
            if args.command == 'jog':
                arms[args.side].switch_to_can()
            check_limits = args.command != 'replay' or args.joint_limits != 'off'
            approach = args.command == 'replay' and args.move_to_start
            if args.command == 'replay':
                if args.joint_limits == 'clip':
                    # Use the SDK's effective targets for both alignment and completion checks.
                    tracks = {
                        side: [arm.clip_joint_target(row[:6]) + row[6:] for row in tracks[side]]
                        for side, arm in arms.items()
                    }
                    for side, track in tracks.items():
                        print(f'{side} 裁剪后首帧 {track[0]}')
                elif check_limits:
                    for side, arm in arms.items():
                        for index, row in enumerate(tracks[side]):
                            try:
                                arm.check_joint_target(row[:6])
                            except MotionError as exc:
                                raise MotionError(f'{side} 第 {args.start_frame + index + 1} 帧：{exc}') from exc
                if args.demo:
                    # Simulate the operator having aligned the robot to the first frame.
                    for side, arm in arms.items():
                        first = tracks[side][0]
                        arm.move_j(first[:6])
                        arm.move_gripper(first[6])
                    verify_start(arms, tracks)
                else:
                    if not confirm_replay_start(arms, tracks, side_label,
                                                start_mode=args.start_mode if approach else 'manual',
                                                episode=args.episode, start_frame=args.start_frame):
                        return 0
                    if not confirm_replay_can_mode(arms):
                        return 0
                    verify_start(arms, tracks, **APPROACH_LIMITS[args.start_mode if approach else 'manual'])
            for arm in arms.values():
                arm.ready(args.start_speed_percent if approach else args.speed_percent,
                          enable_arm=args.command != 'gripper',
                          allow_target_error=args.command == 'jog', sdk_joint_limits=check_limits)
            if args.command == 'replay':
                if approach:
                    move_to_replay_start(arms, tracks, check_limits=check_limits,
                                         speed_percent=args.start_speed_percent, start_mode=args.start_mode)
                    if not args.demo and not confirm_playback(args.episode, args.start_frame):
                        return 0
                    verify_start(arms, tracks, joint_tol=.02, grip_tol=.002)
                    for arm in arms.values():
                        arm.set_speed(args.speed_percent)
                overlay = playback_overlay(args.episode, args.start_frame, times, args.rate, args.demo) if args.live_overlay else nullcontext()
                with overlay as on_start, (nullcontext() if args.demo else gripper_monitor(arms)):
                    print(f"【开始回放】{'、'.join('右' if side == 'right' else '左' for side in tracks)}从臂执行：关节跟随录制从臂，夹爪跟随录制主臂。", flush=True)
                    run_replay(arms, tracks, times, args.rate, check_limits=check_limits,
                               send_hz=send_hz, on_start=on_start)
            else:
                interactive(arms[args.side], args)
        return 0
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print('\n已结束。')
        return 130
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
