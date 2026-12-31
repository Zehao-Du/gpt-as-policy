"""Small terminal examples using only public package objects."""
import argparse
import math
import sys
import threading
import time
from .config import JOG_MAX_STEP_MM, load_config
from .controller import Controller
from .mock import MockBackend
from .terminal import SpaceListener


def _orientation_quaternion(rpy):
    roll, pitch, yaw = (value / 2 for value in rpy)
    cr, cp, cy = map(math.cos, (roll, pitch, yaw))
    sr, sp, sy = map(math.sin, (roll, pitch, yaw))
    return (sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy,
            cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy)


def run_pose_hold(backend, side, *, demo=False):
    """Send one Cartesian target from fresh feedback and measure any motion."""
    if demo:
        print(f'模拟 {side} 末端原位回发。')
        return
    print(f'{side} 末端原位回发。请保持从臂静止，按空格停止。')
    stopped = threading.Event()
    listener = SpaceListener(stopped.set)
    sent = False
    observed = False
    try:
        listener.start()
        sampled_at = time.monotonic()
        xyz, rpy, gripper = backend.get_jog_reference(side)
        joints = backend.get_arm_state(side)['position']
        reference = _orientation_quaternion(rpy)

        def cancelled():
            return stopped.is_set() or time.monotonic() - sampled_at > .5

        target = backend.send_jog_target(side, xyz, rpy, gripper, cancelled=cancelled)
        if target is None:
            print('已取消原位回发，未发送末端目标。')
            return
        sent = True
        print(f'已发布 {side} PosCmd，XYZ (m) = {xyz}，RPY (rad) = {rpy}，夹爪 (m) = {gripper}。')
        max_xyz = max_angle = max_joint = max_gripper = 0.
        deadline = time.monotonic() + 2
        while not stopped.is_set():
            actual_xyz, actual_rpy, actual_gripper = backend.get_jog_reference(side)
            actual_joints = backend.get_arm_state(side)['position']
            orientation = _orientation_quaternion(actual_rpy)
            dot = abs(sum(a*b for a, b in zip(reference, orientation)))
            max_angle = max(max_angle, 2 * math.acos(min(1., dot)))
            max_xyz = max(max_xyz, math.dist(xyz, actual_xyz))
            max_joint = max(max_joint, *(abs(a-b) for a, b in zip(joints[:6], actual_joints[:6])))
            max_gripper = max(max_gripper, abs(gripper - actual_gripper))
            if time.monotonic() >= deadline:
                observed = True
                break
            stopped.wait(.02)
        if observed:
            print(f'2 秒内实测最大偏差  XYZ {max_xyz*1000:.3f} mm，'
                  f'姿态 {math.degrees(max_angle):.3f}°，'
                  f'关节 {max_joint:.6f} rad，夹爪 {max_gripper*1000:.3f} mm。')
    finally:
        try:
            if sent and not observed:
                try:
                    backend.hold_arm(side)
                    print(f'已向 {side} 从臂发送当前位置保持目标。')
                except RuntimeError as exc:
                    print(f'{side} 保持失败：{exc}')
        finally:
            listener.close()


def jog_waypoints(origin, axis, distance):
    """Vendor PosCmd quantizes XYZ to whole millimeters."""
    count = round(abs(distance) * 1000)
    if not math.isclose(abs(distance) * 1000, count, abs_tol=1e-8) or count < 1:
        raise ValueError('设置 --speed 时，位移须为整毫米')
    origin_mm = [round(v * 1000) for v in origin]
    index = 'xyz'.index(axis)
    direction = 1 if distance > 0 else -1
    for step in range(1, count + 1):
        target_mm = origin_mm.copy()
        target_mm[index] += direction * step
        yield tuple(v / 1000 for v in target_mm)


def paced_jog(backend, side, axis, distance, speed, stopped):
    origin, orientation, gripper = backend.get_jog_reference(side)
    interval = 1.0 / speed
    last_send = time.monotonic()
    sent = False
    try:
        for index, point in enumerate(jog_waypoints(origin, axis, distance), start=1):
            if stopped.wait(max(0, last_send + interval - time.monotonic())):
                return None
            actual = backend.get_end_position(side)
            if math.dist(actual, point) > .002:
                raise RuntimeError('实测末端偏离当前小步目标，已停止发送后续目标')
            target = backend.send_jog_target(side, point, orientation, gripper, cancelled=stopped.is_set)
            if target is None:
                return None
            sent = True
            last_send = time.monotonic()
            deadline = last_send + 3.0
            while not stopped.is_set():
                backend.check_control(side)
                measured = backend.get_end_position(side)
                error_mm = math.dist(measured, target) * 1000
                if error_mm <= .8:
                    break
                if time.monotonic() >= deadline:
                    target_mm = tuple(round(v * 1000, 3) for v in target)
                    measured_mm = tuple(round(v * 1000, 3) for v in measured)
                    diagnostics = backend.get_arm_diagnostics(side)
                    raise RuntimeError(
                        f'第 {index} 步等待 3 秒未到位。目标 XYZ {target_mm} mm，'
                        f'实测 XYZ {measured_mm} mm，残差 {error_mm:.3f} mm（容差 0.800 mm）。'
                        f'驱动状态：{diagnostics}')
                stopped.wait(.02)
            if stopped.is_set():
                return None
        sent = False
        return target
    finally:
        if sent:
            try:
                backend.hold_arm(side)
                print(f'已向 {side} 从臂发送当前位置保持目标')
            except RuntimeError as exc:
                print(f'{side} 保持失败：{exc}')


def validate_jog_input(axis, distance, *, verify, speed):
    if axis not in ('x', 'y', 'z'):
        raise ValueError('方向须为 x、y 或 z')
    if not math.isfinite(distance) or not 0 < abs(distance) <= JOG_MAX_STEP_MM / 1000:
        raise ValueError(f'单次位移绝对值须大于 0 且不超过 {JOG_MAX_STEP_MM} mm')
    if verify and abs(distance) < .002:
        raise ValueError('验证位移至少 2 mm，便于从反馈中区分是否到位')
    if speed is not None and not math.isclose(abs(distance) * 1000, round(abs(distance) * 1000), abs_tol=1e-8):
        raise ValueError('设置 --speed 时，位移须为整毫米')


def run_jog(backend, side, axis, distance, *, demo=False, verify=False, speed=None):
    validate_jog_input(axis, distance, verify=verify, speed=speed)
    if speed is not None:
        print(f'目标推进速度 {speed:g} mm/s，按 1 mm 小步发送。')
    if demo:
        print(f'模拟 jog {side} {axis} {distance * 1000:g} mm')
        return
    start = backend.get_end_position(side) if verify else None
    print('根据当前实测末端位置设置目标。按空格停止。')
    if verify:
        print(f'{side} 起点 XYZ (mm) = {tuple(round(v*1000, 2) for v in start)}')
    stopped = threading.Event()
    listener = SpaceListener(stopped.set)
    target = None
    arrived = False
    settled_position = None
    try:
        listener.start()
        if speed is not None:
            paced_target = paced_jog(backend, side, axis, distance, speed, stopped)
            if paced_target is not None:
                target = paced_target
                arrived = True
                if verify:
                    print(f'目标 XYZ (mm) = {tuple(round(v*1000, 2) for v in target)}')
            return
        target = backend.jog(side, axis, distance, cancelled=stopped.is_set)
        if target is None:
            print('已取消本次移动')
            return
        if verify:
            print(f'目标 XYZ (mm) = {tuple(round(v*1000, 2) for v in target)}')
        deadline = time.monotonic() + 10
        inside_since = None
        while not stopped.is_set():
            backend.check_control(side)
            if verify:
                measured = backend.get_end_position(side)
                now = time.monotonic()
                if math.dist(measured, target) <= .001:
                    if inside_since is None:
                        inside_since = now
                    reached = now - inside_since >= .2
                else:
                    inside_since = None
                    reached = False
            else:
                reached = backend.pose_reached(side, target)
                now = time.monotonic()
            if reached:
                arrived = True
                if verify:
                    settled_position = measured
                return
            if now > deadline:
                diagnostics = backend.get_arm_diagnostics(side)
                if verify:
                    pose_mm = tuple(round(value * 1000, 3) for value in measured)
                    error_mm = math.dist(measured, target) * 1000
                    raise RuntimeError(
                        f'末端到位超时（10 秒）。发送保持前实测 XYZ {pose_mm} mm，'
                        f'距请求目标 {error_mm:.3f} mm。驱动状态：{diagnostics}')
                raise RuntimeError(f'末端到位超时（10 秒）。驱动状态：{diagnostics}')
            time.sleep(.02)
    finally:
        try:
            if target is not None and not arrived:
                try:
                    backend.hold_arm(side)
                    print(f'已向 {side} 从臂发送当前位置保持目标')
                except RuntimeError as exc:
                    print(f'{side} 保持失败：{exc}')
        finally:
            listener.close()
        if verify and target is not None:
            try:
                final = settled_position if settled_position is not None else backend.get_end_position(side)
                delta = tuple(round((b-a)*1000, 2) for a,b in zip(start, final))
                error = math.dist(final, target)*1000
                print(f'实测 XYZ 位移 (mm) = {delta}，距目标 {error:.2f} mm。')
            except RuntimeError as exc:
                print(f'无法读取结束位置：{exc}')
            print('本条验证结束，配置中的验证标记未修改。')


def jog_verify(backend, side, demo, speed=None):
    print(f'Jog 验证。每条位移 2–{JOG_MAX_STEP_MM} mm，可连续输入。空格停止当前动作，quit 退出。')
    print('确认该方向有足够空间，再输入方向和距离；例如 x 5。')
    while True:
        line = input(f'{side} 验证 > x/y/z 距离mm 或 quit > ').strip()
        if line == 'quit':
            return
        parts = line.split()
        if len(parts) != 2:
            print('格式不对，请重新输入方向和距离，例如 x 5。')
            continue
        axis, value = parts
        try:
            distance = float(value) / 1000
        except ValueError:
            print('距离请输入数字，单位是毫米，例如 x 5。')
            continue
        try:
            validate_jog_input(axis, distance, verify=True, speed=speed)
        except ValueError as exc:
            print(f'{exc}，请重新输入。')
            continue
        run_jog(backend, side, axis, distance, demo=demo, verify=True, speed=speed)


def jog_prompt(backend, locked_side, demo, speed=None):
    prompt = f'{locked_side} > x/y/z 距离mm；state；quit > ' if locked_side else 'left/right x/y/z 距离mm；state；quit > '
    while True:
        line = input(prompt).strip()
        if line == 'quit':
            return
        try:
            if line == 'state':
                print(backend.get_arm_state(locked_side) if locked_side and not demo else backend.get_state())
                continue
            parts = line.split()
            if locked_side and len(parts) == 2:
                side, (axis, mm) = locked_side, parts
            else:
                side, axis, mm = parts
            if side not in ('left', 'right') or (locked_side and side != locked_side):
                raise ValueError(f'本次只允许 {locked_side}' if locked_side else '请选择 left 或 right')
            options = {} if speed is None else {'speed': speed}
            run_jog(backend, side, axis, float(mm) / 1000, demo=demo, **options)
        except (ValueError, RuntimeError) as exc:
            print(exc)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['read_state','gripper','jog','hold_check'])
    p.add_argument('--config',required=True);p.add_argument('--demo',action='store_true')
    p.add_argument('--side', choices=['left', 'right'], help='选择单侧从臂用于 jog 或末端保持验证')
    p.add_argument('--pose', action='store_true', help='hold_check 单次回发当前末端位姿')
    p.add_argument('--verify', action='store_true', help='单臂 Jog 验证，可连续输入')
    p.add_argument('--speed', type=float, metavar='MM/S', help='jog 的目标推进速度，0.1–10 mm/s')
    p.add_argument('--fixed-move-p', action='store_true', help='验证时使用固定 MOVE_P 对照驱动')
    a=p.parse_args()
    if a.fixed_move_p and (a.mode != 'jog' or not a.verify or not a.side or a.speed is not None):
        p.error('--fixed-move-p 只用于指定侧的 jog --verify，不能同时设置 --speed')
    if a.speed is not None and (a.mode != 'jog' or not .1 <= a.speed <= 10):
        p.error('--speed 仅用于 jog，范围为 0.1–10 mm/s')
    if a.verify and (a.mode != 'jog' or not a.side):
        p.error('--verify 需要 jog --side left 或 jog --side right')
    if a.pose and (a.mode != 'hold_check' or not a.side):
        p.error('--pose 需要 hold_check --side left 或 hold_check --side right')
    if a.side and a.mode != 'jog' and not a.pose:
        p.error('--side 仅用于 jog 或 hold_check --pose')
    cfg=load_config(a.config)
    if a.demo:backend=MockBackend()
    else:
        from .ros_backend import RosBackend
        backend=RosBackend(cfg)
    try:
        if a.mode=='read_state':
            print('只读状态：不会启动驱动或发布动作。Ctrl-C退出。')
            while True:
                try:print(backend.get_state(),flush=True)
                except RuntimeError as exc:print(exc,flush=True)
                time.sleep(.5)
        if a.demo:
            notice = '模拟模式。输入 OK 体验确认流程：'
        elif a.side:
            arm = '左' if a.side == 'left' else '右'
            notice = f'请拔掉{arm}侧主臂航插线，保持另一侧原状，确认运动空间。'
            notice += '如需启动该侧驱动，自动使能可能使该侧夹爪动作。'
            notice += '输入 OK：'
        else:
            notice = '请拔掉双侧主臂航插线，确认运动空间；启动驱动可能使夹爪运动。输入 OK：'
        if input(notice).strip().upper() != 'OK':
            return
        if not a.demo and a.mode == 'gripper' and not cfg.get('hold_verified', False):
            raise ValueError('先执行 hold_check 实机验证保持，再设置 hold_verified')
        if a.mode == 'jog' and not a.demo and not a.verify and not cfg.get('jog_verified', False):
            raise ValueError('请先用 jog --side left/right --verify 核实末端运动，再设置 jog_verified')
        if a.mode == 'jog' and not a.demo and not cfg.get('hold_verified', False):
            print('空格会发送所选从臂的当前位置保持目标，实际停止效果尚未验证。', flush=True)
        if a.pose or (a.mode == 'jog' and (a.side or a.demo)):
            if not a.demo:
                if a.fixed_move_p:
                    backend.prepare_arm(a.side, fixed_move_p=True)
                else:
                    backend.prepare_arm(a.side)
            if a.pose:
                run_pose_hold(backend, a.side, demo=a.demo)
            elif a.verify:
                if a.fixed_move_p:
                    print('固定 MOVE_P 对照：发送目标后保持同一运动模式。')
                jog_verify(backend, a.side, a.demo, a.speed)
            else:
                jog_prompt(backend, a.side, a.demo, a.speed)
            return
        backend.prepare_devices(arms=True);deadline=time.monotonic()+35
        while True:
            try:backend.get_state();backend.check_control();break
            except RuntimeError:
                if time.monotonic()>deadline:raise RuntimeError('驱动反馈未就绪')
                time.sleep(.1)
        if a.mode == 'jog':
            jog_prompt(backend, None, a.demo, a.speed)
            return
        controller=Controller(backend,hold_verified=cfg.get('hold_verified',False) or a.mode=='hold_check')
        controller.arm(True)
        if a.mode=='hold_check':
            print('保持验证：仅持续发送此刻实测关节/夹爪目标，不主动安排位移。\n不能凭此测试证明运动中的制动效果；需要现场另行验证。')
            q=backend.get_state()['position'];end=time.monotonic()+10
            while time.monotonic()<end:
                backend.get_state();backend.send_joints(q);time.sleep(.02)
            print('已发送10秒保持目标。程序不会自动把 hold_verified 改成true。');return
        while True:
            line=input('gripper: left/right 开度mm；jog: left/right x/y/z 距离mm；state；quit > ').strip()
            if line=='quit':return
            if line=='state':print(backend.get_state());continue
            parts=line.split()
            try:
                side=parts[0]
                if side not in ('left','right'):raise ValueError('请选择left或right')
                stopped=threading.Event();listener=SpaceListener(stopped.set)
                if a.mode=='gripper':
                    width=float(parts[1])/1000
                    if not 0<=width<=.07:raise ValueError('开度范围0～70mm，请按实际夹爪能力使用')
                    q=backend.get_state()['position'];q[6 if side=='left' else 13]=width
                    controller.reset();controller.arm(True)
                    # Public prepare keeps current width; explicit gripper confirmation handles the change.
                    controller.prepare([q,q],[0,1]);listener.start()
                    while controller.state=='moving_start' and not stopped.is_set():controller.tick();time.sleep(.02)
                    if not stopped.is_set():controller.confirm_gripper()
                    while controller.state=='moving_gripper' and not stopped.is_set():controller.tick();time.sleep(.02)
                    if stopped.is_set():controller.pause();print('已停止，后续不自动恢复')
            except (ValueError,IndexError,RuntimeError) as exc:
                print(exc)
            finally:
                if 'listener' in locals():listener.close()
    except (ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print('\n退出；停止发布不等于硬件失能。')
    finally:backend.close()
if __name__=='__main__':raise SystemExit(main())
