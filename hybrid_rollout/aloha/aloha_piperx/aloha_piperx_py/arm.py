"""Official SDK connection and feedback. Importing this module does not open CAN."""
from contextlib import ExitStack, contextmanager
import fcntl
import math
from pathlib import Path
import re
import os
import tempfile
import time
from types import SimpleNamespace


TARGET_ERRORS = {2: '无逆解', 3: '奇异点', 4: '目标超限'}


class MotionError(RuntimeError):
    """Device feedback or failure while a motion is in progress."""


class StartMisaligned(MotionError):
    """Live feedback differs too much from the first replay frame."""


class TargetRejected(MotionError):
    """A recoverable Cartesian rejection reported by the controller."""


def wait_for(read, *, timeout=5, interval=.02):
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if value is not None:
            return value
        if time.monotonic() >= deadline:
            raise MotionError('等待反馈或到位超时')
        time.sleep(interval)


def fresh(message):
    if message is None or not 0 <= time.time() - message.timestamp <= .5:
        return None
    return message.msg


def clamp_sdk_joints(joints, joint_limits):
    from pyAgxArm.utiles.validator import Validator

    return Validator.clamp_joints(list(joints), length=6, joints_limit=list(joint_limits.values()))


class SdkArm:
    def __init__(self, robot, gripper, *, joint_limits=None, firmware=None):
        self.robot = robot
        self.gripper = gripper
        self.joint_limits = joint_limits
        self.firmware = firmware

    def check_joint_target(self, joints):
        if len(joints) != 6 or not all(math.isfinite(angle) for angle in joints):
            raise MotionError('关节目标须为六个有限角度')
        if self.joint_limits is None:
            raise MotionError('未取得 SDK 关节限位')
        for index, angle in enumerate(joints, start=1):
            low, high = self.joint_limits[f'joint{index}']
            if not low <= angle <= high:
                raise MotionError(
                    f'J{index} 的目标 {angle:.6f} rad 超出 SDK 限位 '
                    f'[{low:.6f}, {high:.6f}]，未发送关节指令'
                )

    def clip_joint_target(self, joints):
        return clamp_sdk_joints(joints, self.joint_limits)

    def move_j(self, joints, *, check_limits=True):
        if check_limits:
            self.check_joint_target(joints)
        self.robot.move_j(list(joints))

    def joints(self):
        return fresh(self.robot.get_joint_angles())

    def pose(self):
        return fresh(self.robot.get_flange_pose())

    def gripper_readout(self):
        ctrl = fresh(self.gripper.get_gripper_ctrl_states())
        received = (f'{ctrl.value*1000:.2f} mm' if ctrl is not None and int(ctrl.status_code) in range(4)
                    else '暂无新鲜宽度指令')
        width = self.width()
        measured = '暂无反馈' if width is None else f'{width*1000:.2f} mm'
        return f'CAN 夹爪指令 {received} ｜ 从臂实测 {measured}'

    def width_sample(self):
        message = self.gripper.get_gripper_status()
        state = fresh(message)
        if state is None:
            return None
        if state.mode != 'width':
            raise MotionError(f'夹爪反馈为 {state.mode} 模式，需要开度反馈')
        if not math.isfinite(state.value):
            raise MotionError('夹爪开度反馈无效')
        return state.value, message.timestamp

    def width(self):
        sample = self.width_sample()
        return sample[0] if sample is not None else None

    def inspect(self, *, gripper=False, allow_target_error=False):
        msg = fresh(self.robot.get_arm_status())
        if msg is None:
            raise MotionError('机械臂状态反馈已过期')
        if msg.ctrl_mode not in (0, 1):
            mode = msg.ctrl_mode
            code = f'0x{int(mode):02x}' if isinstance(mode, int) else str(mode)
            if mode == 2:
                raise MotionError(f'当前处于示教模式（ctrl_mode={code}）。请先结束示教，可用 mode status 查看或用 mode switch 请求切换')
            raise MotionError(f'当前控制模式为 {code}，请按厂商流程切换到 CAN 控制模式')
        allowed = (0, *TARGET_ERRORS) if gripper or allow_target_error else (0,)
        if msg.arm_status not in allowed:
            detail = TARGET_ERRORS.get(msg.arm_status, '控制器异常')
            arm_status = msg.arm_status
            arm_code = f'0x{int(arm_status):02x}' if isinstance(arm_status, int) else str(arm_status)
            fault = msg.err_code
            fault_code = f'0x{int(fault):x}' if isinstance(fault, int) else str(fault)
            error_type = TargetRejected if msg.arm_status in TARGET_ERRORS else MotionError
            raise error_type(f'{detail}，arm_status={arm_code}，err_code={fault_code}')
        return msg

    def mode_status(self):
        return wait_for(lambda: fresh(self.robot.get_arm_status()), timeout=2)

    def switch_to_can(self):
        latest = self.mode_status()
        if latest.ctrl_mode == 1:
            print('已处于 CAN 控制模式（ctrl_mode=0x01）。')
            return
        version = re.fullmatch(r'S-V(\d+)\.(\d+)-(\d+)', self.firmware or '')
        if version is None or tuple(map(int, version.groups())) < (1, 8, 5):
            raise MotionError('该固件未确认支持无缝切换，请按对应型号的厂商流程处理')
        if latest.arm_status != 0:
            raise MotionError(f'控制器当前有异常状态 {latest.arm_status}，请先检查')
        if latest.ctrl_mode not in (0, 2):
            raise MotionError(f'当前控制模式为 {latest.ctrl_mode}，无法从此模式直接请求切换')
        if latest.ctrl_mode == 2 and latest.teach_status not in (0, 2):
            raise MotionError(f'示教仍在进行（teach_status={latest.teach_status}），请先结束示教')
        self.robot.set_motion_mode('p')
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            feedback = fresh(self.robot.get_arm_status())
            if feedback is not None:
                latest = feedback
                if latest.ctrl_mode == 1 and latest.teach_status in (0, 2) and latest.arm_status == 0:
                    print('已确认切到 CAN 控制模式（ctrl_mode=0x01）。')
                    return
            time.sleep(.02)
        raise MotionError(f'控制器未确认切换：ctrl_mode={latest.ctrl_mode}，'
                          f'teach_status={latest.teach_status}，arm_status={latest.arm_status}')

    def ready(self, speed, *, enable_arm=True, allow_target_error=False, sdk_joint_limits=True):
        wait_for(lambda: fresh(self.robot.get_arm_status()))
        self.inspect(gripper=not enable_arm, allow_target_error=allow_target_error)
        if enable_arm:
            wait_for(self.joints)
            wait_for(self.pose)
            wait_for(lambda: True if self.robot.enable() else None, timeout=5, interval=.1)
            self.robot.set_joint_limits_enabled(sdk_joint_limits)
            self.set_speed(speed)

    def set_speed(self, percent):
        self.robot.set_speed_percent(percent)

    def move_gripper(self, width):
        self.gripper.move_gripper_m(width, force=1.0)

    def hold_joints(self):
        self.inspect(gripper=True)
        joints = self.joints()
        if joints is None:
            raise MotionError('没有新鲜关节反馈，无法发送保持目标')
        self.move_j(joints)


class DemoArm:
    def __init__(self, model='piper_x'):
        self.model = model
        self.joint_limits = None
        self.q = [0.] * 6
        self.xyz = [.2, .05, .27, 0., 0., 0.]
        self.grip = 0.
        self.robot = self

    def joints(self): return self.q.copy()
    def pose(self): return self.xyz.copy()
    def width(self): return self.grip
    def width_sample(self): return self.grip, time.time()
    def inspect(self, **kwargs): return None
    def mode_status(self):
        return SimpleNamespace(ctrl_mode=1, teach_status=0, arm_status=0, mode_feedback=0, err_code=0)

    def switch_to_can(self): print('模拟：已处于 CAN 控制模式。')
    def ready(self, speed, **kwargs): self.set_speed(speed)
    def set_speed(self, percent): self.speed_percent = percent
    def move_gripper(self, width): self.grip = width
    def hold_joints(self): pass
    def check_joint_target(self, joints): pass

    def clip_joint_target(self, joints):
        if self.joint_limits is None:
            from pyAgxArm import create_agx_arm_config

            self.joint_limits = create_agx_arm_config(robot=self.model)['joint_limits']
        return clamp_sdk_joints(joints, self.joint_limits)

    def move_j(self, joints, *, check_limits=True): self.q = list(joints)
    def move_p(self, pose): self.xyz = list(pose)
    move_l = move_p


def read_firmware(probe, side, channel):
    # The SDK's firmware parser requires a nonzero receive rate. Immediate
    # requests can be discarded while the background receive monitor warms up.
    def receiving():
        if fresh(probe.get_arm_status()) is not None and probe.get_fps() > 0:
            return True
        return None

    try:
        wait_for(receiving, timeout=3)
    except MotionError as exc:
        raise RuntimeError(f'{side} 在 {channel} 未收到稳定的状态反馈，请检查从臂供电和 CAN') from exc

    firmware = probe.get_firmware(timeout=2.0)
    if not firmware or not firmware.get('software_version'):
        raise RuntimeError(f'{side} 在 {channel} 已收到状态反馈，但固件查询无有效响应')
    return firmware


@contextmanager
def connect(interfaces, model, demo, *, grippers):
    if demo:
        yield {side: DemoArm(model) for side in interfaces}
        return
    try:
        from pyAgxArm import AgxArmFactory, create_agx_arm_config, resolve_firmware_profile
    except ImportError as exc:
        raise RuntimeError('请在当前 Python 环境安装官方 pyAgxArm') from exc
    with ExitStack() as stack:
        arms = {}
        for side, channel in interfaces.items():
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', channel) or channel in ('.', '..'):
                raise ValueError(f'无效 SocketCAN 接口名：{channel}')
            lock_dir = Path(tempfile.gettempdir()) / f'aloha-sdk-{os.getuid()}'
            lock_dir.mkdir(mode=0o700, exist_ok=True)
            lock = stack.enter_context((lock_dir / channel).open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'{channel} 已被另一个本工具实例使用') from exc

            def create(profile):
                config = create_agx_arm_config(
                    robot=model, firmeware_version=profile, channel=channel,
                    interface='socketcan', bitrate=1_000_000, auto_connect=False,
                )
                return AgxArmFactory.create_arm(config), config

            probe, _ = create('default')
            try:
                probe.connect()
                firmware = read_firmware(probe, side, channel)
            finally:
                probe.disconnect()
            version = firmware['software_version']
            profile = resolve_firmware_profile(model, version)
            print(f'{side} {channel} · {version} · SDK {profile}')
            robot, config = create(profile)
            stack.callback(robot.disconnect)
            gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER) if grippers else None
            robot.connect()
            arms[side] = SdkArm(robot, gripper, joint_limits=config['joint_limits'], firmware=version)
        yield arms


def verify_start(arms, tracks, *, joint_tol=.1, grip_tol=.005, near_zero_tol=None):
    errors = []
    for side, arm in arms.items():
        joints = wait_for(arm.joints)
        width = wait_for(arm.width)
        first = tracks[side][0]
        if len(joints) != 6 or not all(math.isfinite(angle) for angle in joints) or not math.isfinite(width):
            raise MotionError(f'{side} 首帧检查未收到有效的关节角或夹爪开度')
        index = max(range(6), key=lambda i: abs(joints[i] - first[i]))
        error = abs(joints[index] - first[index])
        grip_error = abs(width - first[6])
        check_joint_gap = near_zero_tol is None or max(map(abs, joints)) <= near_zero_tol
        if (check_joint_gap and joint_tol is not None and error > joint_tol) or (grip_tol is not None and grip_error > grip_tol):
            joint_limit = f'（允许 {math.degrees(joint_tol):.1f}°）' if joint_tol is not None else ''
            grip_limit = f'（允许 {grip_tol*1000:g} mm）' if grip_tol is not None else '（就位时自动调整）'
            errors.append(
                f'{side} 距首帧过远：J{index + 1} 当前 {math.degrees(joints[index]):.1f}° → '
                f'目标 {math.degrees(first[index]):.1f}°，相差 {math.degrees(error):.1f}°{joint_limit}；'
                f'夹爪当前 {width*1000:.1f} mm → 目标 {first[6]*1000:.1f} mm，'
                f'相差 {grip_error*1000:.1f} mm{grip_limit}'
            )
    if errors:
        raise StartMisaligned('\n'.join(errors))
