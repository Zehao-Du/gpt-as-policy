"""Piper X control copied from dawei's local deployment, adapted for this repo.

The AgileX SDK source is vendored alongside this module so execution never
imports another user's workspace.
"""
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import re
import sys
import tempfile
from threading import Lock
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vendor'))

JOINT_ORDER = [f'{side}_{name}' for side in ('left', 'right')
               for name in ('joint_0', 'joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'gripper')]


SIDES = ('left', 'right')
GRIPPER_AXES = np.array([False] * 6 + [True] + [False] * 6 + [True])
_GRIPPER_BOUNDS_M = (0., .1)
_GRIPPER_FEEDBACK_ZERO_TOLERANCE_M = .005
_JOINT_GROUPS = (
    (0x2A5, 'joint_12', 'joint_1', 'joint_2'),
    (0x2A6, 'joint_34', 'joint_3', 'joint_4'),
    (0x2A7, 'joint_56', 'joint_5', 'joint_6'),
)


def execution_sides(side):
    if side == 'both':
        return SIDES
    if side not in SIDES:
        raise ValueError('execute_side 须为 left、right 或 both')
    return (side,)


def normalized_gripper_width(width):
    """Remove small SDK zero-offset noise without accepting invalid feedback."""
    width = float(width)
    lower, upper = _GRIPPER_BOUNDS_M
    tolerance = _GRIPPER_FEEDBACK_ZERO_TOLERANCE_M
    if not np.isfinite(width) or not lower - tolerance <= width <= upper + tolerance:
        raise ValueError(f'夹爪开度反馈超出范围: {width:g} m')
    return float(np.clip(width, lower, upper))


@dataclass(frozen=True)
class ArmFeedback:
    joints: np.ndarray
    width: float
    joint_stamp: float
    gripper_stamp: float


class _JointFeedback:
    """Snapshot the pinned SDK's decoded pairs in its CAN receive thread."""

    def __init__(self, robot):
        self._parser = robot._parser
        self._groups = {}
        self._lock = Lock()
        robot.get_context().register_parser_packet_fun(self._capture)

    def _capture(self, frame):
        for can_id, name, first, second in _JOINT_GROUPS:
            if frame.arbitration_id != can_id:
                continue
            decoded = getattr(self._parser, name, None)
            if decoded is not None and decoded.timestamp == frame.timestamp:
                sample = (decoded.timestamp, getattr(decoded.msg, first), getattr(decoded.msg, second))
                with self._lock:
                    self._groups[can_id] = sample
            return

    def read(self, now, *, timeout, skew):
        with self._lock:
            samples = [self._groups.get(can_id) for can_id, *_ in _JOINT_GROUPS]
        if any(sample is None for sample in samples):
            raise ValueError('缺少完整的三组关节 CAN 反馈')
        stamps = [sample[0] for sample in samples]
        joints = np.array([angle for _, first, second in samples for angle in (first, second)], dtype=np.float64)
        if not all(0 <= now - stamp <= timeout for stamp in stamps) or not np.isfinite(joints).all():
            raise ValueError('关节 CAN 分组反馈过期或无效')
        if max(stamps) - min(stamps) > skew:
            raise ValueError('关节 CAN 分组反馈不同步')
        return joints, min(stamps)


def _wait_for(check, timeout, message):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(.04)
    raise RuntimeError(message)


def _supports_live_mode_switch(version):
    match = re.fullmatch(r'S-V(\d+)\.(\d+)-(\d+)', version or '')
    return match is not None and tuple(map(int, match.groups())) >= (1, 8, 5)


def _firmware_version_from_frames(frames):
    """Decode one reply or mirrored replies with missing duplicate frames."""
    def decode(parts):
        if len(parts) != 11 or any(len(part) != 8 for part in parts):
            return None
        payload = b''.join(parts)
        if not payload.startswith(b'H-V') or payload[32:42] != b'Piper_X_MC':
            return None
        version = payload[60:68].decode('ascii', errors='replace')
        if not re.fullmatch(r'S-V\d+\.\d+-\d+', version):
            return None
        return version

    def decode_pair(paired):
        # The two controllers may differ in their trailing production fields,
        # but their first nine segments, including the version, must agree.
        if any(paired[2 * index] != paired[2 * index + 1] for index in range(9)):
            return None
        first, second = decode(paired[::2]), decode(paired[1::2])
        if first is not None and first == second:
            return first
        return None

    if len(frames) >= 22:
        return decode_pair(frames[-22:])
    if 18 <= len(frames) <= 21:
        # The first nine segments are identical on both controllers. The last
        # two hold controller-specific production data and are not needed to
        # identify the model and software version. Reconstruct only the shared
        # segments, allowing at most four lost copies in an 18-21 frame reply.
        versions = set()
        max_missing = 22 - len(frames)

        def decode_shared(index, segments, missing):
            if len(segments) == 9:
                payload = b''.join(segments)
                if payload.startswith(b'H-V') and payload[32:42] == b'Piper_X_MC':
                    version = payload[60:68].decode('ascii', errors='replace')
                    if re.fullmatch(r'S-V\d+\.\d+-\d+', version):
                        versions.add(version)
                return
            if index >= len(frames):
                return
            segment = frames[index]
            if len(segment) != 8:
                return
            if index + 1 < len(frames) and segment != frames[index + 1]:
                other = frames[index + 1]
                if len(segments) == 7 and all(
                        part[4:8].startswith(b'S-V') for part in (segment, other)):
                    return
                if len(segments) == 8:
                    prefix = segments[7][4:8]
                    candidates = [prefix + part[:4] for part in (segment, other)]
                    if all(re.fullmatch(rb'S-V\d+\.\d+-\d+', value)
                           for value in candidates):
                        return
            if index + 1 < len(frames) and segment == frames[index + 1]:
                decode_shared(index + 2, segments + [segment], missing)
            if missing < max_missing:
                decode_shared(index + 1, segments + [segment], missing + 1)

        decode_shared(0, [], 0)
        return next(iter(versions)) if len(versions) == 1 else None
    if len(frames) == 11:
        return decode(frames)
    return None


def _query_firmware_version(channel):
    """Read firmware only; handle two controllers mirroring 0x4AF segments."""
    import can

    bus = can.Bus(interface='socketcan', channel=channel, receive_own_messages=False,
                  can_filters=[{'can_id': 0x4AF, 'can_mask': 0x7FF}])
    frames = []
    try:
        # Let the SDK's earlier 0x4AF reply finish; the controller may rate-limit
        # a second request sent immediately after that reply.
        quiet_until = time.monotonic() + 1.1
        while time.monotonic() < quiet_until:
            bus.recv(timeout=max(0, quiet_until - time.monotonic()))
        for attempt in range(2):
            if attempt:
                time.sleep(1.1)
            frames = []
            bus.send(can.Message(arbitration_id=0x4AF, is_extended_id=False, data=[1]))
            deadline = time.monotonic() + 2.
            while time.monotonic() < deadline:
                message = bus.recv(timeout=max(0, deadline - time.monotonic()))
                if message is None or message.arbitration_id != 0x4AF or len(message.data) != 8:
                    continue
                frames.append(bytes(message.data))
                frames = frames[-44:]
            # Wait for the whole reply. Returning at 18 frames could miss a
            # later, conflicting version from the second controller.
            version = _firmware_version_from_frames(frames)
            if version is not None:
                return version
    finally:
        bus.shutdown()
    raise RuntimeError(
        f'{channel} 固件查询收到 {len(frames)} 个 8 字节回复帧，'
        '但无法核对 Piper X 机型和一致的固件版本；'
        '请抓取 4AF 帧检查缺帧、版本冲突或并发查询。'
    )


class PiperXRobot:
    def __init__(self, can_interfaces, *, feedback_timeout_s=.25, max_sample_skew_s=.045,
                 wall_clock=time.time, execute_side='both', start_side=None):
        required = set(execution_sides(execute_side)) | set(execution_sides(start_side or execute_side))
        if not required <= set(can_interfaces) <= set(SIDES) or len(set(can_interfaces.values())) != len(can_interfaces):
            raise ValueError('须为使用的机械臂配置独立 CAN 接口')
        for channel in can_interfaces.values():
            if not isinstance(channel, str) or not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*', channel):
                raise ValueError(f'无效 CAN 接口名：{channel!r}')
        self.can_interfaces = dict(can_interfaces)
        self.execute_sides = execution_sides(execute_side)
        self.start_sides = execution_sides(start_side) if start_side is not None else self.execute_sides
        self._command_slots = tuple((7 * SIDES.index(side), side) for side in self.execute_sides)
        self._command_axes = np.repeat([side in self.execute_sides for side in SIDES], 7)
        self._start_axes = np.repeat([side in self.start_sides for side in SIDES], 7)
        self.feedback_timeout_s = feedback_timeout_s
        self.max_sample_skew_s = max_sample_skew_s
        self.wall_clock = wall_clock
        self._stack = None
        self._arms = {}
        self._joint_feeds = {}
        self._armed_sides = ()
        self._passthrough = False
        self._last_widths = {}

    def _motion_sides(self, start_pose):
        return self.start_sides if start_pose else self.execute_sides

    def start(self):
        from pyAgxArm import AgxArmFactory, create_agx_arm_config, resolve_firmware_profile

        if self._stack is not None:
            raise RuntimeError('CAN 设备已连接')
        with ExitStack() as stack:
            arms, joint_feeds = {}, {}
            directory = Path(tempfile.gettempdir()) / f'aloha-sdk-{os.getuid()}'
            directory.mkdir(mode=0o700, exist_ok=True)
            for side, channel in self.can_interfaces.items():
                if side in self.execute_sides or side in self.start_sides:
                    fd = stack.enter_context((directory / channel).open('a'))
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise RuntimeError(f'{side} 的 CAN 接口 {channel} 已被另一 SDK 会话使用') from error

                def create(profile):
                    config = create_agx_arm_config(robot='piper_x', firmeware_version=profile,
                                                   interface='socketcan', channel=channel,
                                                   bitrate=1_000_000, auto_connect=False)
                    return AgxArmFactory.create_arm(config), config

                probe, _ = create('default')
                try:
                    probe.connect()
                    _wait_for(lambda: probe.get_arm_status() is not None and probe.get_fps() > 0,
                              3., f'{side} {channel} 未收到从臂反馈，请检查供电和 CAN')
                    version = None
                    last_firmware_error = None
                    deadline = time.monotonic() + 15.
                    while time.monotonic() < deadline:
                        try:
                            firmware = probe.get_firmware(
                                timeout=min(2., max(.1, deadline - time.monotonic())))
                            version = firmware.get('software_version') if firmware else None
                            if version:
                                try:
                                    profile = resolve_firmware_profile('piper_x', version)
                                except ValueError:
                                    # Some Piper X setups mirror every 0x4AF firmware segment
                                    # from two controllers. The SDK may concatenate both streams
                                    # and mistake part of "Piper_X_..." for a version.
                                    version = _query_firmware_version(channel)
                                    profile = resolve_firmware_profile('piper_x', version)
                                break
                        except (TypeError, ValueError, TimeoutError) as error:
                            last_firmware_error = error
                            continue
                    if not version:
                        raise RuntimeError(
                            f'{side} {channel} 已收到关节反馈，但 15 秒内未收到完整的 Piper X '
                            f'固件信息响应（最近版本 {version!r}；'
                            f'最近异常 {last_firmware_error!r}）。'
                            'prepare_can.sh 只配置 CAN 接口；请检查固件查询响应及同总线的其他控制程序。'
                        )
                finally:
                    probe.disconnect()

                robot, config = create(profile)
                stack.callback(robot.disconnect)
                gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
                joint_feeds[side] = _JointFeedback(robot)
                robot.connect()
                arms[side] = (robot, gripper, config['joint_limits'], version)
            self._arms, self._joint_feeds = arms, joint_feeds
            self._stack = stack.pop_all()

    def read_state(self):
        if not self._arms:
            raise ValueError('从臂反馈尚未连接')
        result = {}
        for side, (_, gripper, _, _) in self._arms.items():
            width = gripper.get_gripper_status()
            try:
                joints, stamp = self._joint_feeds[side].read(self.wall_clock(), timeout=self.feedback_timeout_s,
                                                            skew=self.max_sample_skew_s)
            except ValueError as error:
                raise ValueError(f'{side} {error}') from error
            if width is None:
                raise ValueError(f'{side} 尚无夹爪反馈')
            if width.msg.mode != 'width' or not np.isfinite(width.msg.value):
                raise ValueError(f'{side} 夹爪反馈须为有效的米制开度')
            result[side] = ArmFeedback(joints, normalized_gripper_width(width.msg.value),
                                       stamp, float(width.timestamp))
        return result

    def gripper_commands_mm(self):
        commands = {}
        for side in self.execute_sides:
            _, gripper, _, _ = self._arms[side]
            msg = gripper.get_gripper_ctrl_states()
            commands[side] = (float(msg.msg.value) * 1000 if msg is not None
                              and 0 <= self.wall_clock() - msg.timestamp <= self.feedback_timeout_s
                              and int(msg.msg.status_code) in range(4) else None)
        return commands

    def _status(self, side):
        message = self._arms[side][0].get_arm_status()
        if message is None or not 0 <= self.wall_clock() - message.timestamp <= self.feedback_timeout_s:
            raise ValueError(f'{side} 控制器状态反馈过期或缺失')
        return message.msg

    def _check_comm(self, side):
        error = self._arms[side][0].get_comm_error()
        if error is not None:
            raise RuntimeError(f'{side} SDK CAN 通信错误：{error}')

    def _check_status(self, side, *, allow_mode_switch=False):
        self._check_comm(side)
        status = self._status(side)
        ctrl_mode = int(status.ctrl_mode)
        teach_status = int(status.teach_status)
        allowed_modes = (0, 1, 2) if allow_mode_switch else (1,)
        if allow_mode_switch and teach_status in (1, 3, 4, 5, 7):
            raise ValueError(f'{side} 示教或示教轨迹仍在进行（teach_status=0x{teach_status:02x}），'
                             '请先通过现场示教控制结束，再请求接管')
        code = int(status.err_code, 0) if isinstance(status.err_code, str) else int(status.err_code)
        if (ctrl_mode not in allowed_modes or teach_status not in (0, 2)
                or int(status.arm_status) != 0 or code):
            raise ValueError(f'{side} 控制器未就绪，控制模式 {status.ctrl_mode}，'
                             f'示教状态 {status.teach_status}，机械臂状态 {status.arm_status}，故障码 {code:#x}')
        return ctrl_mode

    def _takeover_mode(self, side):
        mode = self._check_status(side, allow_mode_switch=True)
        if mode != 1:
            version = self._arms[side][3]
            if not _supports_live_mode_switch(version):
                raise ValueError(f'{side} 固件 {version} 的模式切换需按厂商流程确认')
        return mode

    def arm(self, *, speed_percent, gripper_force, start_pose=False, motion_mode='planned'):
        if not self._arms:
            raise ValueError('CAN 设备未连接')
        self.pause()
        if motion_mode not in ('planned', 'passthrough') or (start_pose and motion_mode != 'planned'):
            raise ValueError('关节控制模式无效。录制首帧就位使用 planned')
        sides = self._motion_sides(start_pose)
        for side in sides:
            if motion_mode == 'passthrough':
                device, _, _, version = self._arms[side]
                if not _supports_live_mode_switch(version) or not callable(getattr(device, 'move_js', None)):
                    raise ValueError(f'{side} 固件 {version} 或 SDK 不支持此流程所需的透传与规划切换')
            self._takeover_mode(side)
        for side in sides:
            robot = self._arms[side][0]
            mode = self._takeover_mode(side)
            robot.set_joint_limits_enabled(True)
            robot.set_speed_percent(speed_percent)
            self._check_comm(side)
            if mode != 1:
                robot.set_motion_mode('j')
                _wait_for(lambda: self._check_status(side, allow_mode_switch=True) == 1,
                          2., f'{side} 控制器未确认进入 CAN 模式')
        for side in sides:
            self._check_status(side)
        for side in sides:
            robot = self._arms[side][0]
            _wait_for(robot.enable, 5., f'{side} 控制器未确认使能')
            self._check_status(side)
        self._gripper_force = gripper_force
        self._passthrough = motion_mode == 'passthrough'
        self._armed_sides = sides

    def sdk_bounds(self):
        bounds = []
        for side in SIDES:
            if side not in self.can_interfaces:
                bounds.extend([(0., 0.)] * 7)
                continue
            limits = self._arms[side][2]
            bounds.extend(limits[f'joint{i}'] for i in range(1, 7))
            bounds.append(_GRIPPER_BOUNDS_M)
        return np.asarray(bounds, dtype=np.float64).T

    def set_tcp_offsets(self, offsets):
        for side in self.execute_sides:
            self._arms[side][0].set_tcp_offset(offsets[side])

    def tcp_transforms(self, q):
        from pyAgxArm.utiles.tf import pose6_to_T16

        transforms = []
        for offset, side in self._command_slots:
            robot = self._arms[side][0]
            flange = robot.fk(q[offset:offset + 6].tolist())
            tcp = robot.get_flange2tcp_pose(flange)
            transforms.append(pose6_to_T16(tcp))
        return np.asarray(transforms, dtype=np.float64).reshape(len(self.execute_sides), 4, 4)

    def flange_pose(self, side, joints):
        """Return the SDK's base-frame flange XYZ/RPY for model cross-checking."""
        if side not in self._arms:
            raise ValueError(f"{side} arm is not connected")
        joints = np.asarray(joints, dtype=np.float64)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("Expected six finite joint angles")
        return self._arms[side][0].fk(joints.tolist())

    @staticmethod
    def _target_array(q):
        values = np.asarray(q)
        if values.ndim not in (1, 2) or values.shape[-1] != 14 or not np.isfinite(values).all():
            raise ValueError('SDK 动作须为有限的 14 维关节和夹爪目标')
        return values

    def clip_joint_targets(self, q, *, grippers_only=False, start_pose=False):
        from pyAgxArm.utiles.validator import Validator

        values = self._target_array(q)
        lower, upper = self.sdk_bounds()
        axes = self._start_axes if start_pose else self._command_axes
        if grippers_only:
            axes = axes & GRIPPER_AXES
        clipped = [[Validator.clamp(float(value), low, high) if active else float(value)
                    for value, low, high, active in zip(row, lower, upper, axes)]
                   for row in np.atleast_2d(values)]
        # Preserve the firmware profile's limits without rounding them to float32.
        return np.asarray(clipped, dtype=np.float64).reshape(values.shape)

    def check_joint_targets(self, q, *, include_grippers=True, include_joints=True, start_pose=False):
        values = self._target_array(q)
        lower, upper = self.sdk_bounds()
        checked = (GRIPPER_AXES & include_grippers) | (~GRIPPER_AXES & include_joints)
        axes = (self._start_axes if start_pose else self._command_axes) & checked
        outside = ((values < lower) | (values > upper)) & axes
        bad = np.flatnonzero(np.any(np.atleast_2d(outside), axis=0))
        if len(bad):
            raise ValueError('超出 SDK 限位：' + '、'.join(JOINT_ORDER[i] for i in bad))

    def check_control_status(self, *, start_pose=False):
        for side in self._motion_sides(start_pose):
            self._check_status(side)

    def joint_motion_done(self, *, start_pose=False, only_side=None):
        sides = self._motion_sides(start_pose)
        if only_side is not None:
            if only_side not in sides:
                raise ValueError('请求检查的从臂不在当前就位范围内')
            sides = (only_side,)
        return all(int(self._status(side).motion_status) == 0 for side in sides)

    def send_joint_targets(self, q, *, skip_outside_grippers=False, sdk_clips_joints=False,
                           joints=True, grippers=True, start_pose=False, force_planned=False, only_side=None):
        sides = self._motion_sides(start_pose)
        if self._armed_sides != sides or (only_side is not None and only_side not in sides):
            raise ValueError('请求的从臂未授权下发')
        if only_side is not None:
            sides = (only_side,)
        try:
            if np.shape(q) != (14,):
                raise ValueError('一次只能发送一组 14 维目标')
            self.check_joint_targets(q, include_grippers=grippers and not skip_outside_grippers,
                                     include_joints=joints and not sdk_clips_joints, start_pose=start_pose)
            self.check_control_status(start_pose=start_pose)
        except (ValueError, RuntimeError):
            self.pause()
            raise
        issued = []
        skipped = []
        try:
            for side in sides:
                offset = 7 * SIDES.index(side)
                robot, gripper, _, _ = self._arms[side]
                if joints:
                    move = robot.move_js if self._passthrough and not force_planned else robot.move_j
                    move([float(angle) for angle in q[offset:offset + 6]])
                    self._check_comm(side)
                    issued.append(f'{side} 关节')
                if not grippers:
                    continue
                width = float(q[offset + 6])
                if skip_outside_grippers and not _GRIPPER_BOUNDS_M[0] <= width <= _GRIPPER_BOUNDS_M[1]:
                    skipped.append(side)
                    continue
                if self._last_widths.get(side) != width:
                    gripper.move_gripper_m(width, force=self._gripper_force)
                    self._check_comm(side)
                    issued.append(f'{side} 夹爪')
                    self._last_widths[side] = width
        except Exception as error:
            self.pause()
            raise RuntimeError(f'本组目标下发中断，已下发 SDK 调用 {", ".join(issued) or "无"}：{error}') from error
        return tuple(skipped)

    def pause(self):
        self._armed_sides = ()
        self._passthrough = False
        self._last_widths.clear()

    def stop(self):
        self.pause()
        if self._stack is not None:
            stack, self._stack = self._stack, None
            self._arms = {}
            self._joint_feeds = {}
            stack.close()
