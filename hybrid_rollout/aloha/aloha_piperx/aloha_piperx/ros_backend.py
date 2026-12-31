"""ROS2 adapter. Construction only subscribes; commands require explicit use."""
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import uuid
from .controller import vector
from .config import JOG_MAX_STEP_MM

class RosBackend:
    simulated=False
    def __init__(self,config):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState, Image
        from geometry_msgs.msg import PoseStamped
        from cv_bridge import CvBridge
        self.config=config; self.ros=rclpy; self.context=Context()
        rclpy.init(context=self.context)
        self.node=rclpy.create_node('aloha_piperx_'+uuid.uuid4().hex[:8],context=self.context)
        self.lock=threading.Lock(); self.device_lock=threading.Lock(); self.created=time.monotonic(); self.q={}; self.poses={}; self.images={}
        self.publishers={}; self.pose_publishers={}; self.owned=[]; self.closed=False
        self.bridge=CvBridge()
        self.arm_status = {}
        try:
            from piper_msgs.msg import PiperStatusMsg
        except ImportError:
            PiperStatusMsg = None
        for side in ('left','right'):
            self.node.create_subscription(JointState,'/puppet/joint_'+side,lambda msg,s=side:self._joint(s,msg),qos_profile_sensor_data)
            self.node.create_subscription(PoseStamped,'/puppet/end_pose_'+side,lambda msg,s=side:self._pose(s,msg),qos_profile_sensor_data)
            if PiperStatusMsg is not None:
                self.node.create_subscription(
                    PiperStatusMsg, f'/piper_{side}_ctrl_node/arm_status',
                    lambda msg, s=side: self._arm_status(s, msg), qos_profile_sensor_data)
        for name,topic in config['camera_topics'].items():
            self.node.create_subscription(Image,topic,lambda msg,n=name:self._image(n,msg),qos_profile_sensor_data)
        self.spin_error=None
        self.executor=SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread=threading.Thread(target=self._spin,daemon=True); self.thread.start()
    def _spin(self):
        while not self.closed and self.context.ok():
            try:self.executor.spin_once(timeout_sec=.05)
            except Exception as exc:
                if not self.closed:
                    self.spin_error=str(exc)
                    self.node.get_logger().error("ROS订阅线程已退出："+str(exc))
                break
    def _joint(self,side,msg):
        values=list(msg.position)
        if len(values)!=7 or not all(math.isfinite(x) for x in values): return
        with self.lock:self.q[side]=(values,time.monotonic())
    def _pose(self,side,msg):
        with self.lock:self.poses[side]=(msg.pose,time.monotonic())
    def _arm_status(self, side, msg):
        with self.lock:
            self.arm_status[side] = (msg, time.monotonic())

    def get_arm_diagnostics(self, side):
        with self.lock:
            item = self.arm_status.get(side)
        if item is None or time.monotonic() - item[1] > .5:
            return '无近期驱动状态'
        msg = item[0]
        state = {2: '无逆解', 3: '奇异点', 4: '目标超限'}.get(msg.arm_status)
        detail = f' ({state})' if state else ''
        return (f'arm_status=0x{msg.arm_status:02x}{detail}, err_code=0x{msg.err_code:x}, '
                f'ctrl_mode=0x{msg.ctrl_mode:02x}, mode_feedback=0x{msg.mode_feedback:02x}, '
                f'motion_status=0x{msg.motion_status:02x}')

    def _image(self,name,msg):
        now=time.monotonic()
        with self.lock:
            if name in self.images and now-self.images[name][1]<.15:return
        try: rgb=self.bridge.imgmsg_to_cv2(msg,desired_encoding='rgb8').copy()
        except Exception:return
        with self.lock:self.images[name]=(rgb,now)
    def check_health(self):
        if self.spin_error is not None:raise RuntimeError("ROS订阅线程已退出："+self.spin_error)
        if self.closed:raise RuntimeError("ROS接口已关闭")

    def get_images(self):
        self.check_health()
        with self.lock:return dict(self.images)
    def get_state(self):
        self.check_health()
        with self.lock:
            if any(s not in self.q for s in ('left','right')):raise RuntimeError('等待左右从臂反馈')
            left,lt=self.q['left']; right,rt=self.q['right']
            if time.monotonic()-min(lt,rt)>self.config.get('feedback_timeout',.5):raise RuntimeError('从臂反馈过期')
            return {'position':left+right,'received_at':min(lt,rt)}
    def _launch(self, key, camera_profile=None, *, argv=None):
        if self.closed:raise RuntimeError('设备接口已关闭')
        if argv is None:
            argv = self.config.get(key)
        if camera_profile is not None and argv:
            profile = ','.join(map(str, camera_profile))
            argv = [arg.replace('{color_profile}', profile) for arg in argv]
        if not argv:raise RuntimeError('配置缺少 '+key+'，请先自行启动设备或配置启动命令')
        folder=Path(self.config.get('log_dir','logs')).expanduser();folder.mkdir(parents=True,exist_ok=True)
        path=folder/(key+'_'+uuid.uuid4().hex+'.log'); log=path.open('w')
        cwd=self.config.get(key.replace('_command','_cwd'))
        if cwd is None and len(argv)>1 and argv[0] in ('bash','/bin/bash','sh','/bin/sh'):
            cwd=str(Path(argv[1]).expanduser().resolve().parent)
        try:proc=subprocess.Popen(argv,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        except BaseException:log.close();raise
        self.owned.append((proc,log));print('启动设备，日志：',path,flush=True)
        return proc, path
    def prepare_devices(self,arms=False, *, camera_profile=None):
        with self.device_lock:
            return self._prepare_devices(arms, camera_profile)
    def _prepare_devices(self,arms,camera_profile):
        if self.closed:raise RuntimeError('设备接口已关闭')
        while time.monotonic()-self.created<2:
            if self.closed:raise RuntimeError('设备接口已关闭')
            time.sleep(.05)
        if arms:
            topics=['/joint_left_states','/joint_right_states']
            counts=[self.node.count_subscribers(t) for t in topics]
            present=any(self.node.count_publishers('/puppet/joint_'+side) for side in ('left','right')) or any(n in self.node.get_node_names() for n in ('piper_left_ctrl_node','piper_right_ctrl_node'))
            if not any(counts) and not present:self._launch('arm_command')
            elif not all(counts):raise RuntimeError('驱动已存在但控制订阅未就绪，不重复启动')
            elif not all(counts):raise RuntimeError('仅部分驱动存在，请先检查；不重复启动')
        else:
            counts=[self.node.count_publishers(t) for t in self.config['camera_topics'].values()]
            if not any(counts):
                previous = getattr(self, 'camera_process', None)
                if previous is None or previous.poll() is not None:
                    self._launch('camera_command', camera_profile or (640, 360, 30))
                    self.camera_process = self.owned[-1][0]
            elif not all(counts):raise RuntimeError('仅部分相机存在，请先检查；不重复启动')
    def prepare_arm(self, side, timeout=35, *, fixed_move_p=False):
        """Reuse or start one follower driver after the operator has confirmed."""
        if side not in ('left', 'right'):
            raise ValueError('请选择 left 或 right')
        topics = (f'/joint_{side}_states', f'/pos_{side}_cmd')

        def driver_present():
            return (any(self.node.count_subscribers(topic) for topic in topics)
                    or self.node.count_publishers(f'/puppet/joint_{side}')
                    or f'piper_{side}_ctrl_node' in self.node.get_node_names())

        self.check_health()
        # Wait for ROS discovery before deciding the selected node is absent.
        discovery_deadline = time.monotonic() + 2
        while not driver_present() and time.monotonic() < discovery_deadline:
            time.sleep(.1)
            self.check_health()

        process = log_path = None
        present = driver_present()
        if fixed_move_p and present:
            raise RuntimeError(f'{side} 已有驱动，请先退出控制该侧的程序再进行 MOVE_P 对照')
        if not present:
            self._check_control_publishers(side)
            script = self.config.get('single_arm_script')
            if not script:
                raise RuntimeError('配置缺少 single_arm_script，无法启动所选侧驱动')
            # Keep the terminal available for sudo if this CAN interface needs configuration.
            print(f'准备 {side} 从臂 CAN 接口…', flush=True)
            result = subprocess.run(['bash', script, 'configure', side])
            if result.returncode:
                raise RuntimeError(f'{side} CAN 配置失败（退出码 {result.returncode}）')
            self._check_control_publishers(side)
            present = driver_present()
            if fixed_move_p and present:
                raise RuntimeError(f'{side} 在 CAN 准备期间出现其他驱动，取消 MOVE_P 对照')
            if not present:
                mode = 'run-move-p' if fixed_move_p else 'run'
                process, log_path = self._launch(
                    f'arm_{side}_command', argv=['bash', script, mode, side])
        deadline = time.monotonic() + timeout
        while True:
            self.check_health()
            if process is not None and process.poll() is not None:
                raise RuntimeError(f'{side} 驱动提前退出，请查看日志：{log_path}')
            try:
                self.check_control(side)
                if not self.node.count_subscribers(topics[1]):
                    raise RuntimeError(f'{side} 末端控制订阅未就绪')
                self.get_arm_state(side)
                self.get_end_position(side)
            except RuntimeError as exc:
                if time.monotonic() >= deadline:
                    detail = f'，日志：{log_path}' if log_path else ''
                    raise RuntimeError(f'{side} 驱动未就绪：{exc}{detail}') from exc
                time.sleep(.1)
            else:
                print(f'{side} 从臂驱动已就绪（{"本次启动" if process else "复用已有驱动"}）。', flush=True)
                return

    def get_arm_state(self, side):
        self.check_health()
        if side not in ('left', 'right'):
            raise ValueError('请选择 left 或 right')
        with self.lock:
            item = self.q.get(side)
            if item is None or time.monotonic() - item[1] > self.config.get('feedback_timeout', .5):
                raise RuntimeError(f'{side} 从臂反馈缺失或过期')
            return {'position': item[0].copy(), 'received_at': item[1]}

    def _check_control_publishers(self, side):
        joints = f'/joint_{side}_states'
        pose = f'/pos_{side}_cmd'
        if self.node.count_publishers(joints) > int(joints in self.publishers):
            raise RuntimeError(f'{side} 存在其他关节控制程序')
        if self.node.count_publishers(pose) > int(pose in self.pose_publishers):
            raise RuntimeError(f'{side} 存在其他末端控制程序')
        if self.node.count_publishers('/data_tools_dataCapture/status'):
            raise RuntimeError('请先退出数据采集')

    def check_control(self, side=None):
        self.check_health()
        if side not in (None, 'left', 'right'):
            raise ValueError('请选择 left 或 right')
        for arm in ('left', 'right') if side is None else (side,):
            self._check_control_publishers(arm)
            if not self.node.count_subscribers(f'/joint_{arm}_states'):
                raise RuntimeError(f'{arm} 驱动控制订阅者未就绪')

    def _joint_publisher(self, side):
        from sensor_msgs.msg import JointState
        topic = f'/joint_{side}_states'
        if topic not in self.publishers:
            self.publishers[topic] = self.node.create_publisher(JointState, topic, 10)
        return self.publishers[topic]

    def _publish_joint_target(self, publisher, values):
        from sensor_msgs.msg import JointState
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = [f'joint{i}' for i in range(7)]
        msg.position = values
        publisher.publish(msg)

    def send_joints(self, q):
        q = vector(q)
        self.check_control()
        for side, values in (('left', q[:7]), ('right', q[7:])):
            self._publish_joint_target(self._joint_publisher(side), values)

    def hold_arm(self, side):
        self.check_control(side)
        publisher = self._joint_publisher(side)
        deadline = time.monotonic() + 1
        while not publisher.get_subscription_count():
            if self.closed or time.monotonic() >= deadline:
                raise RuntimeError(f'{side} 保持指令未连接到驱动')
            time.sleep(.02)
        self.check_control(side)
        self._publish_joint_target(publisher, self.get_arm_state(side)['position'])

    def get_jog_reference(self, side):
        """Snapshot position, orientation and gripper for one Cartesian jog."""
        self.check_control(side)
        joints = self.get_arm_state(side)['position']
        with self.lock:
            item = self.poses.get(side)
        if item is None or time.monotonic() - item[1] > .5:
            raise RuntimeError('末端反馈缺失或过期')
        pose = item[0]
        xyz = (pose.position.x, pose.position.y, pose.position.z)
        x, y, z, w = pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w
        if not all(math.isfinite(value) for value in (*xyz, x, y, z, w)):
            raise RuntimeError('末端位姿包含无效数值')
        roll = math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
        pitch = math.asin(max(-1, min(1, 2*(w*y-z*x))))
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        return xyz, (roll, pitch, yaw), joints[6]

    def jog(self, side, axis, distance, *, cancelled=lambda: False):
        if axis not in ('x', 'y', 'z') or not math.isfinite(distance) or abs(distance) > JOG_MAX_STEP_MM / 1000:
            raise ValueError(f'请选择 x/y/z，单次距离不超过 {JOG_MAX_STEP_MM} mm')
        xyz, orientation, gripper = self.get_jog_reference(side)
        target = list(xyz)
        target['xyz'.index(axis)] += distance
        return self.send_jog_target(side, target, orientation, gripper, cancelled=cancelled)

    def send_jog_target(self, side, xyz, orientation, gripper, *, cancelled):
        from piper_msgs.msg import PosCmd
        self.check_control(side)
        if not all(math.isfinite(value) for value in (*xyz, *orientation, gripper)):
            raise ValueError('末端目标包含无效数值')
        msg = PosCmd()
        msg.x, msg.y, msg.z = xyz
        msg.roll, msg.pitch, msg.yaw = orientation
        msg.gripper = gripper
        topic='/pos_'+side+'_cmd'
        if topic not in self.pose_publishers:self.pose_publishers[topic]=self.node.create_publisher(PosCmd,topic,1)
        deadline=time.monotonic()+3
        while not self.pose_publishers[topic].get_subscription_count():
            if cancelled():
                return None
            if self.closed or time.monotonic()>deadline:raise RuntimeError('末端控制订阅者未连接，未发送目标')
            time.sleep(.02)
        if cancelled():
            return None
        self.check_control(side)
        self.pose_publishers[topic].publish(msg)
        return (msg.x,msg.y,msg.z)
    def get_end_position(self, side):
        self.check_health()
        with self.lock:
            item = self.poses.get(side)
        if item is None or time.monotonic() - item[1] > .5:
            raise RuntimeError('末端反馈缺失或过期')
        position = item[0].position
        values = (position.x, position.y, position.z)
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError('末端反馈包含无效坐标')
        return values

    def pose_reached(self, side, target):
        return math.dist(self.get_end_position(side), target) < .003
    def close(self):
        self.closed=True
        with self.device_lock:
            self.thread.join(timeout=2)
            self.executor.shutdown(timeout_sec=2)
            self.node.destroy_node()
            if self.context.ok():self.context.shutdown()
            for proc,log in reversed(self.owned):
                try:
                    for sig,delay in ((signal.SIGINT,2),(signal.SIGTERM,1),(signal.SIGKILL,.1)):
                        try:os.killpg(proc.pid,sig)
                        except ProcessLookupError:break
                        deadline=time.monotonic()+delay
                        while time.monotonic()<deadline:
                            proc.poll()
                            try:os.killpg(proc.pid,0)
                            except ProcessLookupError:break
                            time.sleep(.05)
                    proc.wait(timeout=2)
                except (ProcessLookupError,subprocess.TimeoutExpired):pass
                finally:log.close()
