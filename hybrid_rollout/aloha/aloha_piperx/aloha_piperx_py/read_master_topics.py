"""Start missing acquisition publishers and sample master joint topics."""
import argparse
from contextlib import ExitStack
import math
import os
import signal
import subprocess
import sys
from pathlib import Path
import tempfile
import time

from read_master import channel


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', choices=['left','right','both'], default='both')
    args = parser.parse_args()
    if os.environ.get('ALOHA_READER_ROS_READY') != '1' or sys.executable != '/usr/bin/python3':
        env = dict(os.environ, ALOHA_READER_ROS_READY='1')
        os.execve('/bin/bash', ['bash', '-c',
                  'source /opt/ros/humble/setup.bash && '
                  'source /home/agilex/piper_ros/install/setup.bash && exec /usr/bin/python3 "$@"',
                  'read-master', str(Path(__file__).resolve()), *sys.argv[1:]], env)
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    sides = ('left','right') if args.side == 'both' else (args.side,)
    rclpy.init()
    with ExitStack() as stack:
        stack.callback(rclpy.shutdown)
        node = rclpy.create_node('master_topic_reader')
        stack.callback(node.destroy_node)
        samples = {}
        counts = {s: 0 for s in sides}

        def receive(msg, side):
            if len(msg.position) == 7:
                samples[side] = list(msg.position)
                counts[side] += 1

        def pump(seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.05)

        for side in sides:
            node.create_subscription(JointState, '/master/joint_'+side,
                                     lambda msg,s=side: receive(msg,s), qos_profile_sensor_data)
        pump(1)
        for side in sides:
            if node.count_publishers('/master/joint_'+side):
                print(side, '复用采集发布者')
                continue
            interface = channel(side)
            log = stack.enter_context(tempfile.TemporaryFile(mode='w+'))
            proc = subprocess.Popen([
                '/home/agilex/piper_ros/install/piper/lib/piper/piper_single_ctrl',
                '--ros-args','-r',f'__ns:=/master_reader_{os.getpid()}/{side}',
                '-p',f'piper_name:={side}','-p',f'can_port:={interface}',
                '-p','auto_enable:=false','-p','rviz_ctrl_flag:=false'],
                stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop,proc)
            print(side, interface, '启动采集发布节点', flush=True)
            pump(.5)
            if proc.poll() is not None:
                log.seek(0)
                raise RuntimeError(log.read()[-1800:])
        pump(5)
        for side in sides:
            values = samples.get(side)
            print(f'/master/joint_{side}：收到 {counts[side]} 帧')
            if values:
                print('  '+'  '.join(f'J{i} {math.degrees(q):+.3f}°' for i,q in enumerate(values[:6],1))
                      + f'  夹爪指令 {values[6]*1000:.3f} mm')
        return int(len(samples) != len(sides))


if __name__ == '__main__':
    raise SystemExit(main())
