"""Fullscreen HDF5 first-frame overlay over ROS camera images."""
from bisect import bisect_right
from contextlib import contextmanager
import json
import tempfile
import os
import signal
from pathlib import Path
import subprocess
import sys
import time


CAMERA_TOPICS = {
    'front': ('头部', '/camera_f/color/image_raw'),
    'left': ('左侧', '/camera_l/color/image_raw'),
    'right': ('右侧', '/camera_r/color/image_raw'),
}


CAMERA_SERIALS = {'front': '_263122071304', 'left': '_263122074808', 'right': '_263022070779'}


def launch_camera(name, size):
    ros_name = CAMERA_TOPICS[name][1].split('/')[1]
    width, height = size
    return subprocess.Popen([
        'ros2', 'launch', 'realsense2_camera', 'rs_launch.py',
        f'camera_name:={ros_name}', 'camera_namespace:=/', f'serial_no:={CAMERA_SERIALS[name]}',
        f'rgb_camera.color_profile:={width},{height},30',
        'depth_module.depth_profile:=640,480,30', 'depth_module.infra_profile:=640,480,30',
    ], start_new_session=True)


def stop_cameras(processes):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 5
        for process in processes:
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        if all(process.poll() is not None for process in processes):
            break


def episode_file(path):
    path = Path(path).expanduser().resolve()
    return path / f'{path.name}.hdf5' if path.is_dir() else path


def reference_images(path, start_frame=0):
    import h5py

    path = episode_file(path)
    images = {}
    with h5py.File(path, 'r') as data:
        for name in CAMERA_TOPICS:
            frames = data.get(f'camera/color/{name}')
            if frames is None or len(frames) == 0:
                continue
            if not 0 <= start_frame < len(frames):
                raise ValueError(f'{name} 缺少索引 {start_frame} 的图像')
            relative = frames[start_frame]
            if isinstance(relative, bytes):
                relative = relative.decode('utf-8')
            if not isinstance(relative, str):
                raise ValueError(f'{name} 首帧应为厂商 HDF5 图像路径')
            image = (path.parent / relative).resolve()
            if not image.is_relative_to(path.parent) or not image.is_file():
                raise ValueError(f'{name} 首帧路径越界或文件缺失：{image}')
            images[name] = str(image)
    if not images:
        raise ValueError('HDF5 中没有可预览的首帧相机图像')
    return images


def open_preview(path, *, demo=False, start_frame=0):
    inputs = json.dumps(reference_images(path, start_frame))
    command = preview_command(demo)
    result = subprocess.run(command, input=inputs, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'相机窗口退出，状态码 {result.returncode}')


def preview_command(demo):
    script = str(Path(__file__).resolve())
    if demo:
        command = ['/usr/bin/python3', script, 'demo']
    else:
        # ROS Humble and the window dependencies are installed for system Python.
        command = ['bash', '-c', 'source /opt/ros/humble/setup.bash && source /home/agilex/camera_ros/install/setup.bash && '
                   'exec /usr/bin/python3 "$1"',
                   'camera-preview', script]
    return command


@contextmanager
def playback_overlay(path, start_frame, times, rate, demo=False):
    import h5py

    episode = episode_file(path)
    with h5py.File(episode, 'r') as data:
        sequences = {}
        for name in reference_images(path, start_frame):
            dataset = data[f'camera/color/{name}']
            frames = dataset.asstr()[start_frame:start_frame + len(times)].tolist()
            if len(frames) != len(times):
                raise ValueError(f'{name} 录制图像数量不足')
            sequences[name] = frames

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        payload = dict(paths=reference_images(path, start_frame), sequences=sequences,
                       directory=tmp, base=str(episode.parent), times=times,
                       rate=rate, start_frame=start_frame)
        with tempfile.TemporaryFile(mode='w+') as stream:
            json.dump(payload, stream)
            stream.seek(0)
            process = subprocess.Popen(preview_command(demo), stdin=stream)
            try:
                deadline = time.monotonic() + 35
                while not (directory / 'ready').exists():
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError('执行叠图未就绪，请检查窗口和实时相机')
                    time.sleep(.05)

                def start(stamp):
                    pending = directory / 'pending'
                    pending.write_text(str(stamp))
                    pending.replace(directory / 'start')

                yield start
            finally:
                (directory / 'stop').touch()
                process.wait()


def camera_image(message, image_module):
    raw_modes = {'rgb8': ('RGB', 'RGB'), 'bgr8': ('RGB', 'BGR'),
                 'rgba8': ('RGBA', 'RGBA'), 'bgra8': ('RGBA', 'BGRA'), 'mono8': ('L', 'L')}
    mode, raw_mode = raw_modes[message.encoding.lower()]
    return image_module.frombytes(
        mode, (message.width, message.height), bytes(message.data),
        'raw', raw_mode, message.step, 1,
    ).convert('RGB')


def fit_preview_size(image_size, viewport):
    width, height = viewport
    if width <= 1 or height <= 1:
        return None
    image_width, image_height = image_size
    scale = min(width / image_width, height / image_height)
    return max(1, round(image_width * scale)), max(1, round(image_height * scale))


def show_preview(paths, *, demo=False, overlay=None):
    import tkinter as tk
    from PIL import Image, ImageTk

    references = {}
    for name, path in paths.items():
        with Image.open(path) as image:
            references[name] = image.convert('RGB')

    root = tk.Tk()
    root.title('回放场景对齐')
    root.configure(bg='#101719')
    root.attributes('-fullscreen', True)
    root.bind('<Escape>', lambda _: root.destroy())
    camera = tk.StringVar(value=next(iter(references)))
    alpha = tk.IntVar(value=50)
    status = tk.StringVar()
    toolbar = tk.Frame(root, bg='#101719', padx=20, pady=12)
    toolbar.pack(fill='x')
    for name in references:
        tk.Radiobutton(toolbar, text=CAMERA_TOPICS[name][0], variable=camera, value=name,
                       indicatoron=False, padx=14, pady=6).pack(side='left', padx=(0, 6))
    tk.Scale(toolbar, label='录制画面占比 (%)', variable=alpha, from_=0, to=100,
             orient='horizontal', length=220, bg='#101719', fg='white',
             highlightthickness=0).pack(side='left', padx=12)
    tk.Button(toolbar, text='关闭预览（Esc）', command=root.destroy, padx=16, pady=6).pack(side='right')
    tk.Label(root, textvariable=status, bg='#101719', fg='white', anchor='w', padx=20, pady=12).pack(
        side='bottom', fill='x')
    canvas = tk.Label(root, bg='#101719', fg='white', font=('TkDefaultFont', 18))
    canvas.pack(expand=True, fill='both')

    owned = {}
    discovery_until = time.monotonic() + 2
    latest = {}
    ros = node = None
    try:
        if not demo:
            import rclpy as ros
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import Image as RosImage

            sdk_lib = Path(__file__).resolve().parents[2] / 'realsense_2.56.4/runtime/usr/lib/x86_64-linux-gnu'
            if (sdk_lib / 'librealsense2.so.2.56').is_file():
                os.environ['LD_LIBRARY_PATH'] = str(sdk_lib) + ':' + os.environ.get('LD_LIBRARY_PATH', '')
            ros.init(args=[])
            node = ros.create_node('aloha_replay_alignment')
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

            def receive(msg, name):
                if name == camera.get():
                    try:
                        latest[name] = (camera_image(msg, Image), time.monotonic())
                    except (KeyError, ValueError) as exc:
                        latest[name] = (None, str(exc))

            for name in references:
                node.create_subscription(RosImage, CAMERA_TOPICS[name][1],
                                         lambda msg, name=name: receive(msg, name), qos)

        directory = Path(overlay['directory']) if overlay else None
        started = None
        decoded = {}

        def render():
            nonlocal started
            if directory and (directory / 'stop').exists():
                root.destroy()
                return
            if directory and started is None and (directory / 'start').exists():
                started = float((directory / 'start').read_text())

            if node is not None:
                for _ in references:
                    ros.spin_once(node, timeout_sec=0)
            if node is not None and time.monotonic() >= discovery_until:
                for view, ref in references.items():
                    if view not in owned and not node.count_publishers(CAMERA_TOPICS[view][1]):
                        owned[view] = launch_camera(view, ref.size)
            name = camera.get()
            reference = references[name]
            frame_label = '录制起始帧'
            if overlay:
                elapsed = (time.monotonic() - started) * overlay['rate'] if started else 0
                index = max(0, bisect_right(overlay['times'], elapsed) - 1)
                frame_label = f"录制帧 {overlay['start_frame'] + index}"
                if decoded.get(name) != index:
                    base = Path(overlay['base'])
                    source = (base / overlay['sequences'][name][index]).resolve()
                    try:
                        if not source.is_relative_to(base):
                            raise ValueError('路径越界')
                        with Image.open(source) as recorded:
                            references[name] = recorded.convert('RGB')
                        decoded[name] = index
                    except (OSError, ValueError):
                        canvas.configure(image='', text=f'{frame_label} 无法读取')
                        canvas.after(50, render)
                        return
                reference = references[name]
            topic = CAMERA_TOPICS[name][1]
            resolution = f'{reference.width}×{reference.height}'
            image = None
            message = f'等待实时帧 · {topic}'
            if demo:
                image = reference
                message = f'模拟预览 · {frame_label} {resolution}'
            elif name in latest:
                live, stamp = latest[name]
                if live is None:
                    message = f'{topic} 画面格式无法读取：{stamp}'
                elif time.monotonic() - stamp >= 1:
                    message = f'实时画面已中断 · {topic}'
                elif live.size != reference.size:
                    image = live
                    message = f'仅显示实时画面 {live.width}×{live.height} · 请将相机调为录制画幅 {resolution} 后叠加'
                else:
                    image = Image.blend(live, reference, alpha.get() / 100)
                    message = f'实时叠加 · {resolution} · {frame_label} {alpha.get()}% / 实时 {100-alpha.get()}%'
            elif node.count_publishers(topic) == 0:
                proc = owned.get(name)
                if proc is None:
                    message = f'正在发现相机 · {topic}'
                elif proc.poll() is None:
                    message = f'正在等待相机 {CAMERA_SERIALS[name][1:]} 发布画面 · {topic}'
                else:
                    message = f'相机 {CAMERA_SERIALS[name][1:]} 启动退出，请查看当前终端日志'
            if directory and image is not None and (demo or live.size == reference.size):
                if not (directory / 'ready').exists():
                    (directory / 'ready').touch()
            status.set(message)
            if image is None:
                canvas.configure(image='', text=message)
                canvas.photo = None
            else:
                size = fit_preview_size(image.size, (canvas.winfo_width(), canvas.winfo_height()))
                if size is not None:
                    canvas.photo = ImageTk.PhotoImage(image.resize(size))
                    canvas.configure(image=canvas.photo, text='')
            canvas.after(50, render)

        canvas.after(0, render)
        root.mainloop()
    finally:
        stop_cameras(list(owned.values()))
        if node is not None:
            node.destroy_node()
        if ros is not None and ros.ok():
            ros.shutdown()


if __name__ == '__main__':
    try:
        payload = json.load(sys.stdin)
        overlay = payload if 'sequences' in payload else None
        show_preview(payload['paths'] if overlay else payload, demo='demo' in sys.argv[1:], overlay=overlay)
    except Exception as exc:
        print(f'相机预览失败：{exc}', file=sys.stderr)
        sys.exit(1)
