"""Prepare the configured SocketCAN links without sending arm commands."""
import json
import re
import shutil
import subprocess


def prepare_can(interfaces):
    ip = shutil.which('ip')
    if ip is None:
        raise RuntimeError('缺少 ip 命令，请安装 iproute2')
    if not interfaces or set(interfaces) - {'left', 'right'} or len(set(interfaces.values())) != len(interfaces):
        raise ValueError('须为使用的机械臂配置独立 CAN 接口')

    def read_link(channel):
        result = subprocess.run([ip, '-details', '-json', 'link', 'show', 'dev', channel],
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f'无法读取 CAN {channel}：{result.stderr.strip()}')
        links = json.loads(result.stdout)
        if len(links) != 1 or links[0].get('linkinfo', {}).get('info_kind') != 'can':
            raise ValueError(f'{channel} 须为 SocketCAN 接口')
        return links[0]

    for channel in interfaces.values():
        if not isinstance(channel, str) or not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*', channel):
            raise ValueError(f'无效 CAN 接口名：{channel!r}')

    # Verify every requested interface before enabling any of them.
    for side, link in {side: read_link(channel) for side, channel in interfaces.items()}.items():
        channel = interfaces[side]
        if 'UP' not in link.get('flags', ()):
            print(f'{side} {channel} 当前是 DOWN，将以 1 Mbps 启用。', flush=True)
            result = subprocess.run(['sudo', ip, 'link', 'set', 'dev', channel, 'up',
                                     'type', 'can', 'bitrate', '1000000'])
            if result.returncode:
                raise RuntimeError(f'启用 {side} CAN 接口 {channel} 失败')
            link = read_link(channel)
        details = link['linkinfo'].get('info_data', {})
        bitrate = details.get('bittiming', {}).get('bitrate')
        if bitrate != 1_000_000 or 'UP' not in link.get('flags', ()):
            raise RuntimeError(f'{side} {channel} 未以 1 Mbps 启用，请核对 CAN 配置')
        if details.get('state') in ('BUS-OFF', 'STOPPED', 'SLEEPING'):
            raise RuntimeError(f'{side} {channel} 的 CAN 状态为 {details["state"]}')
        print(f'{side} {channel} CAN 就绪，1 Mbps。', flush=True)
