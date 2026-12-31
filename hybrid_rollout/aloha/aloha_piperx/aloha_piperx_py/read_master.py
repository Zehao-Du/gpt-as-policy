"""只监听主臂遥操作指令帧，不发送 CAN 消息。"""
import argparse
import select
import socket
import struct
import sys
import time
from contextlib import ExitStack
from pathlib import Path


def channel(side):
    serial = {
        'left': '004700364548570120353731',
        'right': '004400424648571220363032',
    }[side]
    for interface in Path('/sys/class/net').iterdir():
        device = (interface / 'device').resolve()
        if ((device.parent / 'serial').is_file()
                and (device.parent / 'serial').read_text().strip() == serial
                and (interface / 'type').read_text().strip() == '280'):
            return interface.name
    raise RuntimeError(f'未找到 {side} 侧 CAN 适配器（序列号 {serial}）')


def read(sides):
    with ExitStack() as stack:
        listeners = {}
        samples = {}
        for side in sides:
            name = channel(side)
            sock = stack.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, b''.join(
                struct.pack('=II', ident, 0xFFFFFFFF) for ident in (0x155, 0x156, 0x157, 0x159)))
            sock.bind((name,))
            listeners[sock] = side
            samples[side] = {}
            print(f'{side}：正在监听 {name}', flush=True)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            ready, _, _ = select.select(listeners, [], [], max(0, deadline-time.monotonic()))
            for sock in ready:
                ident, length, payload = struct.unpack('=IB3x8s', sock.recv(16))
                if length == 8:
                    samples[listeners[sock]][ident] = payload
            if all(len(group) == 4 for group in samples.values()):
                break
        for side, frames in samples.items():
            print(f'{side} 主臂指令（本次监听）')
            for i, ident in enumerate((0x155, 0x156, 0x157)):
                pair = frames.get(ident)
                if pair is None:
                    print(f'  J{2*i+1}/J{2*i+2}：未收到 0x{ident:X}')
                else:
                    a, b = struct.unpack('>ii', pair)
                    print(f'  J{2*i+1} {a/1000:+.3f}°  J{2*i+2} {b/1000:+.3f}°')
            grip = frames.get(0x159)
            if grip is None:
                print('  夹爪：未收到 0x159')
            else:
                value = int.from_bytes(grip[:4], 'big', signed=True)/1000
                unit = 'mm' if grip[6] < 4 else '°'
                print(f'  夹爪指令 {value:.3f} {unit}')
        return 0 if all(len(group) == 4 for group in samples.values()) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', choices=('left','right','both'), default='both')
    args = parser.parse_args()
    try:
        sys.exit(read(('left','right') if args.side == 'both' else (args.side,)))
    except (RuntimeError, OSError) as exc:
        sys.exit(str(exc))
