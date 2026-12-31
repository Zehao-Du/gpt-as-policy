"""Focused terminal space listener. It does not capture other applications."""
import select
import sys
import threading
import time
class SpaceListener:
    def __init__(self, callback):self.callback=callback;self.stop_event=threading.Event();self.saved=None
    def start(self):
        if not sys.stdin.isatty():return
        import termios,tty
        self.fd=sys.stdin.fileno();self.saved=termios.tcgetattr(self.fd);tty.setcbreak(self.fd)
        def run():
            last=0
            while not self.stop_event.is_set():
                if select.select([sys.stdin],[],[],.1)[0]:
                    char=sys.stdin.read(1);now=time.monotonic()
                    if char==' ' and now-last>.3:self.callback()
                    last=now
        self.thread=threading.Thread(target=run,daemon=True);self.thread.start()
    def close(self):
        self.stop_event.set()
        if self.saved is not None:
            import termios
            self.thread.join(timeout=.3);termios.tcsetattr(self.fd,termios.TCSADRAIN,self.saved);self.saved=None
