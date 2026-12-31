"""Hardware-independent trajectory state machine. tick() must run regularly."""
import bisect
import math
import time


def vector(q):
    q = [float(x) for x in q]
    if len(q) != 14 or not all(math.isfinite(x) for x in q):
        raise ValueError('需要有限的14维关节/夹爪目标')
    return q


class Controller:
    MOVING = {'moving_start', 'moving_gripper', 'playing'}
    def __init__(self, backend, *, hold_verified=False, joint_speed=.15, gripper_speed=.01,
                 joint_tolerance=.03, gripper_tolerance=.002, max_control_gap=.5):
        self.backend = backend
        self.hold_verified = hold_verified
        self.joint_speed, self.gripper_speed = joint_speed, gripper_speed
        self.max_control_gap=max_control_gap
        if not all(math.isfinite(x) and x>0 for x in (joint_speed,gripper_speed,joint_tolerance,gripper_tolerance,max_control_gap)):
            raise ValueError('速度和容差必须为正')
        self.tolerances = [joint_tolerance]*6+[gripper_tolerance]+[joint_tolerance]*6+[gripper_tolerance]
        self.state = 'alignment'
        self.armed = False
        self.error = ''
        self.last_tick = None
        self.saved = None

    def arm(self, master_disconnected):
        if not master_disconnected:
            raise ValueError('请先拔掉主臂航插线，并明确确认')
        if not self.backend.simulated and not self.hold_verified:
            raise ValueError('原位保持尚未实机验证；请先运行保持验证工具，再设置 hold_verified')
        self.backend.check_control()
        self.backend.get_state()
        self.armed = True

    def reset(self):
        if self.state in self.MOVING:
            self.pause()
        self.state = 'alignment'
        self.armed = False
        self.saved = None
        self.last_tick = None

    def _move(self, target, next_state, now, state):
        self.start_q = vector(self.backend.get_state()['position'])
        self.target = vector(target)
        self.duration = max(.2, *(abs(a-b)/(self.gripper_speed if i in (6,13) else self.joint_speed)
                                  for i,(a,b) in enumerate(zip(self.start_q,self.target))))
        self.started = now
        self.next_state = next_state
        self.state = state
        self.last_tick = now

    def prepare(self, positions, timestamps, *, speed=1., now=None):
        if self.state not in ('alignment','complete'): raise ValueError('请先重新准备，不能覆盖正在执行或暂停的轨迹')
        if not self.armed: raise ValueError('尚未确认断开主臂并启用控制')
        if not math.isfinite(speed) or speed <= 0 or speed > 2:
            raise ValueError('倍率必须在 (0,2]')
        self.positions = [vector(q) for q in positions]
        from .episode import resolve_times
        self.times = [t/speed for t in resolve_times(timestamps,len(self.positions),None)]
        self.elapsed = 0
        q = self.positions[0].copy()
        current = self.backend.get_state()['position']
        q[6], q[13] = current[6], current[13]
        self._move(q, 'await_gripper', time.monotonic() if now is None else now, 'moving_start')

    def confirm_gripper(self, now=None):
        if self.state != 'await_gripper': raise ValueError('必须先到达起点')
        self._move(self.positions[0], 'ready', time.monotonic() if now is None else now, 'moving_gripper')

    def play(self, now=None):
        if self.state != 'ready': raise ValueError('必须先确认夹爪并到位')
        self.started = time.monotonic() if now is None else now
        self.state = 'playing'; self.last_tick = self.started

    def pause(self):
        if self.state not in self.MOVING: return
        self.saved = self.state
        try: self.hold = vector(self.backend.get_state()['position'])
        except Exception as exc:
            self.state='fault'; self.armed=False; self.saved=None; self.error=str(exc); raise
        if self.state == 'playing':
            self.elapsed = max(0, (self.last_tick or self.started)-self.started)
        self.state = 'paused'
        self.backend.send_joints(self.hold)

    def resume(self, now=None):
        if self.state != 'paused': raise ValueError('当前不在暂停状态')
        now = time.monotonic() if now is None else now
        self.backend.check_control()
        if self.saved == 'playing':
            # Do not jump back to an old target: rejoin from measured hold at paused time.
            remaining = [(t,q) for t,q in zip(self.times,self.positions) if t>self.elapsed]
            if not remaining:
                self.state='complete'; return
            q = vector(self.backend.get_state()['position'])
            self.positions=[q]+[v for _,v in remaining]
            offset=max(0.,.05-(remaining[0][0]-self.elapsed))
            self.times=[0.]+[t-self.elapsed+offset for t,_ in remaining]
            self.started=now; self.last_tick=now; self.state='playing'
        else:
            self._move(self.target,self.next_state,now,self.saved)
        self.saved=None

    def tick(self, now=None):
        now=time.monotonic() if now is None else now
        if self.state not in self.MOVING | {'paused','ready','await_gripper','complete'}: return
        try:
            q=vector(self.backend.get_state()['position'])
            self.backend.check_control()
            if self.state in ('paused','ready','await_gripper','complete'):
                target=self.hold if self.state=='paused' else self.target
                self.backend.send_joints(target); return
            if self.last_tick is not None and not 0 <= now-self.last_tick <= self.max_control_gap:
                self.pause(); self.error='控制周期停顿，已暂停，请显式恢复'; return
            self.last_tick=now
            elapsed=max(0,now-self.started)
            if self.state=='playing':
                i=max(0,min(len(self.times)-2,bisect.bisect_right(self.times,elapsed)-1))
                alpha=min(1.,max(0.,(elapsed-self.times[i])/(self.times[i+1]-self.times[i])))
                target=[a+(b-a)*alpha for a,b in zip(self.positions[i],self.positions[i+1])]
                self.target=target
                self.backend.send_joints(target)
                if elapsed>=self.times[-1]:
                    if all(abs(a-b)<=tol for a,b,tol in zip(q,self.positions[-1],self.tolerances)):
                        self.state='complete'; self.target=self.positions[-1]
                    elif elapsed>self.times[-1]+10: raise RuntimeError('末帧到位超时')
            else:
                alpha=min(1.,elapsed/self.duration)
                target=[a+(b-a)*alpha for a,b in zip(self.start_q,self.target)]
                self.backend.send_joints(target)
                if alpha==1 and all(abs(a-b)<=tol for a,b,tol in zip(self.backend.get_state()['position'],self.target,self.tolerances)):
                    self.state=self.next_state
                elif elapsed>self.duration+10: raise RuntimeError('移动到位超时')
        except Exception as exc:
            self.state='fault'; self.armed=False; self.saved=None; self.error=str(exc)
            raise
