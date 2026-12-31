import time
class MockBackend:
    simulated=True
    def __init__(self): self.q=[0.]*14; self.stale=False; self.images={}; self.sent=[]
    def get_state(self):
        if self.stale: raise RuntimeError('模拟反馈过期')
        return {'position':self.q.copy(),'received_at':time.monotonic()}
    def check_control(self): pass
    def send_joints(self,q): self.q=list(q); self.sent.append(self.q.copy())
    def get_images(self): return dict(self.images)
    def prepare_devices(self, arms=False): pass
    def close(self): pass
