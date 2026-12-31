"""Interface illustration, not an automatically executed inference script."""
from aloha_piperx import Controller

def execute_chunk(backend, actions, dt, *, master_disconnected, hold_verified):
    """actions are N x 14 absolute joints/grippers; callers own observation processing."""
    import time
    controller=Controller(backend,hold_verified=hold_verified)
    controller.arm(master_disconnected)
    controller.prepare(actions,[i*dt for i in range(len(actions))])
    return controller  # Caller ticks and handles await_gripper/ready/pause explicitly.
