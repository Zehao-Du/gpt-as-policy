"""Import example: no training framework needed. Requires sourced ROS2 environment."""
from aloha_piperx.config import load_config
from aloha_piperx.ros_backend import RosBackend
import time

def main(config_path):
    backend=RosBackend(load_config(config_path))
    try:
        while True:
            print(backend.get_state())
            time.sleep(.5)
    finally:backend.close()
