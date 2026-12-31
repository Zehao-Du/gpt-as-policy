"""ROS runtime test: timers/subscriptions only, no drivers or motion publishers."""
import time
import unittest
try:
 import rclpy
except ImportError:rclpy=None

@unittest.skipIf(rclpy is None,'requires ROS2 environment')
class ContextTests(unittest.TestCase):
 def test_private_context_executes_and_closes(self):
  from aloha_piperx.ros_backend import RosBackend
  backend=RosBackend({'camera_topics':{}})
  fired=[]
  try:
   timer=backend.node.create_timer(.02,lambda:fired.append(True))
   deadline=time.monotonic()+1
   while time.monotonic()<deadline and not fired:time.sleep(.02)
   self.assertTrue(fired,'private-context executor never serviced callback')
   self.assertTrue(backend.thread.is_alive())
  finally:backend.close()
  self.assertFalse(backend.thread.is_alive())
