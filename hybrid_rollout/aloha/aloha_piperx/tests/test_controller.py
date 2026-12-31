import unittest
from aloha_piperx.controller import Controller
from aloha_piperx.mock import MockBackend
class Tests(unittest.TestCase):
 def setup_robot(self):
  b=MockBackend(); c=Controller(b,max_control_gap=100); c.arm(True); return b,c
 def test_transition_keeps_gripper_and_requires_confirmation(self):
  b,c=self.setup_robot(); b.q[6]=.02; b.q[13]=.03
  c.prepare([[.1]*6+[.01]+[.1]*6+[.01]]*2,[0,1],now=0)
  c.tick(20); self.assertEqual(b.q[6],.02); self.assertEqual(c.state,'await_gripper')
  c.confirm_gripper(now=20); c.tick(40); self.assertEqual(c.state,'ready'); self.assertEqual(b.q[6],.01)
 def test_pause_freezes_and_requires_explicit_resume(self):
  b,c=self.setup_robot(); c.prepare([[.1]*14]*2,[0,1],now=0); c.tick(.1)
  c.pause(); q=b.q.copy(); c.tick(100); self.assertEqual(b.q,q); self.assertEqual(c.state,'paused')
  c.resume(now=100); self.assertEqual(c.state,'moving_start')
 def test_reprepare_cancels_previous(self):
  b,c=self.setup_robot(); c.prepare([[.1]*14]*2,[0,1],now=0); c.pause(); c.reset(); c.tick(30)
  self.assertEqual(c.state,'alignment')
 def test_unverified_real_backend_cannot_arm(self):
  b=MockBackend(); b.simulated=False
  with self.assertRaises(ValueError): Controller(b).arm(True)
 def test_stale_feedback_faults(self):
  b,c=self.setup_robot(); c.prepare([[.1]*14]*2,[0,1],now=0); b.stale=True
  with self.assertRaises(RuntimeError): c.tick(.1)
  self.assertEqual(c.state,'fault')

 def test_long_gap_pauses_instead_of_jumping(self):
  b=MockBackend();c=Controller(b);c.arm(True);c.prepare([[.1]*14]*2,[0,1],now=0)
  c.tick(5);self.assertEqual(c.state,'paused');self.assertEqual(b.q,[0.]*14)
 def test_resume_preserves_short_time_spacing(self):
  b,c=self.setup_robot();c.positions=[[0.]*14]*3;c.times=[0,.01,.02];c.elapsed=0;c.state='paused';c.saved='playing'
  c.resume(now=0);self.assertGreater(c.times[2],c.times[1])
 def test_start_arrival_requires_measured_state(self):
  class Slow(MockBackend):
   def send_joints(self,q):self.sent.append(q)
  b=Slow();c=Controller(b,max_control_gap=100);c.arm(True)
  c.prepare([[.1]*14]*2,[0,1],now=0);c.tick(2)
  self.assertEqual(c.state,'moving_start')
 def test_pause_target_is_frozen(self):
  b,c=self.setup_robot();c.prepare([[.1]*14]*2,[0,1],now=0);c.tick(.1);c.pause()
  frozen=b.q.copy();b.q=[.2]*14;c.tick(2);self.assertEqual(b.q,frozen)
 def test_nonfinite_settings_rejected(self):
  with self.assertRaises(ValueError):Controller(MockBackend(),joint_speed=float('nan'))

 def test_speed_multiplier_changes_duration(self):
  b,c=self.setup_robot();q=[0.]*14;c.prepare([q,q],[100,102],speed=.5,now=0)
  self.assertEqual(c.times,[0,4])
 def test_complete_workflow(self):
  b,c=self.setup_robot();q=[.02]*6+[.01]+[.03]*6+[.02];c.prepare([q,q],[0,1],now=0)
  c.tick(1);self.assertEqual(c.state,'await_gripper');c.confirm_gripper(now=1)
  c.tick(4);self.assertEqual(c.state,'ready');c.play(now=4);c.tick(5);self.assertEqual(c.state,'complete')
