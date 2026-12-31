import unittest
import time
from unittest.mock import patch
try:
 import tkinter as tk
 from aloha_piperx.gui import ReplayApp
except ImportError:tk=None

@unittest.skipIf(tk is None,'Tk/Pillow required')
class Tests(unittest.TestCase):
 def setUp(self):
  try:self.root=tk.Tk()
  except tk.TclError as exc:self.skipTest(str(exc))
  with patch('aloha_piperx.gui.SpaceListener.start'):
   self.app=ReplayApp(self.root,{'hold_verified':False},None,True)
  self.root.update()
 def tearDown(self):
  if hasattr(self,'app'):self.app.close()
 def test_demo_selection_overlay_and_pause(self):
  app=self.app;self.assertEqual(len(app.records),1)
  app.controller.arm(True)
  r=app.records[0];app.controller.prepare(r['positions'],r['times'])
  app.pause();app.tick();self.assertEqual(app.controller.state,'paused')
  app.reset();self.assertEqual(app.controller.state,'alignment')
 def test_cancelled_preparation_cannot_arm(self):
  app=self.app;generation=app.generation
  app.reset();app.events.put(('prepared',(generation,(app.records[0],1.))))
  app.tick();self.assertFalse(app.controller.armed);self.assertEqual(app.backend.sent,[])
 def test_stale_confirmation_cannot_execute(self):
  app=self.app;called=[]
  app.confirm_entry('test',lambda:called.append(True));app.reset()
  dialogs=[w for w in app.root.winfo_children() if isinstance(w,tk.Toplevel)]
  dialog=dialogs[0]
  for widget in dialog.winfo_children():
   if widget.winfo_class()=='TEntry':widget.insert(0,'REPLAY')
  for widget in dialog.winfo_children():
   if widget.winfo_class()=='TButton' and widget.cget('text')=='确认':
    widget.invoke()
    break
  self.assertEqual(called,[])

 def test_workflow_shows_only_available_next_action(self):
  app=self.app
  self.assertIsNone(app.selected)
  self.assertTrue(app.primary.instate(['disabled']))
  app.select(app.records[0])
  self.assertEqual(app.primary.cget('text'),'对齐完成，准备回放')
  for state,label in [('await_gripper','确认夹爪开度'),('ready','开始回放'),
                      ('playing','暂停 [空格]'),('paused','继续回放'),
                      ('complete','重新准备')]:
   app.controller.state=state
   app.refresh_workflow()
   self.assertEqual(app.primary.cget('text'),label)
   self.assertTrue(app.primary.instate(['!disabled']))
  app.controller.state='alignment'

 def test_select_automatically_waits_for_live_cameras(self):
  app=self.app
  cameras=('front','left','right')
  app.config['camera_topics']={name:name for name in cameras}
  app.demo=False
  with patch.object(app.backend,'prepare_devices') as prepare, patch.object(
      app.backend,'get_images',side_effect=lambda: {
       name:(None,time.monotonic()) for name in cameras
      }), patch.object(app,'render_overlay'):
   app.select(app.records[0])
   self.assertTrue(app.busy)
   deadline=time.monotonic()+2
   while app.busy and time.monotonic()<deadline:
    self.root.update()
    time.sleep(.01)
   prepare.assert_called_once_with(arms=False,camera_profile=(360,200,30))
   self.assertFalse(app.busy)
   self.assertIn('三路相机画面已就绪',app.status.get())

 def test_large_alignment_defaults_to_head_and_returns_to_replay(self):
  app=self.app
  app.select(app.records[0])
  app.alignment_button.invoke()
  self.root.update()
  app.render_overlay()
  self.assertEqual(app.alignment_camera.get(),'front')
  self.assertIsNotNone(app.alignment_photo)
  self.assertGreater(app.alignment_photo.width(),app.live_photos[0].width())
  app.alignment_camera.set('right')
  app.alignment_rendered_at=0
  app.render_overlay()
  self.assertIn('右侧',app.alignment_status.get())
  self.assertTrue(app.alignment_window.attributes('-fullscreen'))
  window=app.alignment_window
  app.alignment_button.invoke()
  self.assertIs(app.alignment_window,window)
  app.finish_alignment()
  self.assertIn("下一步",app.status.get())
  self.assertTrue(any(isinstance(widget,tk.Toplevel) for widget in self.root.winfo_children()))
  self.assertIsNone(app.alignment_window)
  self.assertEqual(app.primary.cget('text'),'对齐完成，准备回放')

 def test_selection_and_head_buttons_visible_in_small_window(self):
  app=self.app
  self.root.geometry('800x600')
  self.root.update()
  self.assertFalse(app.canvas.winfo_ismapped())
  first_card=app.cards.winfo_children()[0]
  select_button=first_card.winfo_children()[0].winfo_children()[0]
  self.assertEqual(select_button.cget('text'),'选择这条轨迹')
  self.assertTrue(select_button.winfo_viewable())
  select_button.invoke()
  self.root.update()
  self.assertTrue(app.alignment_button.winfo_viewable())
  self.assertLessEqual(app.alignment_button.winfo_rootx()+app.alignment_button.winfo_width(),
                       self.root.winfo_rootx()+self.root.winfo_width())

 def test_overlay_keeps_dataset_aspect_and_reports_mismatched_live_resolution(self):
  try: import numpy as np
  except ImportError: self.skipTest('NumPy required')
  app=self.app
  app.select(app.records[0])
  matches=np.zeros((200,360,3),dtype=np.uint8)
  wrong_size=np.zeros((480,640,3),dtype=np.uint8)
  picture,status=app.overlay_image('front',{'front':(matches,time.monotonic())},(720,600))
  self.assertEqual(picture.size,(720,400))
  self.assertIn('360×200',status)
  _,status=app.overlay_image('front',{'front':(wrong_size,time.monotonic())},(720,600))
  self.assertIn('实时 640×480，数据 360×200',status)
