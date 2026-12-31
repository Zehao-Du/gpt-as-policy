import unittest
from aloha_piperx.episode import resolve_times
class Tests(unittest.TestCase):
 def test_missing_requires_fps(self):
  with self.assertRaises(ValueError): resolve_times(None,3,None)
  self.assertEqual(resolve_times(None,3,20),[0,.05,.1])
 def test_bad_timestamps_not_silently_replaced(self):
  for ts in ([0,0,1],[0,2,1],[0,float('nan'),2]):
   with self.assertRaises(ValueError): resolve_times(ts,3,20)
 def test_valid_relative_times(self): self.assertEqual(resolve_times([100,101,103],3,None),[0,1,3])
