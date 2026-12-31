import tempfile
from pathlib import Path
import unittest
try:
 import h5py
 import numpy as np
except ImportError:h5py=None
from aloha_piperx.episode import read_episode
@unittest.skipIf(h5py is None,'data Python required')
class Tests(unittest.TestCase):
 def test_follower_data_not_zero_master(self):
  with tempfile.TemporaryDirectory() as temp:
   path=Path(temp)/'episode.hdf5';(Path(temp)/'image.jpg').write_bytes(b'fake')
   with h5py.File(path,'w') as f:
    f['size']=2;f['timestamp']=[100,100.1]
    for name in ('masterLeft','masterRight'):f['arm/jointStatePosition/'+name]=np.zeros((2,7))
    f['arm/jointStatePosition/puppetLeft']=np.full((2,7),.01)
    f['arm/jointStatePosition/puppetRight']=np.full((2,7),.02)
    for cam in ('front','left','right'):f['camera/color/'+cam]=[b'image.jpg',b'image.jpg']
   result=read_episode(path)
   self.assertEqual(result['positions'][0],[.01]*7+[.02]*7)
   self.assertAlmostEqual(result['times'][1],.1)
