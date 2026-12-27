"""Synthetic-only speaker identity regression; no private actual rows/audio."""
import unittest
import b13_preflight as P
class Speaker(unittest.TestCase):
 def test_known_prefix(self):
  for p in ('tc100','test-clean','dev-clean'):
   self.assertEqual(P.parse_speaker(p+'_123'),('123',p,p+'_123'))
 def test_unknown(self):
  for s in ('123','unknown_123','tc100_0123','TC100_123','tc100_','test-clean_0','dev-clean_12_3','tc100_123x',123,None):
   with self.assertRaises(ValueError):P.parse_speaker(s)
 def test_repeat(self):
  self.assertEqual(P.verify_speakers([dict(speaker='123',speaker_raw='tc100_123')]*2),{'123':'tc100_123'})
 def test_collision(self):
  with self.assertRaises(ValueError):P.verify_speakers([dict(speaker='123',speaker_raw='tc100_123'),dict(speaker='123',speaker_raw='test-clean_123')])
if __name__=='__main__':unittest.main(verbosity=2)
