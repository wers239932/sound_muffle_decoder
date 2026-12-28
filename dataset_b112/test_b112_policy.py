"""Pure synthetic tests of the public B112 policy extract, no media/model inputs."""
import unittest,math
from b112_policy import *
def policy():
 # Arbitrary synthetic class locations; not the original label/group map.
 return {"groups":{"music_or_singing":(100,101),"instrument_including_bells":(102,),"broadcast":(103,),"speech_or_spoken_voice":(104,),"non_speech_human_vocals":(105,)},"added":(106,107,108),"speech":(109,),"positive":{"typing":(110,),"printing":(111,),"copymachine":(111,),"stapler":(112,),"typewriter_paper":(113,),"scissors":(114,)},"support":{"typewriter_paper":(115,)}}
def score(*entries,base=True):
 z=[0.0]*N_CLASSES
 if base:
  for k in range(200,208):z[k]=.09
 for k,v in entries:z[k]=v
 return z
def view(z,role="dns",cat="typing"):return evaluate_view(z,policy(),role,cat)
class Tests(unittest.TestCase):
 def test_window_exact(self):
  self.assertEqual(starts(15600),[0]);self.assertEqual(starts(23400),[0,7800]);self.assertEqual(starts(23401),[0,7800,7801])
  self.assertEqual(resample_count(100000,48000),33334)
  with self.assertRaises(ValueError):starts(15599)
 def test_old_any(self):
  z=score((100,.10),*((200+i,.2) for i in range(8)))
  self.assertTrue(view([z])["old_flags"]["music_or_singing"])
 def test_old_top3(self):
  z=score((100,.05),(200,.3),(201,.2),base=False)
  self.assertTrue(view([z])["old_flags"]["music_or_singing"])
  z=score((100,.049),(200,.3),(201,.2),base=False)
  self.assertFalse(view([z])["old_flags"]["music_or_singing"]);self.assertTrue(view([z])["strict_flags"]["music_or_singing"])
 def test_strict_any_and_rank(self):
  z=score((100,.05),*((200+i,.2) for i in range(8)))
  self.assertTrue(view([z])["strict_flags"]["music_or_singing"])
  z=score((100,.049),*((200+i,.2) for i in range(8)))
  self.assertFalse(view([z])["strict_flags"]["music_or_singing"])
  z=score((100,.02),(150,.02),(200,.2),(201,.2),(202,.2),(203,.2),base=False)
  self.assertTrue(view([z])["strict_flags"]["music_or_singing"])
 def test_strong_priority(self):
  z=score((100,.25));self.assertFalse(view([z])["old_strong_priority"]["music_or_singing"]);self.assertTrue(view([z,z])["old_strong_priority"]["music_or_singing"])
  self.assertTrue(view([score((100,.5))])["old_strong_priority"]["music_or_singing"])
 def test_added_ambiguous(self):
  self.assertTrue(view([score((106,.05),*((200+i,.2) for i in range(8)))])["strict_flags"]["added_media_vocal_ambiguous"])
 def test_dns_positive_not_clearance(self):
  s=view([score((109,.5),(110,.2)),score((109,.5),(110,.2))]);x=summarize_file("dns","typing",1,[s])
  self.assertTrue(x["expected_plausible"]);self.assertEqual(x["status"],"NO_FLAG_PLAUSIBLE_NOT_CLEARED");self.assertFalse(x["semantic_ready"]);self.assertFalse(x["training_ready"])
 def test_dns_separate_windows(self):
  s=view([score((109,.5)),score((109,.5)),score((110,.2))])
  self.assertEqual(summarize_file("dns","typing",1,[s])["status"],"HOLD_INCONCLUSIVE_POSITIVE")
 def test_flag_overrides_positive(self):
  s=view([score((109,.5),(110,.2),(100,.12)),score((109,.5),(110,.2))])
  x=summarize_file("dns","typing",1,[s]);self.assertTrue(x["expected_plausible"]);self.assertEqual(x["status"],"HOLD_FLAGGED_AMBIGUOUS")
 def test_museum_only_voice_risk(self):
  z=score((104,.06),(114,.5))
  s=view([z],"museum","scissors");self.assertEqual(summarize_file("museum","scissors",1,[s])["status"],"HOLD_FLAGGED_AMBIGUOUS")
  self.assertNotIn("speech_or_spoken_voice",view([z])["strict_flags"])
 def test_stereo_union_and_broad(self):
  s=view([score((113,.5))],"museum","typewriter_paper")
  self.assertEqual(summarize_file("museum","typewriter_paper",2,[s,s,s])["status"],"HOLD_DEVICE_PLAUSIBLE_ACTION_UNCERTAIN")
  f=view([score((113,.5),(104,.06))],"museum","typewriter_paper")
  self.assertEqual(summarize_file("museum","typewriter_paper",2,[s,f,s])["status"],"HOLD_FLAGGED_AMBIGUOUS")
  with self.assertRaises(ValueError):summarize_file("museum","typewriter_paper",2,[s])
 def test_overshoot_and_stapler(self):
  s=view([score((114,.5))],"museum","scissors")
  self.assertEqual(summarize_file("museum","scissors",1,[s],4)["status"],"HOLD_RESAMPLE_OVERSHOOT")
  b=view([score((112,.5))],"museum","stapler")
  self.assertEqual(summarize_file("museum","stapler",1,[b])["status"],"HOLD_INCONCLUSIVE_EXACT_OBJECT_UNSUPPORTED")
 def test_invalid_scores(self):
  for z in ([0]*520,score((100,float("nan"))),score((100,-.01)),score((100,1.1))):
   with self.assertRaises(ValueError):view([z])
if __name__=="__main__":unittest.main(verbosity=2)
