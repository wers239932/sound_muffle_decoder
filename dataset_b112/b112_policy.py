"""B112 public policy-only extract; no roster, model, label mapping, audio or file access.

Numeric window/risk rules retained; caller supplies a validated group/class policy.
This is not the complete private diagnostic runtime or an audio classifier.
"""
from __future__ import annotations
import math
WINDOW=15600; HOP=7800; SR=16000; N_CLASSES=521
GROUP_COUNTS={"music_or_singing":76,"instrument_including_bells":78,"speech_or_spoken_voice":15,"non_speech_human_vocals":27,"broadcast":2}
COMMON=("music_or_singing","instrument_including_bells","broadcast")
ADDED=("Whistling","Speech synthesizer","Sound effect")
SPEECH=("Speech","Conversation","Narration, monologue")
POS={
 "typing":("Typing","Computer keyboard"),"printing":("Printer",),"copymachine":("Printer",),
 "stapler":("Clicking","Tap","Mechanisms"),"typewriter_paper":("Typewriter",),
 "scissors":("Scissors",)}
SUPPORT={"typewriter_paper":("Rustle","Crumpling, crinkling")}
def require(condition,reason):
 if not condition: raise ValueError(reason)
def starts(n):
 require(isinstance(n,int) and n>=WINDOW,"unsupported window length")
 s=list(range(0,n-WINDOW+1,HOP))
 if s[-1]!=n-WINDOW:s.append(n-WINDOW)
 return s
def resample_count(n,sr):
 require(sr in (16000,44100,48000,96000) and n>0,"native geometry")
 return (n*SR+sr-1)//sr
def applicable(policy,role):
 require(role in ("dns","museum"),"invalid role")
 return tuple(COMMON if role=="dns" else GROUP_COUNTS)
def checked_score(row):
 require(len(row)==N_CLASSES,"invalid model score dimension")
 vals=tuple(float(x) for x in row)
 require(all(math.isfinite(x) and 0<=x<=1.000001 for x in vals),"invalid model score value")
 return vals
def evaluate_view(score_rows,policy,role,category):
 """One channel or legacy mono view; returns only bounded aggregate booleans/counts."""
 require(category in POS and role in ("dns","museum"),"unsupported category")
 require(bool(score_rows),"no score windows")
 old_names=applicable(policy,role)
 group_flags={k:False for k in old_names}
 strong_once={k:False for k in old_names}; strong_twice={k:0 for k in old_names}
 strict={k:False for k in old_names+("added_media_vocal_ambiguous",)}
 speech=0; target=0; joint=0; support=0
 ps=policy["positive"][category]; ss=policy["support"].get(category,())
 for row in score_rows:
  x=checked_score(row); ranks=sorted(range(N_CLASSES),key=lambda i:(-x[i],i))
  t3=set(ranks[:3]); t5=set(ranks[:5])
  for k in old_names:
   ix=policy["groups"][k]; mx=max(x[i] for i in ix)
   group_flags[k]|=mx>=.10 or any(i in t3 and x[i]>=.05 for i in ix)
   strong_once[k]|=mx>=.50; strong_twice[k]+=int(mx>=.25)
   strict[k]|=mx>=.05 or any(i in t5 for i in ix)
  ix=policy["added"]
  strict["added_media_vocal_ambiguous"]|=max(x[i] for i in ix)>=.05 or any(i in t5 for i in ix)
  speech_ok=any(i in t3 and x[i]>=.20 for i in policy["speech"])
  target_ok=any(i in t5 and x[i]>=.10 for i in ps)
  support_ok=any(i in t5 and x[i]>=.10 for i in ss)
  speech+=int(speech_ok);target+=int(target_ok);joint+=int(speech_ok and target_ok);support+=int(support_ok)
 return {"windows":len(score_rows),"old_flags":group_flags,
         "old_strong_priority":{k:bool(strong_once[k] or strong_twice[k]>=2) for k in old_names},
         "strict_flags":strict,"speech_windows":speech,"target_windows":target,
         "joint_windows":joint,"support_windows":support}
def summarize_file(role,category,channels,views,overshoot=0):
 """Equivalent anonymous numeric combination for a valid active recording.
 Roster identity and raw integrity checks belong to the omitted local runtime.
 """
 require(role in ("dns","museum") and category in POS,"unsupported category")
 require((category in ("typing","printing","copymachine"))==(role=="dns"),"category/role")
 require(channels in (1,2) and len(views)==(3 if channels==2 else 1),"wrong view count")
 require(type(overshoot) is int and overshoot>=0,"invalid overshoot count")
 flags=any(any(v["old_flags"].values()) or any(v["strict_flags"].values()) for v in views)
 positive=any(v["target_windows"]>0 for v in views)
 speech=any(v["speech_windows"]>=2 for v in views)
 joint=any(v["joint_windows"]>0 for v in views)
 plausible=positive and (speech and joint if role=="dns" else True)
 if flags: status="HOLD_FLAGGED_AMBIGUOUS"
 elif overshoot:status="HOLD_RESAMPLE_OVERSHOOT"
 elif not plausible:status="HOLD_INCONCLUSIVE_POSITIVE"
 elif category=="stapler":status="HOLD_INCONCLUSIVE_EXACT_OBJECT_UNSUPPORTED"
 elif category=="typewriter_paper":status="HOLD_DEVICE_PLAUSIBLE_ACTION_UNCERTAIN"
 else:status="NO_FLAG_PLAUSIBLE_NOT_CLEARED"
 return {"status":status,"risk_flag":bool(flags),"expected_plausible":bool(plausible),
 "speech_plausible":bool(speech),"joint_window_plausible":bool(joint),"type_scope":
 "printer_like_only" if category in ("printing","copymachine") else ("broad_impact_only" if category=="stapler" else "source_metadata_not_proof"),
 "resample_overshoot_samples":int(overshoot),"views":views,"semantic_ready":False,"training_ready":False,
 "content_verified":False,"live_recording_proven":False}
