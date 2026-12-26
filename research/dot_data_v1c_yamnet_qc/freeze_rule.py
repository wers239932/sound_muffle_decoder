import json,hashlib,pathlib,datetime
p=pathlib.Path('.')
labels=(p/'yamnet_label_list.txt').read_text().splitlines()
assert len(labels)==521 and len(set(labels))==521
assert [labels[i] for i in (0,12,24,32,63,65,132,133,210,211,276)]==['Speech','Whispering','Singing','Humming','Chatter','Hubbub, speech noise, speech babble','Music','Musical instrument','Scratching (performance technique)','Pop music','Scary music']
# Exact metadata classes plus a compact set of anatomically/acoustically related classes,
# selected solely from the official label map before any corpus inference.
targets={
 'Walk_and_footsteps':[48,46,47], 'Run':[46,48,47],
 'Computer_keyboard':[380,378,379,485,486], 'Keys_jangling':[373,436,489],
 'Tick-tock':[402,401,400,485],
 'Chink_and_clink':[436,358,359,374,435,478,489], 'Slam':[352,348,353,454,455,460],
 'Clapping':[58,56,62], 'Crushing':[472,473,493,464],
 'Thump_and_thud':[454,455,460,461,462], 'Crack':[434,433,464,428,437],
 'Hammer':[413,412,354,353,462]}
groups={'music_or_singing': sorted(set(range(24,33))|set([132])|set(range(211,277))),
        'instrument_including_bells':list(range(133,211)),
        'speech_or_spoken_voice':list(range(0,13))+[63,65],
        'non_speech_human_vocals':list(range(13,24))+list(range(33,46))+[61,64,66],
        'broadcast': [518,519]}
plan={'schema':'fsd_semantic_review_flags_v1','frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'model_name':'MediaPipe YAMNet classification TFLite v1','model_url':'https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet/resolve/main/yamnet.tflite','model_card':'https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet','official_docs':'https://developers.google.com/edge/mediapipe/solutions/audio/audio_classifier','license':'Apache-2.0','model_sha256':'4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf','label_sha256':'8e1267a120c1932b7273c0d0e0c5529edbb9a35512b437b1c8982baa59047051','windows':{'sr':16000,'samples':15600,'hop':7800,'terminal':'exact last full window, no padding','resampler':'scipy.signal.resample_poly(160,441), default Kaiser beta=5; float64 int16/32768 then float32, clamp to [-1,1], log clamp count','threads':1},'screen_rule':'For each group flag if any window has group maximum >=0.10 OR any group member among global top3 with score >=0.05 (uncalibrated sensitivity-first review heuristic). Strong review priority: group maximum >=0.50 in any window OR >=0.25 in >=2 overlapping windows. No implication of probabilities or independence.', 'target_support_rule':'Declared target/near-neighbor score >=0.10 OR class among global top5 with score >=0.05 in a frame. Clip mismatch review if zero supported windows. For energy-prior/target, separately flag if no supported window whose interval contains center of corresponding 128ms raw event. Not a timed semantic label. Broad unrelated dominance review if non-generic, non-target top1 >=0.50 and no target support in that window. Generic classes 494..520 exempt from dominance but do not confer target support. Human must review every clip; Foley remains not natural; creator overlap stays ineligible; no automatic accept/reject or reassignment. Music/instrument/broadcast flags require explicit no-training/no-eval review hold.', 'groups':{k:{str(i):labels[i] for i in v} for k,v in groups.items()},'target_classes':{k:{str(i):labels[i] for i in v} for k,v in targets.items()},'thresholds':{'group_any':.1,'group_top3_floor':.05,'strong_any':.5,'strong_twice':.25,'target_any':.1,'target_top5_floor':.05,'unrelated_dominance':.5},'inherited_metadata':'Only the prior manually vetted fixed CC0 roster already acquired; retain previous raw/creator/Foley flags. No source GET, no model-based replacements, no use of sound restoration model or E6. Scores are review hints only.'}
assert not (p/'RULE_FROZEN.json').exists()
(p/'RULE_FROZEN.json').write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n')
print('pre-inference rule_sha256',hashlib.sha256((p/'RULE_FROZEN.json').read_bytes()).hexdigest())
