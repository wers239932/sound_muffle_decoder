"""Metadata-only FSD50K prospect audit. No audio downloads or protected/test content."""
import argparse, collections, csv, hashlib, io, json, re
from pathlib import Path
from zipfile import ZipFile
HASH = {
    "FSD50K.doc.zip":"a5c314ad2bf93d01b5921aa4270c70c90e28ac9a283ba9f08167490e728deb85",
    "FSD50K.ground_truth.zip":"db2396260a7b1fb06feb6ccac71685794fc89917d71c3a8d64a1de85c2cc0ebf",
    "FSD50K.metadata.zip":"9a738e032546f9a2c6e3d04566928d04a65fb79b422cc9d78bb781723537bd19",
    "esc50.csv":"ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246",
}
ALLOWED = {
 "Walk_and_footsteps":{"Walk_and_footsteps","Run"},
 "Knock":{"Knock","Door","Domestic_sounds_and_home_sounds","Wood"},
 "Tap":{"Tap","Glass","Hammer","Tools","Chink_and_clink","Wood","Dishes_and_pots_and_pans","Domestic_sounds_and_home_sounds"},
 "Thump_and_thud":{"Thump_and_thud","Wood","Door","Domestic_sounds_and_home_sounds","Tap","Slam"},
 "Slam":{"Slam","Door","Domestic_sounds_and_home_sounds","Wood"},
 "Clapping":{"Clapping","Hands"},
 "Wind":{"Wind"},
 "Fire":{"Fire","Crackle","Crack","Hiss"},
 "Siren":{"Siren","Alarm","Motor_vehicle_(road)","Vehicle"},
 "Church_bell":{"Church_bell","Bell"},
}
LICENSE = {
"http://creativecommons.org/licenses/by/3.0/":"CC-BY-3.0",
"http://creativecommons.org/publicdomain/zero/1.0/":"CC0-1.0"}
TEXT_FLAG=re.compile(r"(?i)(?<![a-z0-9])(?:musics?|musical|songs?|singing|vocal[s]?|instruments?|drums?|guitars?|piano|synth(?:esizer)?|beats?|loops?|speech|talking|voice[s]?|lyrics?|soundtrack|radio|television|remix(?:ed)?|movie)(?![a-z0-9])")
def main():
 p=argparse.ArgumentParser()
 p.add_argument("metadata_dir",type=Path);p.add_argument("--out",type=Path,required=True)
 a=p.parse_args(); d=a.metadata_dir
 for n,h in HASH.items():
  if hashlib.sha256((d/n).read_bytes()).hexdigest()!=h: raise ValueError("pinned public metadata SHA mismatch: "+n)
 with ZipFile(d/"FSD50K.metadata.zip") as z:
  meta=json.loads(z.read("FSD50K.metadata/dev_clips_info_FSD50K.json"))
  pp=json.loads(z.read("FSD50K.metadata/pp_pnp_ratings_FSD50K.json"))
 with ZipFile(d/"FSD50K.ground_truth.zip") as z:
  rows=list(csv.DictReader(io.StringIO(z.read("FSD50K.ground_truth/dev.csv").decode())))
 # All ESC original IDs, including sealed fold's metadata exclusion only.
 # No fold-5 waveforms or metrics; never print/classify its individual IDs.
 with (d/"esc50.csv").open() as f:esc={str(int(x["src_file"])) for x in csv.DictReader(f)}
 if not (len(rows)==len(meta)==40966 and len(esc)==1524): raise ValueError("metadata coverage mismatch")
 candidates=set(); outcounts={}
 for target, allowed in ALLOWED.items():
  base=[r for r in rows if target in r["labels"].split(",")]
  licensed=[r for r in base if r["fname"] not in esc and meta[r["fname"]]["license"] in LICENSE]
  strict=[r for r in licensed if set(r["labels"].split(","))<=allowed]
  def votes(r): return pp.get(r["fname"],{}).get(dict(zip(r["labels"].split(","),r["mids"].split(",")))[target],[])
  strong=[r for r in strict if votes(r).count(1.0)>=2]
  cleantext=[r for r in strong if not TEXT_FLAG.search(" ".join([meta[r["fname"]]["title"],*meta[r["fname"]]["tags"]]))]
  outcounts[target]={"all_dev":len(base),"licensed_no_ESC":len(licensed),"strict_label":len(strict),"predominant_2PP":len(strong),
      "predominant_CC0":sum(LICENSE[meta[r["fname"]]["license"]]=="CC0-1.0" for r in strong),
      "predominant_uploaders":len({meta[r["fname"]]["uploader"] for r in strong}),
      "also_title_tag_clean":len(cleantext),"title_tag_clean_uploaders":len({meta[r["fname"]]["uploader"] for r in cleantext}),
      "title_tag_clean_CC0":sum(LICENSE[meta[r["fname"]]["license"]]=="CC0-1.0" for r in cleantext)}
  candidates.update(r["fname"] for r in cleantext)
 a.out.mkdir(parents=True,exist_ok=False)
 counts={"scope":"FSD50K dev annotations only; duration not provided, no audio, not proof of eligible recordings",
         "source_metadata_sha256":HASH,"dev_rows":len(rows),"dev_splits":dict(collections.Counter(r["split"] for r in rows)),
         "dev_original_clip_licenses":dict(collections.Counter(x["license"] for x in meta.values())),
         "ESC_all_src_file_exclusion_count":len(esc),"FSD_dev_ESC_intersection_count":len(set(meta)&esc),
         "criteria":"CC0 or CC BY; conservative allowed labels, >=2 target PP votes, exclude ESC src_file; optional title/tag exclusion",
         "allowed_label_sets":{k:sorted(v) for k,v in ALLOWED.items()},"counts":outcounts,"unique_title_tag_clean_candidates":len(candidates),
         "missing":"Freesound individual current license/availability/duration/pack; raw content and physical recording dedup; acoustic prior+target qualification; independent speech. No READY."}
 (a.out/"counts.json").write_text(json.dumps(counts,indent=2,ensure_ascii=False),encoding="utf8")
 print(json.dumps(counts,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
