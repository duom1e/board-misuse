"""Measure source-frame four-choice review over a bounded set of model proposals."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"occlusion_foodtrack_20261209"))
from run_foodtrack import KNOWN, read, sha, write, overlap
from run_live import ROOT, REFERENCE, TRACK, choice

OUT = HERE/"source_top3.json"


def gather(light, manifest, tracker):
    index = {(r["window"],r["frame"],r["model"],r["imgsz"]):r for r in light["rows"]}
    arms = [("foodseg",640),("vegetable",960)]
    records = []
    for w in manifest["windows"]:
        video = w["video"]
        source = tracker["sources"][video]
        cap = cv2.VideoCapture(str(ROOT/source["project_relative_path"]))
        try:
            for a in w["anchors"]:
                reference = a.get("food_box")
                if a["state"] not in KNOWN:
                    continue
                at = a["frame"]
                assert cap.set(cv2.CAP_PROP_POS_FRAMES,at)
                ok,img = cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==at+1
                for model,size in arms:
                    r = index[w["id"],at,model,size]
                    visible = sorted((p for p in r["boxes"] if p["score"]>=.05),
                                     key=lambda p:p["score"],reverse=True)[:3]
                    for idx, b in enumerate(visible,1):
                        score = overlap(b["xyxy"],reference)[0]
                        records.append(({"window":w["id"],"video":video,"frame":at,"camera":w["camera"],
                                         "model":model,"size":size,"rank":idx,"truth":a["state"],
                                         "box":b["xyxy"],"iou":score},img))
        finally:
            cap.release()
    return records


def tally(rows):
    summary = {}
    for model in {"foodseg","vegetable"}:
        summary[model] = {}
        for capacity in (1,3):
            candidates = [r for r in rows if r["model"]==model and r["rank"]<=capacity]
            matched = [r for r in candidates if r["iou"]>=.50]
            correct = [r for r in matched if r["truth"]==r["answer"]]
            key = lambda r:(r["window"],r["frame"])
            summary[model][str(capacity)] = {
                "calls":len(candidates),"localized_targets":len(set(map(key,matched))),
                "correct_targets":len(set(map(key,correct))),
                "correct_held_targets":len({key(r) for r in correct if r["truth"]=="held"}),
                "unmatched_options":dict(Counter(r["answer"] for r in candidates if r["iou"]<.50)),
            }
    return summary


def run():
    cli = argparse.ArgumentParser()
    cli.parse_args()
    light_path = HERE/"light_proposals.json"
    light,manifest,tracker = map(read,(light_path,REFERENCE,TRACK))
    assert light["manifest_sha256"]==sha(REFERENCE)
    items = gather(light,manifest,tracker)
    pick = choice()
    artifact = {"stage":"in_progress","light_source_sha256":sha(light_path),
                "scope":"Offline source-frame top-3 for two fixed archived detector settings, every selected candidate "
                        "is queried without truth-based selection. No asynchronous deadline or deployment claim.",
                "rows":[]}
    for meta,img in items:
        begin = perf_counter()
        answer, logits = pick(img,meta["box"])
        artifact["rows"].append({**meta,"answer":answer,"scores":logits,
                                 "runtime_ms":1000*(perf_counter()-begin)})
        if len(artifact["rows"])%8==0:
            write(OUT,artifact)
    artifact["stage"]="complete"
    artifact["summary"]=tally(artifact["rows"])
    write(OUT,artifact)
    print(artifact["summary"])


if __name__=="__main__":
    run()
