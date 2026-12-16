"""Replay a predeclared crop trigger from frozen whole-frame detector proposals."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"occlusion_food_crop_20261214"
sys.path.insert(0,str(PREVIOUS))
from food_crop import (CONFIG, KNOWN, assign, dedup, filtered, load_truth, measure_overlap, mixes,
                       rank_candidates, read, sha, write)

PROTOCOL=HERE/"protocol.json"
CHOICES=("whole","center_always_replace","center_sparse_keep","center_sparse_foodseg",
         "center_disagreement_replace","center_sparse_or_disagreement_keep","center_oracle")


def best_iou(boxes, reference):
    return max((measure_overlap(b["box"],reference)[0] for b in boxes),default=0.)


def select(views, cfg, known):
    packed = mixes(views,cfg)
    original = packed["whole"][1]
    full = packed["whole"][0]
    center = packed["whole_center"][1]
    extras = packed["whole_center"][0][len(full):]
    unfiltered=filtered(views,{"whole"},cfg["score_threshold"])
    supported=rank_candidates({m:[p for p in unfiltered if p["model"]==m] for m in cfg["models"]},mode="agreement")
    sparse = len(original)<3
    disagreement=not any(p["trace"]["support_count"]>=2 for p in supported)
    center_foodseg=[p for p in filtered(views,{"center"},cfg["score_threshold"]) if p["model"]=="foodseg"]
    center_foodseg=dedup(sorted(center_foodseg,key=lambda p:p["score"],reverse=True),cfg["dedup_iou"],first=full)[len(full):]
    preserving=original+extras[:1] if sparse else original
    # Human-aware ceiling only: choose from the available genuinely novel center boxes,
    # while preserving the same hard total budget as the primary methods.
    best = original
    for slot in (None,*range(len(original))):
        prefix=original if slot is None else [p for i,p in enumerate(original) if i!=slot]
        if len(prefix)>=3:
            continue
        for added in extras:
            probe=prefix+[added]
            if sum(x is not None for x in assign(known,probe).values()) > sum(
                    x is not None for x in assign(known,best).values()):
                best=probe
    return {
        "whole":(original,()),
        "center_always_replace":(center,tuple(cfg["models"])),
        "center_sparse_keep":(preserving,tuple(cfg["models"]) if sparse else ()),
        "center_sparse_foodseg":(original+center_foodseg[:1] if sparse else original,("foodseg",) if sparse else ()),
        "center_disagreement_replace":(center if sparse or disagreement else original,
                                       tuple(cfg["models"]) if sparse or disagreement else ()),
        "center_sparse_or_disagreement_keep":(preserving,tuple(cfg["models"]) if sparse or disagreement else ()),
        "center_oracle":(best,tuple(cfg["models"])),
    },{"original_count":len(original),"cross_model_agreement":not disagreement,"new_center_options":len(extras)}


def evaluate(name):
    cfg=read(CONFIG)
    setup=read(PROTOCOL)
    assert setup["limits"]=={"score":cfg["score_threshold"],"dedup_iou":cfg["dedup_iou"],"budget":3}
    truth_paths,videos,data=load_truth(name)
    raw_path=PREVIOUS/f"{name}_crop_predictions.json"
    raw=read(raw_path)
    baseline=read(PREVIOUS/f"{name}_crop_scores.json")
    assert raw["stage"]=="complete" and raw["config_sha256"]==sha(CONFIG)
    assert raw["source_truth_sha256"]=={p.name:sha(p) for p in truth_paths}
    assert baseline["raw_sha256"]==sha(raw_path)
    keyed=defaultdict(list)
    for r in raw["rows"]:
        keyed[r["video"],r["frame"]].append(r)
    observed=[]
    for annotation in data:
        key=annotation["video"],annotation["frame"]
        entries=keyed[key]
        camera=videos[key[0]]["camera"]
        known=[t for t in annotation["targets"] if t["state"] in KNOWN]
        plans,flags=select(entries,cfg,known)
        for arm,(boxes,rescanned) in plans.items():
            assert len(boxes)<=3
            found=assign(known,boxes)
            executed=[r for r in entries if r["view"]=="whole" or (r["view"]=="center" and r["model"] in rescanned)]
            observed.append({"video":key[0],"frame":key[1],"camera":camera,"arm":arm,"flags":flags,
                "calls":len(executed),"center_calls":len(rescanned),"detector_ms":sum(r["ms"] for r in executed),
                "review_queue":boxes,
                "targets":[{"id":t["id"],"state":t["state"],"matched":found[t["id"]] is not None,
                            "assigned":found[t["id"]]} for t in known],
                "distractors":[{"id":d["id"],"kind":d["kind"],"hit":best_iou(boxes,d["box"])>=.50}
                               for d in annotation["distractors"]]})
    ref = {r["id"]:r["matched"] for q in observed if q["arm"]=="whole" for r in q["targets"]}
    index={}
    for camera in ("all","fixed","moving"):
        index[camera]={}
        for arm in CHOICES:
            now=[r for r in observed if r["arm"]==arm and camera in {"all",r["camera"]}]
            t=[a for r in now for a in r["targets"]]
            d=[a for r in now for a in r["distractors"]]
            gains=[r["id"] for r in t if r["matched"] and not ref[r["id"]]]
            losses=[r["id"] for r in t if not r["matched"] and ref[r["id"]]]
            index[camera][arm]={"frames":len(now),"targets":len(t),"hits":sum(r["matched"] for r in t),
                "held":sum(r["state"]=="held" for r in t),"held_hits":sum(r["state"]=="held" and r["matched"] for r in t),
                "nonfood":len(d),"nonfood_hits":sum(r["hit"] for r in d),"box_tasks":sum(len(r["review_queue"]) for r in now),
                "center_frames":sum(r["center_calls"]>0 for r in now),"calls":sum(r["calls"] for r in now),
                "median_detector_ms":median(r["detector_ms"] for r in now),"gains":gains,"losses":losses}
    for camera, tables in index.items():
        anchor=baseline["summary"][camera]
        assert tables["whole"]["hits"]==anchor["whole"]["fixed3"]["hits"]
        assert tables["center_always_replace"]["hits"]==anchor["whole_center"]["fixed3"]["hits"]
        assert tables["center_sparse_keep"]["hits"]>=tables["whole"]["hits"]
        assert tables["center_sparse_foodseg"]["hits"]>=tables["whole"]["hits"]
    return {"artifact_sha256":sha(raw_path),"summary":index,"frames":observed}


def main():
    result={"protocol_sha256":sha(PROTOCOL),"cohorts":{}}
    for cohort in ("development","transfer"):
        result["cohorts"][cohort]=evaluate(cohort)
        for name,r in result["cohorts"][cohort]["summary"]["all"].items():
            print(cohort,name,f"{r['hits']}/{r['targets']}",f"held {r['held_hits']}/{r['held']}",
                  f"non-food {r['nonfood_hits']}/{r['nonfood']}",f"center {r['center_frames']}/{r['frames']}",
                  f"calls {r['calls']}","boxes",r["box_tasks"],"gains/losses",len(r["gains"]),len(r["losses"]))
    write(HERE/"selective_crop_scores.json",result)


if __name__=="__main__":
    main()
