"""Compare full-frame and tiled food proposals at the same operating confidence."""
import argparse
import hashlib
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RANK = HERE.parent / "occlusion_rank_transfer_20261210"
PREV = HERE.parent / "occlusion_fast_async_20261210"
sys.path.insert(0, str(RANK))
from pilot_data import KNOWN, read, sha, verify_box, write
from pilot_score import assign
from rank_context import measure_overlap, rank_candidates

CONFIG = HERE / "protocol.json"
ARMS = ("whole", "whole_center", "whole_corners", "whole_all")


def tiles(width, height):
    result = [("whole", (0, 0, width, height))]
    taken = {result[0][1]}
    cw, ch = round(width*.74), round(height*.74)
    for number, (x, y) in enumerate(((0,0),(width-cw,0),(0,height-ch),(width-cw,height-ch)), 1):
        rect = (x,y,x+cw,y+ch)
        if rect not in taken:
            result.append((f"corner_{number}",rect))
            taken.add(rect)
    w,h = round(width*.90),round(height*.90)
    x,y = (width-w)//2,(height-h)//2
    center=(x,y,x+w,y+h)
    if center not in taken:
        result.append(("center",center))
    return result


def load_truth(cohort):
    cfg = read(CONFIG)
    if cohort=="development":
        paths = (RANK/"fixed_truth.json",RANK/"moving_truth.json")
    else:
        paths = (HERE/"prelabel/truth.json",)
    sections = [read(p) for p in paths]
    videos = {k:v for part in sections for k,v in part["sources"].items()}
    frames = sorted((r for part in sections for r in part["frames"]),key=lambda x:(x["video"],x["frame"]))
    assert {r["video"] for r in frames} == set(videos)
    assert len(frames)==len({(r["video"],r["frame"]) for r in frames})
    if cohort=="transfer":
        assert not set(videos).intersection(cfg["excluded_transfer"])
        assert {r["camera"] for r in videos.values()}=={"fixed","moving"}
    return paths,videos,frames


def native_sources(videos, frames):
    caps = {}
    images = {}
    try:
        for r in frames:
            video,number = r["video"],r["frame"]
            source = videos[video]
            if video not in caps:
                original = ROOT/source["project_relative_path"]
                assert sha(original)==source["source_sha256"]
                caps[video] = cv2.VideoCapture(str(original))
                assert caps[video].isOpened() and abs(caps[video].get(cv2.CAP_PROP_FPS)-source["fps"])<.01
            cap=caps[video]
            assert cap.set(cv2.CAP_PROP_POS_FRAMES,number)
            ok,bgr=cap.read()
            assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==number+1 and list(bgr.shape[1::-1])==source["native_wh"]
            assert hashlib.sha256(bgr.tobytes()).hexdigest()==r["decoded_bgr_sha256"],(video,number)
            assert all(verify_box(a["box"],*source["native_wh"]) for a in (*r["targets"],*r["distractors"]))
            assert all(t["state"] in KNOWN|{"unknown"} for t in r["targets"])
            images[video,number]=bgr
    finally:
        for cap in caps.values():
            cap.release()
    return images


def predict(cohort):
    import torch
    from ultralytics import YOLO

    cfg=read(CONFIG)
    files,videos,frames=load_truth(cohort)
    images=native_sources(videos,frames)
    registry=read(ROOT/"outputs/active_models.json")
    archived=read(PREV/"light_proposals.json")["weights"]
    output={"stage":"in_progress","config_sha256":sha(CONFIG),"cohort":cohort,
            "source_truth_sha256":{p.name:sha(p) for p in files},"weights":{},"rows":[]}
    def image_key(r):
        return r["video"],r["frame"],r["model"],r["view"]
    target_path=HERE/f"{cohort}_crop_predictions.json"
    prior={}
    if target_path.is_file():
        old=read(target_path)
        if old["source_truth_sha256"]==output["source_truth_sha256"] and old["config_sha256"]==output["config_sha256"]:
            prior={image_key(r):r for r in old["rows"]}
    for key,size in cfg["models"].items():
        weights=Path(registry[key]["weights"])
        assert sha(weights)==archived[key]["sha256"]
        output["weights"][key]=archived[key]
        detector=YOLO(str(weights))
        def call(image):
            return detector.predict(image,imgsz=size,conf=cfg["confidence_floor"],
                        iou=cfg["nms_iou"],rect=True,device=0,verbose=False,half=False)[0].boxes
        for image in list(images.values())[:3]:
            call(image)
        for (vid,frame),img in images.items():
            h,w=img.shape[:2]
            for view,(x,y,x2,y2) in tiles(w,h):
                index=vid,frame,key,view
                if index in prior:
                    output["rows"].append(prior[index])
                    continue
                start=perf_counter()
                boxes=call(img if view=="whole" else img[y:y2,x:x2])
                coords, scores, cats = boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
                torch.cuda.synchronize()
                elapsed=1000*(perf_counter()-start)
                proposals=[]
                for (l,t,r,b),score,cat in zip(coords,scores,cats,strict=True):
                    if r<=l or b<=t:
                        continue
                    clipped=(x>0 and l<=2) or (y>0 and t<=2) or (x2<w and r>=x2-x-2) or (y2<h and b>=y2-y-2)
                    proposals.append({"box":[x+l,y+t,x+r,y+b],"score":score,"category":int(cat),
                                      "model":key,"view":view,"crop_edge":clipped})
                output["rows"].append({"video":vid,"frame":frame,"model":key,"view":view,"ms":elapsed,
                                       "sizes":[x,y,x2,y2],"proposals":proposals})
        write(target_path,output)
        print(cohort,key,len(output["rows"]),flush=True)
        del detector
    output["stage"]="complete"
    write(target_path,output)


def dedup(candidates, threshold, first=()):
    accepted=list(first)
    for p in candidates:
        if all(measure_overlap(p["box"],q["box"])[0]<threshold for q in accepted):
            accepted.append(p)
    return accepted


def filtered(rows, views, minimum):
    return [p for r in rows if r["view"] in views for p in r["proposals"]
              if p["score"]>=minimum and not p["crop_edge"]]


def mixes(inference, cfg, *, crop_threshold=None):
    from itertools import zip_longest

    min_score=cfg["score_threshold"]
    dedup_iou=cfg["dedup_iou"]
    raw=filtered(inference,{"whole"},min_score)
    base=rank_candidates({m:[p for p in raw if p["model"]==m] for m in cfg["models"]},mode="confidence")
    full=dedup(sorted(raw,key=lambda r:r["score"],reverse=True),dedup_iou,first=base)
    variants={"whole":(full,base[:3],0,base[:4])}
    for variant, views in (("whole_center",{"center"}),
                           ("whole_corners",{f"corner_{i}" for i in range(1,5)}),
                           ("whole_all",{"center",*(f"corner_{i}" for i in range(1,5))})):
        crop=filtered(inference,views,min_score if crop_threshold is None else crop_threshold)
        pools=[[p for p in sorted(crop,key=lambda r:r["score"],reverse=True) if p["model"]==m]
                for m in cfg["models"]]
        alternating=(p for pair in zip_longest(*pools) for p in pair if p is not None)
        merged=dedup(alternating,dedup_iou,first=full)
        added=merged[len(full):]
        # Only substitute a genuinely new proposal. Do not displace the first two.
        chosen=base[:2]+added[:max(0,3-len(base[:2]))] if added else base[:3]
        extra_budget=base[:3]+added[:1] if added else base[:4]
        variants[variant]=(merged,chosen,len(added),extra_budget)
    return variants


def scores(cohort):
    cfg=read(CONFIG)
    files,videos,truth=load_truth(cohort)
    path=HERE/f"{cohort}_crop_predictions.json"
    predicted=read(path)
    assert predicted["stage"]=="complete" and predicted["config_sha256"]==sha(CONFIG)
    assert predicted["source_truth_sha256"]=={p.name:sha(p) for p in files}
    by_frame={}
    for r in predicted["rows"]:
        by_frame.setdefault((r["video"],r["frame"]),[]).append(r)
    assert set(by_frame)=={(r["video"],r["frame"]) for r in truth}
    details, negatives, loads, coverage = [], [], [], []
    native_union, sensitivity = [], []
    for r in truth:
        key=r["video"],r["frame"]
        cam=videos[key[0]]["camera"]
        size=videos[key[0]]["native_wh"]
        views={v for v,_ in tiles(*size)}
        bundle=by_frame[key]
        assert len(bundle)==len(views)*len(cfg["models"])
        assert {(q["model"],q["view"]) for q in bundle}=={(m,v) for m in cfg["models"] for v in views}
        known=[p for p in r["targets"] if p["state"] in KNOWN]
        whole_raw=filtered(bundle,{"whole"},cfg["score_threshold"])
        raw_matches=assign(known,whole_raw)
        exploratory = mixes(bundle,{**cfg,"score_threshold":cfg["confidence_floor"]})
        crop_only = mixes(bundle,cfg,crop_threshold=cfg["confidence_floor"])
        for alt, pool in (("whole",exploratory["whole"][0]),("whole_all",exploratory["whole_all"][0]),
                          ("crop_floor_only",crop_only["whole_all"][0])):
            found=assign(known,pool)
            sensitivity.append({"video":r["video"],"frame":r["frame"],"camera":cam,"arm":alt,
                                "n":len(known),"matches":sum(v is not None for v in found.values()),
                                "held_matches":sum(t["state"]=="held" and found[t["id"]] is not None for t in known),
                                "proposals":len(pool),"negative_hits":sum(
                                    any(measure_overlap(p["box"],obj["box"])[0]>=.50 for p in pool) for obj in r["distractors"])})
        for label in known:
            native_union.append({"video":r["video"],"frame":r["frame"],"target_id":label["id"],"state":label["state"],
                                 "camera":cam,"matched":raw_matches[label["id"]] is not None})
            best={}
            for model in cfg["models"]:
                for q in bundle:
                    if q["model"] != model:
                        continue
                    key_view=f"{model}/{q['view']}"
                    eligible=[p for p in q["proposals"] if p["score"]>=cfg["score_threshold"]]
                    best[key_view]={
                        "best_before_crop_edge":max((measure_overlap(p["box"],label["box"])[0] for p in eligible),default=0.),
                        "best_after_crop_edge":max((measure_overlap(p["box"],label["box"])[0]
                                                   for p in eligible if not p["crop_edge"]),default=0.),
                        "best_after_crop_edge_at_cache_floor":max((measure_overlap(p["box"],label["box"])[0]
                                                   for p in q["proposals"] if not p["crop_edge"]),default=0.)}
            coverage.append({"video":r["video"],"frame":r["frame"],"target_id":label["id"],"camera":cam,
                             "state":label["state"],"by_view":best})
        for arm,(unlimited,budgeted,added,extra_budget) in mixes(bundle,cfg).items():
            coordinates = {tuple(q["box"]) for q in unlimited}
            assert all(tuple(q["box"]) in coordinates for q in (*budgeted,*extra_budget))
            all_views = {
                "whole":{"whole"}, "whole_center":{"whole","center"},
                "whole_corners":views-{"center"}, "whole_all":views,
            }[arm]
            now=[q for q in bundle if q["view"] in all_views]
            loads.append({"video":key[0],"frame":key[1],"camera":cam,"arm":arm,"any_count":len(unlimited),
                          "budget_count":len(budgeted),"budget4_count":len(extra_budget),
                          "new_proposals":added,"calls":len(now),"compute_ms":sum(q["ms"] for q in now)})
            for cap, proposals in (("unlimited",unlimited),("fixed3",budgeted),("budget4_diagnostic",extra_budget)):
                found=assign(known,proposals)
                for t in known:
                    candidate=found[t["id"]]
                    details.append({"video":key[0],"frame":key[1],"target_id":t["id"],"camera":cam,"state":t["state"],
                        "arm":arm,"budget":cap,"matched":candidate is not None,"annotation_box":t["box"],"proposal":candidate,
                        "visible_area_fraction":((t["box"][2]-t["box"][0])*(t["box"][3]-t["box"][1]))/(size[0]*size[1])})
                for t in r["distractors"]:
                    overlap=max((measure_overlap(p["box"],t["box"])[0] for p in proposals),default=0.)
                    negatives.append({"video":key[0],"frame":key[1],"target_id":t["id"],"camera":cam,
                                      "kind":t["kind"],"arm":arm,"budget":cap,"hit":overlap>=.50,"best_iou":overlap})
    summary={}
    for scope in ("all","fixed","moving"):
        summary[scope]={}
        for arm in ARMS:
            times=[r for r in loads if r["arm"]==arm and scope in {"all",r["camera"]}]
            summary[scope][arm]={}
            for budget in ("unlimited","fixed3","budget4_diagnostic"):
                group=[r for r in details if r["arm"]==arm and r["budget"]==budget and scope in {"all",r["camera"]}]
                neg=[r for r in negatives if r["arm"]==arm and r["budget"]==budget and scope in {"all",r["camera"]}]
                baseline={(r["video"],r["frame"],r["target_id"]):r["matched"] for r in details
                          if r["arm"]=="whole" and r["budget"]==budget}
                gains=[r for r in group if r["matched"] and not baseline[r["video"],r["frame"],r["target_id"]]]
                losses=[r for r in group if not r["matched"] and baseline[r["video"],r["frame"],r["target_id"]]]
                key=lambda r:(r["video"],r["frame"],r["target_id"])
                selected={"unlimited":"any_count","fixed3":"budget_count","budget4_diagnostic":"budget4_count"}[budget]
                summary[scope][arm][budget]={
                    "known":len(group),"hits":sum(r["matched"] for r in group),
                    "held":sum(r["state"]=="held" for r in group),"held_hits":sum(r["matched"] and r["state"]=="held" for r in group),
                    "distractors":len(neg),"distractor_hits":sum(r["hit"] for r in neg),"candidates":sum(r[selected] for r in times),
                    "gains":list(map(key,gains)),"losses":list(map(key,losses)),
                    "detector_calls":sum(r["calls"] for r in times),"median_detector_ms":median(r["compute_ms"] for r in times) if times else None}
    output={"raw_sha256":sha(path),"scope":cohort,"summary":summary,
            "targets":details,"distractors":negatives,"per_frame_load":loads,"per_target_best_view_diagnostic":coverage,
            "pre_dedup_whole_reference":native_union,
            "posthoc_at_cache_floor":{"threshold":cfg["confidence_floor"],"frames":sensitivity,
                "summary":{arm:{k:sum(r[k] for r in sensitivity if r["arm"]==arm)
                                for k in ("n","matches","held_matches","proposals","negative_hits")}
                           for arm in ("whole","whole_all","crop_floor_only")}}}
    write(HERE/f"{cohort}_crop_scores.json",output)
    for arm,s in summary["all"].items():
        print(cohort,arm,[(b,x["hits"],x["known"],x["held_hits"],x["distractor_hits"],x["candidates"],
                  round(x["median_detector_ms"],2)) for b,x in s.items()])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("predict","score","all"))
    parser.add_argument("cohort",choices=("development","transfer"))
    args=parser.parse_args()
    if args.phase in {"predict","all"}:
        predict(args.cohort)
    if args.phase in {"score","all"}:
        scores(args.cohort)
