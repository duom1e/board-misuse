"""Score native-frame localization, distractor probes and real async timing."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from statistics import median
import sys

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = HERE.parent
sys.path.insert(0,str(EXP/"occlusion_transition_20261209"))
from run_transition import KNOWN, overlap, read, sha, write

REF = EXP/"occlusion_recheck_20261209/recheck_manifest.json"
TRACK = EXP/"occlusion_foodtrack_20261209/tracking_inputs.json"
PROTOCOL = HERE/"protocol.json"


def hits(boxes, reference):
    return max((overlap(b,reference)[0] for b in boxes),default=0.)


def percentile(values,q):
    values = sorted(values)
    index = (len(values)-1)*q
    lo, hi = int(index), min(len(values)-1,int(index)+1)
    return values[lo]+(values[hi]-values[lo])*(index-lo)


def capture_control(control,source):
    cap = cv2.VideoCapture(str(ROOT/source["project_relative_path"]))
    frame = control["frame"]
    try:
        assert cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
        ok,img = cap.read()
        assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==frame+1
        assert hashlib.sha256(img.tobytes()).hexdigest()==control["decoded_bgr_sha256"]
    finally:
        cap.release()


def evaluate_light(manifest, light, controls):
    rows = {(r["window"],r["frame"],r["model"],int(r["imgsz"])):r for r in light["rows"]}
    assert len(rows)==len(light["rows"])
    configs = sorted({(r["model"],int(r["imgsz"])) for r in light["rows"]})
    detail, negatives, table = [], [], []
    source_by_id = read(TRACK)["sources"]
    for control in controls:
        capture_control(control,source_by_id[control["video"]])
    cfg = read(PROTOCOL)
    for model,size in configs:
        related = [r for r in light["rows"] if r["model"]==model and int(r["imgsz"])==size]
        timings = [1000*r["inference_s"] for r in related]
        def select(win,frame,conf):
            return [b for b in rows[win,frame,model,size]["boxes"] if b["score"] >= conf]
        for conf in cfg["detector"]["comparison_thresholds"]:
            arm, neg = [], []
            for win in manifest["windows"]:
                for a in win["anchors"]:
                    boxes = select(win["id"],a["frame"],conf)
                    usable = a["state"] in KNOWN and a.get("food_box") is not None
                    reference = a.get("food_box")
                    if not usable:
                        continue
                    good = hits([b["xyxy"] for b in boxes],reference)
                    strongest = max(boxes,key=lambda b:b["score"]) if boxes else None
                    top = hits([strongest["xyxy"]] if strongest else [],reference)
                    arm.append({"window":win["id"],"camera":win["camera"],"video":win["video"],
                                "frame":a["frame"],"state":a["state"],"model":model,"imgsz":size,"conf":conf,
                                "proposal_count":len(boxes),"best_iou":good,"top_iou":top,
                                "matched":good>=.5,"top_matched":top>=.5,
                                "top_box":strongest["xyxy"] if strongest else None})
                for c in win["controls"]:
                    if c["kind"] == "occluded_unknown":
                        continue
                    boxes = select(win["id"],c["frame"],conf)
                    old = c.get("control_seed",{}).get("food_box")
                    neg.append({"kind":"prior_identity_region","window":win["id"],"camera":win["camera"],
                                "frame":c["frame"],"control_kind":c["kind"],"model":model,"imgsz":size,
                                "conf":conf,"n_boxes":len(boxes),"max_iou":hits([b["xyxy"] for b in boxes],old) if old else None})
            for c in controls:
                key = (c["window"],c["frame"],model,size)
                if key not in rows:
                    continue
                boxes = select(c["window"],c["frame"],conf)
                for obj in c["observations"]:
                    if obj.get("use_for_distractor",True) is False or obj.get("label","").startswith("identity"):
                        continue
                    iou = hits([b["xyxy"] for b in boxes],obj["box"])
                    neg.append({"kind":"annotated_distractor","window":c["window"],"frame":c["frame"],
                                "label":obj["label"],"model":model,"imgsz":size,"conf":conf,
                                "n_boxes":len(boxes),"max_iou":iou})
            light_neg = [r for r in neg if r["kind"]=="annotated_distractor"]
            region_neg = [r for r in neg if r["kind"]=="prior_identity_region"]
            def counts(sub):
                return {"n":len(sub),"matched":sum(r["matched"] for r in sub),
                        "top_matched":sum(r["top_matched"] for r in sub)}
            table.append({"model":model,"imgsz":size,"conf":conf,"known":counts(arm),
                          "by_camera":{camera:counts([r for r in arm if r["camera"]==camera]) for camera in ("fixed","moving")},
                          "by_state":{state:counts([r for r in arm if r["state"]==state]) for state in sorted(KNOWN)},
                          "anchor_proposals":sum(r["proposal_count"] for r in arm),
                          "distractor_n":len(light_neg),"distractors_hit":sum((r["max_iou"] or 0.)>=.5 for r in light_neg),
                          "prior_region_n":len(region_neg),
                          "prior_region_overlap":sum((r["max_iou"] or 0.)>=.5 for r in region_neg),
                          "inference_median_ms":median(timings),"inference_p95_ms":percentile(timings,.95)})
            detail.extend(arm)
            negatives.extend(neg)
    return {"configurations":table,"anchors":detail,"controls":negatives}


def evaluate_live(manifest, only, hybrid):
    by_id = {w["id"]:w for w in manifest["windows"]}
    solo = {w["id"]:w for w in only["windows"]}
    targets = {win_id:{a["frame"]:a for a in w["anchors"] if a["state"] in KNOWN} for win_id,w in by_id.items()}
    disagree, review_rows, frame_rows = [], [], []
    for w in hybrid["windows"]:
        win_id = w["id"]
        raw = by_id[win_id]
        camera = raw["camera"]
        for s,c in zip(solo[win_id]["rows"],w["rows"],strict=True):
            assert s["frame"]==c["frame"]
            if s["proposals"] != c["proposals"]:
                disagree.append({"window":win_id,"frame":s["frame"],"solo":s["proposals"],"concurrent":c["proposals"]})
            for mode, row in (("solo",s),("concurrent",c)):
                frame_rows.append({"window":win_id,"camera":camera,"mode":mode,**row,
                                   "capture_to_completion_ms":1000*(row["done_s"]-row["scheduled_source_s"])})
        negatives = {r["frame"]:r for r in raw["controls"]}
        grid_times = [r["scheduled_source_s"] for r in w["rows"]]
        for job in w["completed"]:
            truth = targets[win_id].get(job["frame"])
            ref = truth.get("food_box") if truth else None
            match = hits([job["box"]],ref)>=.5 if ref else None
            correct = job["answer"]==truth["state"] if match else None
            review_rows.append({"window":win_id,"camera":camera,**job,
                                "matched_target_at_source":match,"state_correct_at_source":correct,
                                "source_known_state":truth.get("state") if truth else None,
                                "source_still_current_at_reply":not any(job["scheduled_source_s"]<t<=job["finished_s"]
                                                                       for t in grid_times),
                                "source_control":negatives.get(job["frame"],{}).get("kind")})
    frame_stats, review_stats = {}, {}
    for c0 in ("all","fixed","moving"):
        frame_stats[c0] = {}
        for mode in ("solo","concurrent"):
            values = [r for r in frame_rows if r["mode"]==mode and (c0=="all" or c0==r["camera"])]
            limits = [r["capture_to_completion_ms"] for r in values]
            runtime = [r["yolo_ms"] for r in values]
            frame_stats[c0][mode] = {"frames":len(values),"within_200ms":sum(v<=200 for v in limits),
                                    "median_source_to_proposal_ms":median(limits),"p95_source_to_proposal_ms":percentile(limits,.95),
                                    "max_source_to_proposal_ms":max(limits),"median_yolo_ms":median(runtime)}
        review = [r for r in review_rows if c0=="all" or c0==r["camera"]]
        completed = [r for r in review if r["availability"]=="source_review_available"]
        visits = [w for w in hybrid["windows"] if c0=="all" or c0==w["camera"]]
        review_stats[c0] = {"submitted":sum(w["submitted"] for w in visits),
                            "discarded_reasons":dict(Counter(r["reason"] for w in visits for r in w["discarded"])),
                            "completed":len(review),"availability":dict(Counter(r["availability"] for r in review)),
                            "crossed_cuts_including_window_end":sum(r["crossed_cut"] for r in review),
                            "review_median_ms":median(r["runtime_ms"] for r in review) if review else None,
                            "source_age_median_ms":1000*median(r["arrival_age_s"] for r in review) if review else None,
                            "scored_completed_targets":sum(r["matched_target_at_source"] is not None for r in review),
                            "matched_completed_targets":sum(r["matched_target_at_source"] is True for r in review),
                            "scored_available_targets":sum(r["matched_target_at_source"] is not None for r in completed),
                            "completed_targets_correct":sum(r["state_correct_at_source"] is True for r in review),
                            "available_targets_correct":sum(r["state_correct_at_source"] is True for r in completed),
                            "available_while_source_is_current":sum(r["source_still_current_at_reply"] for r in completed)}
        assert review_stats[c0]["submitted"]==len(review)+sum(review_stats[c0]["discarded_reasons"].values())
    return {"current_frame_stats":frame_stats,"review_stats":review_stats,"box_differences":disagree,
            "reviews":review_rows}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--controls",type=Path)
    args = cli.parse_args()
    m = read(REF)
    c = read(args.controls)["controls"] if args.controls else []
    light, only, hybrid = [read(HERE/name) for name in ("light_proposals.json","live_solo.json","live_concurrent.json")]
    assert light["stage"]=="complete" and light["manifest_sha256"]==sha(REF) and light["sources_sha256"]==sha(TRACK)
    for run in (only,hybrid):
        assert run["stage"]=="complete" and run["reference_sha256"]==sha(REF) and run["protocol_sha256"]==sha(PROTOCOL)
    assert only["foodseg_weights_sha256"]==hybrid["foodseg_weights_sha256"]
    pairs = defaultdict(list)
    for w in m["windows"]:
        grid = {r["frame"] for r in w["grid"]}
        for a in w["anchors"]:
            if a["state"] in KNOWN:
                pairs[a["state"]].append(a["frame"] in grid)
    assert only["windows"] and hybrid["windows"]
    result = {"reference_sha256":sha(REF),"protocol_sha256":sha(PROTOCOL),
              "controls_sha256":sha(args.controls) if args.controls else None,
              "raw_sha256":{n:sha(HERE/n) for n in ("light_proposals.json","live_solo.json","live_concurrent.json")},
              "grid_reference_coverage":{s:{"known":len(v),"on_grid":sum(v)} for s,v in pairs.items()},
              "lightweight":evaluate_light(m,light,c),"live":evaluate_live(m,only,hybrid)}
    write(HERE/"fast_async_scores.json",result)
    print("Grid reference coverage",result["grid_reference_coverage"])
    for r in result["lightweight"]["configurations"]:
        print(r["model"],r["imgsz"],r["conf"],r["known"],r["by_state"]["held"],
              "distractor",r["distractors_hit"],r["distractor_n"],"ms",round(r["inference_median_ms"],2))
    print("Wall clock",result["live"]["current_frame_stats"]["all"])
    print("Asynchronous",result["live"]["review_stats"])


if __name__=="__main__":
    main()
