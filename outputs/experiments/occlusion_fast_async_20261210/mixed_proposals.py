"""Frozen rank-only capacity comparison for two lightweight candidate streams."""
from itertools import zip_longest
from pathlib import Path

from light_proposals import HERE, KNOWN, MANIFEST, PREDICTIONS, digest, iou, load, write

THRESHOLD = .05
PER_MODEL_LIMIT = 3
ARMS = (("foodseg", 640), ("vegetable", 960))


def mix(names, detections, dedup_iou):
    interleaved = [box for row in zip_longest(*(detections[name] for name in names))
                   for box in row if box is not None]
    retained = []
    for box in interleaved:
        if dedup_iou is None or all(iou(box["xyxy"], earlier["xyxy"]) < dedup_iou for earlier in retained):
            retained.append(box)
    return retained


def run():
    manifest = load(MANIFEST)
    predictions = load(PREDICTIONS)
    assert predictions["manifest_sha256"] == digest(MANIFEST)
    assert predictions["stage"] == "complete"
    lookup = {}
    for source in predictions["rows"]:
        arm = source["model"],source["imgsz"]
        if arm not in ARMS:
            continue
        proposals = sorted((b for b in source["boxes"] if b["score"]>=THRESHOLD),
                           key=lambda b:b["score"],reverse=True)[:PER_MODEL_LIMIT]
        lookup.setdefault((source["window"], source["frame"]),{})[arm] = [
            {**p,"model":arm[0],"imgsz":arm[1],"within_model_rank":rank}
            for rank,p in enumerate(proposals,start=1)]
    policies = {"foodseg_first_no_dedup":(ARMS,None), "foodseg_first_dedup":(ARMS,.50),
                "vegetable_first_dedup":(ARMS[::-1],.50)}
    summaries, all_rows = {}, []
    for name,(arms,dedup) in policies.items():
        grid_counts = {cap: [] for cap in (1,3,6)}
        eligible = []
        negatives = []
        for w in manifest["windows"]:
            labels = {r["frame"]:r for r in [*w["anchors"],*w["controls"]]}
            grid = {r["frame"] for r in w["grid"]}
            all_frames = grid | labels.keys()
            for f in sorted(all_frames):
                pooled = mix(arms,lookup[(w["id"],f)],dedup)
                if f in grid:
                    for cap in grid_counts:
                        grid_counts[cap].append(len(pooled[:cap]))
                ref = labels.get(f)
                if not ref:
                    continue
                state = ref.get("state")
                control = ref.get("kind")
                roi = ref.get("food_box") or ref.get("control_seed",{}).get("food_box")
                best = next((idx for idx,b in enumerate(pooled,start=1)
                             if roi and iou(b["xyxy"],roi)>=.5),None)
                row = {"policy":name,"window":w["id"],"video":w["video"],"camera":w["camera"],"frame":f,
                       "state":state,"control":control,"first_iou50_rank":best,"queue":pooled}
                all_rows.append(row)
                if state in KNOWN:
                    eligible.append(row)
                elif control and control!="occluded_unknown":
                    negatives.append(row)
        windows = {r["id"] for r in manifest["windows"]}
        cohorts = ["all","fixed","moving","held",*sorted(windows)]
        summaries[name] = {}
        for cap in grid_counts:
            groups = {}
            for cohort in cohorts:
                candidates = [r for r in eligible if cohort in {"all",r["camera"],r["state"],r["window"]}]
                groups[cohort] = {"n":len(candidates),"hits":sum(0<(r["first_iou50_rank"] or 0)<=cap for r in candidates)}
            summaries[name][str(cap)] = {"anchor_iou50":groups,"grid_frames":len(grid_counts[cap]),
                "grid_queued_boxes":sum(grid_counts[cap]),"negatives":len(negatives),
                "negatives_with_any_queued_proposal":sum(bool(r["queue"]) for r in negatives),
                "negatives_with_candidate_in_old_region":sum(0<(r["first_iou50_rank"] or 0)<=cap for r in negatives)}
    result = {"scope":"Each arm sorts its own scores. Queue alternates model priority and keeps at most three from each. Ground truth is used only for IoU scoring. Same development windows and no inference or rescheduling. Control overlap points to the old area; batch identity and exhaustive detection errors remain unscored.",
              "manifest_sha256":digest(MANIFEST),"prediction_sha256":digest(PREDICTIONS),
              "script_sha256":digest(Path(__file__)),
              "model_arms":[{"name":m,"imgsz":s} for m,s in ARMS],"conf_floor":THRESHOLD,
              "summary":summaries,"anchor_and_control_rows":all_rows}
    write(HERE/"mixed_proposal_scores.json",result)
    for policy,items in summaries.items():
        for cap,r in items.items():
            print(policy,cap,r["anchor_iou50"]["all"],r["anchor_iou50"]["held"],
                  r["anchor_iou50"]["fixed"],r["anchor_iou50"]["moving"],
                  "queued",r["grid_queued_boxes"],flush=True)


if __name__ == "__main__":
    run()
