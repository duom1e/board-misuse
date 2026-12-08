"""Compare board geometry filters using frozen detections and existing frame labels."""
import hashlib
import json
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[2]
EXIT = EXPERIMENTS / "occlusion_exit_20261206"
HERE = Path(__file__).resolve().parent
TESTS = {
    "all_detections": lambda area, short, axes, edges: True,
    "area_lt_60": lambda area, short, axes, edges: area < .60,
    "short_lt_85": lambda area, short, axes, edges: short < .85,
    "both_axes_fill_lt_85": lambda area, short, axes, edges: min(axes) < .85,
    "short_or_two_axes_and_border": lambda area, short, axes, edges: not (short >= .85 and min(axes) >= .80 and edges >= 3),
    "intersection_position": lambda area, short, axes, edges: area < .60 and short < .85,
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def size(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def features(box, w, h):
    bw, bh = box[2] - box[0], box[3] - box[1]
    span = [bw / w, bh / h]
    edge_distances = [box[0]/w, box[1]/h, (w-box[2])/w, (h-box[3])/h]
    return size(box)/(w*h), min(bw,bh)/min(w,h), span, sum(m <= .025 for m in edge_distances)


def overlap(box, truth):
    intersection = [max(box[0], truth[0]), max(box[1], truth[1]), min(box[2], truth[2]), min(box[3], truth[3])]
    return size(intersection) / (size(box) + size(truth) - size(intersection))


def score(frames):
    rows = []
    for frame in frames:
        w, h, truth = frame["width"], frame["height"], frame["reference"]
        admitted = [box for box in frame["boxes"] if size(box)>0]
        area_good = [box for box in admitted if features(box,w,h)[0]<.60]
        is_presence_uncertain = bool(admitted) and all(features(box,w,h)[1]>=.85 for box in admitted)
        decisions = {}
        for method,is_eligible in TESTS.items():
            kept = [b for b in admitted if is_eligible(*features(b,w,h))]
            decisions[method] = {"present":bool(kept), "iou50": (max((overlap(b,truth) for b in kept),default=0)>=.5) if truth else None}
        rows.append({**frame, "decisions": decisions, "usable_when_presence_uncertain": is_presence_uncertain and bool(area_good),
                     "area_eligible_short_rejected_boxes": [b for b in area_good if features(b,w,h)[1]>=.85],
                     "short_rejected_match": bool(truth and any(features(b,w,h)[1]>=.85 and overlap(b,truth)>=.5 for b in admitted)),
                     "reference_has_large_short_side": features(truth,w,h)[1]>=.85 if truth else None})
    states = {}
    for state in sorted({r["state"] for r in rows}):
        group = [r for r in rows if r["state"]==state]
        states[state] = {"n": len(group), "with_geometry": sum(r["reference"] is not None for r in group),
                         "large_short_side_reference": sum(r["reference_has_large_short_side"] is True for r in group),
                         "short_rejected_confirmed_iou_match": [r["name"] for r in group if r["short_rejected_match"]],
                         "inconsistent_reports": [r["name"] for r in group if r["usable_when_presence_uncertain"]]}
        for method in TESTS:
            states[state][method] = {"present":sum(r["decisions"][method]["present"] for r in group),
                                     "iou50":sum(r["decisions"][method]["iou50"] is True for r in group)}
    return {"summary":states, "rows":rows}


def main():
    multi = EXPERIMENTS / "presence_guard_threshold_20261206"
    inputs = {
        "phase1": EXPERIMENTS / "occlusion_phase1_readonly/cached_geometry_eval.json",
        "windows": EXIT / "annotations/exit_windows_labels.json",
        "steel": EXIT / "transfer/steel_bowl_board_presence.json",
        "detectors": EXIT / "frozen_yolo_exit.json",
        "size_area": multi / "threshold_robustness.json",
        "size_short": multi / "shortside_robustness.json",
    }
    phase1 = load(inputs["phase1"])["frames"]
    phase_checked = [dict(name=r["name"], state=r["presence"], height=r["height"], width=r["width"],
                          reference=r["box"], boxes=[b["box"] for b in r["predictions"] if b["score"]>=.25])
                    for r in phase1]
    windows = {r["id"]:r for r in load(inputs["windows"])["cases"]}
    labels = {"green":windows["mobile_pan"],"wood":windows["mobile_hard_cut"],
              "fish":windows["mobile_pan_return"],"steel":load(inputs["steel"])}
    models = {}
    for name,model in load(inputs["detectors"])["models"].items():
        for clip,data in model["clips"].items():
            gt = labels[clip]
            assert data["video_sha256"]==gt["source_sha256"]
            by_frame = {r["frame"]:r for r in gt["labels"]}
            examples = []
            for row in data["rows"]:
                match = by_frame.get(row["frame"])
                if not match or match["state"]=="uncertain":
                    continue
                examples.append(dict(name=row["frame"], state=match.get("condition") or match["state"],
                                     height=data["h"], width=data["w"], reference=match.get("visible_bounding_box_xyxy"),
                                     boxes=[b["xyxy"] for b in row["boxes"] if b["score"]>=.25]))
            models[name+"_"+clip] = score(examples)
    areas = {r["frame"]:r for r in load(inputs["size_area"])["rows"]}
    shorts = {r["frame"]:r for r in load(inputs["size_short"])["rows"]}
    by_threshold = {}
    for metric, threshold in (("area",.60),("short",.85)):
        basis = areas if metric=="area" else shorts
        value_key = "areas" if metric=="area" else "ratios"
        triples = {"yes":{"total":0,"both":0,"coverage_changed":0},"no":{"total":0,"both":0,"coverage_changed":0}}
        for f,row in basis.items():
            state=areas[f]["label"]
            if state not in triples:
                continue
            group=triples[state]
            values=list(row[value_key].values())
            present=[v for v in values if v is not None]
            group["total"]+=1
            group["both"]+=len({v>=threshold for v in present})>1
            group["coverage_changed"]+=0<len(present)<len(values)
        by_threshold[metric]=triples
    result = {"scope":"conf .25, frozen 640px detections, exploratory guard shapes. Shape thresholds have no independent validation. Presence is a report and geometry is accepted IoU with visible reference.",
              "sha256":{name:sha(path) for name,path in inputs.items()},"cross_size_labels":by_threshold,
              "frames":{"phase1_coarse_geometry":score(phase_checked), **models}}
    (HERE/"guard_shape_checks.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(by_threshold)
    for k,v in result["frames"].items():
        print(k, v["summary"])


if __name__ == "__main__":
    main()
