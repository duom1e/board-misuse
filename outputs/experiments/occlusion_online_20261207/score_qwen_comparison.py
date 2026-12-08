"""Score sampled board localization against traceable event labels and measure latency."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent
PREV = OUT.parent / "occlusion_exit_20261206"
PRIOR_RULE = OUT.parent / "occlusion_rules_20261206"

MAPPING = {
    "green_pan": "mobile_pan",
    "wood_hold_cut": "mobile_hard_cut",
    "fish_return_review": "mobile_pan_return",
    "white_return": "mobile_white_return",
    "real_steel_occluder_review": "steel_bowl",
}
NEGATIVE = {"out_of_view", "absent_after_cut", "absent_after_dissolve"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def area(box):
    return max(0, box[2]-box[0]) * max(0, box[3]-box[1])


def iou(a,b):
    inter = area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return inter/(area(a)+area(b)-inter)


def load_labels():
    cases = {}
    primary = PREV / "annotations/exit_windows_labels.json"
    white = PREV / "annotations/white_reentry_labels.json"
    steel_file = PREV / "transfer/steel_bowl_board_presence.json"
    wood_path = PRIOR_RULE / "labels/first_person_board_labels.json"
    for p in (primary,white):
        for case in read(p)["cases"]:
            cases[case["id"]] = case
    steel = read(steel_file)
    cases["steel_bowl"] = steel
    labels = read(wood_path)["labels"]
    wood = cases["mobile_hard_cut"]
    old_frames = {r["frame"]:r for r in wood["labels"]}
    for row in labels:
        if row["state"] == "present":
            old_frames.setdefault(row["frame"],row)
    wood["labels"] = sorted(old_frames.values(),key=lambda r:r["frame"])
    return cases, (primary,white,steel_file,wood_path)


def score(rows, labels):
    data = []
    for row in rows:
        case = labels[MAPPING[row["case"]]]
        w,h=case["width"],case["height"]
        f=row["frame"]
        known = next((r for r in case["labels"] if r["frame"]==f),None)
        if known is None:
            continue
        state = known["state"]
        group = state
        if row["case"] in ("fish_return_review","white_return") and state=="present":
            b=case["boundary"]
            group = "after_reentry" if f>=b["first_certain_reentry"] else "before_exit"
        if row["case"]=="real_steel_occluder_review":
            group=known["condition"]
        ref = known.get("visible_bounding_box_xyxy")
        boxes = row.get("boards", [])
        geometry = []
        for box in boxes:
            fraction=area(box)/(w*h)
            short=min(box[2]-box[0],box[3]-box[1])/min(w,h)
            geometry.append(dict(box=box,area=fraction,short_side=short,iou=iou(box,ref) if ref else None))
        data.append(dict(case=row["case"],frame=f,state=state,group=group,reference=ref,
            inference_s=row["elapsed_s"], parse_ok="parse_error" not in row,
            boxes=geometry, raw_board=bool(boxes),
            size_filtered=any(b["area"]<.6 for b in geometry),
            short_side_filtered=any(b["short_side"]<.85 for b in geometry),
            size_iou50=any(b["area"]<.6 and (b["iou"] or 0)>=.5 for b in geometry),
            short_side_iou50=any(b["short_side"]<.85 and (b["iou"] or 0)>=.5 for b in geometry)))
    return data


def summarize(rows):
    positives = [r for r in rows if r["state"]=="present"]
    negatives = [r for r in rows if r["state"] in NEGATIVE]
    guesses = [r["inference_s"] for r in rows]
    geometry = [r for r in positives if r["reference"]]
    return {
        "sampling_count": len(rows), "valid_json": sum(r["parse_ok"] for r in rows),
        "p50_seconds": median(guesses), "p90_seconds": sorted(guesses)[math.ceil(.9*len(guesses))-1],
        "within_1s":sum(x<=1 for x in guesses), "within_2s":sum(x<=2 for x in guesses),
        "positive_n":len(positives), "negative_n":len(negatives), "positive_precise_reference_n":len(geometry),
        "positive_raw_board":sum(r["raw_board"] for r in positives),
        "negative_raw_board":sum(r["raw_board"] for r in negatives),
        "negative_size_filtered":sum(r["size_filtered"] for r in negatives),
        "negative_short_side_filtered":sum(r["short_side_filtered"] for r in negatives),
        "positive_usable_by_area":sum(r["size_iou50"] for r in geometry),
        "positive_usable_by_short_side":sum(r["short_side_iou50"] for r in geometry)
    }


def main():
    labels, label_files = load_labels()
    protocol=OUT/"compact_protocol.json"
    small=OUT/"qwen_2b_comparison.json"
    small_run=read(small)
    assert small_run["stage"]=="complete" and small_run["protocol_sha256"]==sha(protocol)
    for name,val in small_run["manifest_sha256"].items():
        assert sha(PREV/name)==val
    inputs = {path.name:sha(path) for path in (protocol, small, *label_files)}
    a = read(protocol)["cases"]
    h = {(k,f) for k,v in a.items() for f in v}
    original_names=("qwen_exit_predictions.json","supplement_qwen_predictions.json","white_return_qwen.json")
    previous_rows=[]
    previous_all=[]
    for source in original_names:
        path=PREV/source
        inputs[source]=sha(path)
        d=read(path)
        assert d["stage"]=="complete"
        for r in d["rows"]:
            row = {**r,"boards":r.get("pixel_boxes",{}).get("boards",[])}
            previous_all.append(row)
            if (row["case"],row["frame"]) in h:
                previous_rows.append(row)
    assert len(previous_rows)==len(h)
    groups={"4b_full_same_sample":previous_rows,"4b_full_all_archived_keyframes":previous_all}
    for mode in read(protocol)["modes"]:
        group=[r for r in small_run["rows"] if r["mode"]==mode]
        assert len(group)==len(h) and {(r["case"],r["frame"]) for r in group}==h
        groups["2b_"+mode]=group
    compact_4b = OUT/"qwen_4b_comparison.json"
    if compact_4b.exists():
        b=read(compact_4b)
        assert b["stage"]=="complete" and b["protocol_sha256"]==sha(protocol)
        for mode in {r["mode"] for r in b["rows"]}:
            group=[r for r in b["rows"] if r["mode"]==mode]
            assert len(group)==len(h) and {(r["case"],r["frame"]) for r in group}==h
            groups["4b_"+mode+"_rerun"]=group
        inputs[compact_4b.name]=sha(compact_4b)
    measurements={}
    for method, rows in groups.items():
        result=score(rows,labels)
        totals=summarize(result)
        all_times=[r["elapsed_s"] for r in rows]
        totals["raw_timing_count"]=len(all_times)
        totals["raw_p50_seconds"]=median(all_times)
        totals["raw_p90_seconds"]=sorted(all_times)[math.ceil(.9*len(all_times))-1]
        totals["raw_within_1s"]=sum(x<=1 for x in all_times)
        totals["raw_within_2s"]=sum(x<=2 for x in all_times)
        buckets={}
        for r in result:
            buckets.setdefault(r["case"]+"/"+r["group"],[]).append(r)
        measurements[method]={"total":totals,"by_case_and_state":{k:summarize(v) for k,v in buckets.items()},"rows":result,
            "rows_without_5hz_labels":[(r["case"],r["frame"]) for r in rows if not any(s["case"]==r["case"] and s["frame"]==r["frame"] for s in result)]}
        print(method,totals)
    out={"input_hashes":inputs,"performance_and_geometry":measurements,
        "note":"Prompt variants and checkpoints were tested on existing development clips. Geometry matches the visible primary instance only. Empty outputs and parse errors are separated. Offline runtime measurements exclude model load."}
    (OUT/"qwen_comparison_scores.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
