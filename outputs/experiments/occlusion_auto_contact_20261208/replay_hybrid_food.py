"""Post-hoc hybrid replay using model outputs to select boxes, with manual ROI scoring."""
from collections import defaultdict

from run_food_detectors import OUT, PRIOR, ROOT, read, sha, write
from score_automatic_contact import categorize, locate, match, overlap, reduce, usable

DEDUP_IOU = .50


def merge(original, additions):
    combined = list(original)
    for b in sorted(additions, key=lambda item: item["score"], reverse=True):
        if all(overlap(b["box"], c["box"])[0] < DEDUP_IOU for c in combined):
            combined.append(b)
    return combined


def evaluate(detections, targets, regions, dimensions, eligible, metric):
    rows = []
    load = {"frames": len(detections), "raw_box_count": 0, "board_candidate_count": 0,
            "container_candidate_count": 0, "uncertain_count": 0,
            "unmatched_box_count_without_exhaustive_truth": 0}
    for key, boxes in detections.items():
        truth = targets[key]
        width, height = dimensions[key[0]]
        r = regions[key]
        boards = [b for b in r["boards"] if usable(b, width, height)]
        containers = r["containers"]
        kept = []
        locs = []
        for box in boxes:
            region = locate(box["box"], boards, containers)
            if eligible and box["engine"] == "foodseg" and region["location"] == "uncertain":
                continue
            kept.append(box)
            locs.append(region)
        assignment = match(truth, kept, metric)
        load["raw_box_count"] += len(kept)
        load["unmatched_box_count_without_exhaustive_truth"] += len(kept)-sum(m is not None for m in assignment)
        for location in locs:
            load[location["location"]+"_count"] += 1
        for label, m in zip(truth, assignment):
            food = kept[m[0]] if m is not None else None
            chosen = locs[m[0]] if m is not None else {"location": "missing"}
            rows.append({"ids": [key[0], key[1], label["label_id"]], "relation": label["relation"],
                "prediction": food, "roi_iou": None if m is None else m[1],
                "arms": {"with_board_and_containers": {**chosen, "outcome": categorize(label["relation"], chosen["location"])}}})
    return {"workload": load, "scores": reduce(rows, "with_board_and_containers"), "rows": rows}


def main():
    food_file = OUT/"automatic_food_predictions.json"
    labels_file = PRIOR/"contact/source_contact_truth.json"
    qwen_file = PRIOR/"contact_qwen_predictions.json"
    registry = read(food_file)
    label_data = read(labels_file)
    qwen = read(qwen_file)
    assert registry["labels_sha256"] == sha(labels_file)
    assert registry["stage"] == qwen["stage"] == "complete"
    dimensions = {s: item["native_wh"] for s, item in label_data["sources"].items()}
    items = defaultdict(list)
    for row in label_data["labels"]:
        if row["relation"] != "no_target":
            items[row["source_id"], row["source_frame"]].append(row)
    regions = {(r["case"], r["frame"]): r["pixel_boxes"] for r in qwen["rows"]}
    seg = {(r["source_id"], r["frame"]):r["boxes"] for r in registry["detectors"]["foodseg"]["rows"] if r["size"] == 960}
    q_boxes = {t: [{"engine":"qwen","score":1.0,"box":b} for b in p["food"]] for t,p in regions.items()}
    y_boxes = {t: [{**b,"engine":"foodseg"} for b in seg[t] if b["score"] >= .05] for t in items}
    combination = {t: merge(q_boxes[t], y_boxes[t]) for t in items}
    policies = {"qwen_only":(q_boxes,False), "foodseg_low_only":(y_boxes,False),
                "merged_qwen_low_yolo":(combination,False),
                "merged_keep_yolo_with_region":(combination,True)}
    metrics={}
    for m in ("strict_iou","grouped_roi"):
        metrics[m]={}
        for name,(pred,require_region) in policies.items():
            report=evaluate(pred,items,regions,dimensions,require_region,m)
            metrics[m][name]=report
            print(m,name,report["scores"]["board_in_view"],report["scores"]["unknown"],report["workload"],flush=True)
    write(OUT/"hybrid_food_replay.json", {
        "provenance_sha256":{p.name:sha(p) for p in (
            food_file,labels_file,qwen_file,ROOT/"outputs/food_region_gate.py")},
        "note":"Post-hoc exploratory comparison; a workload count, not a false-positive estimate. Automatic boxes are selected with model information only, shared human target boxes enter during scoring. No deployment threshold change.",
        "dedup_iou":DEDUP_IOU,"rules":"Qwen boxes retained. FoodSeg at 960 and .05 is admitted unless overlapping an already retained box at IoU >= .50. The optional additional gate keeps YOLO boxes if locate gives board or container.",
        "results":metrics})


if __name__=="__main__": main()
