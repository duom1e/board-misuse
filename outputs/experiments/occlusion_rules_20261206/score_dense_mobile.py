"""Score localization using a densely labeled moving-camera development window."""
import json
from pathlib import Path

from compare_frozen_weights import digest, iou, read_json, replay


def summarize(by_frame, labels, low_scores, width, height):
    states = {"all": [], "board_entirely_in_frame": [], "edge_truncated": []}
    for item in labels:
        frame = item["frame"]
        gt = item["visible_bounding_box_xyxy"]
        if not gt:
            continue
        tight = [min(gt[0] + 12, gt[2]), min(gt[1] + 12, gt[3]), gt[2] - 12, gt[3] - 12]
        wide = [max(0, gt[0] - 12), max(0, gt[1] - 12), min(width, gt[2] + 12), min(height, gt[3] + 12)]
        current = {}
        available = {method: [box["xyxy"] for box in boxes] for method, boxes in by_frame[frame].items()
                     if isinstance(boxes, list)}
        available.update({method: boxes[frame] for method, boxes in low_scores.items()})
        for method, boxes in available.items():
            scores = [max((iou(b, ref) for b in boxes), default=0.0) for ref in (gt, tight, wide)]
            current[method] = {"present": bool(boxes), "iou": scores[0], "iou_range": [min(scores), max(scores)]}
        row = {"frame": frame, "by_method": current}
        states["all"].append(row)
        group = "edge_truncated" if item["edge_truncation"] else "board_entirely_in_frame"
        states[group].append(row)
    summary = {}
    for state, rows in states.items():
        summary[state] = {}
        for method in rows[0]["by_method"]:
            result = [row["by_method"][method] for row in rows]
            summary[state][method] = {
                "n": len(rows), "presence": sum(r["present"] for r in result),
                "iou50": sum(r["iou"] >= .5 for r in result),
                "min_iou50_over_label_perturbations": sum(r["iou_range"][0] >= .5 for r in result),
                "max_iou50_over_label_perturbations": sum(r["iou_range"][1] >= .5 for r in result),
            }
    return {"summary": summary, "rows": states["all"]}


def main():
    out = Path(__file__).resolve().parent
    label_path = out / "labels" / "first_person_board_labels.json"
    predictor = out / "two_frozen_weights.json"
    low_path = out / "low_confidence_ablation.json"
    prior = out.parent / "occlusion_events_20261205" / "frozen_yolo_replay.json"
    case = "mobile_partial"
    annotations = read_json(label_path)
    source = next(item for item in read_json(prior.with_name("source_anchors.json")) if item["id"] == case)
    assert annotations["source_sha256"] == source["sha256"]
    ablation = read_json(low_path)
    inputs = {"default": read_json(predictor)["default_predictions"][case],
              "candidate": read_json(prior)["cases"][case]}
    scores = {}
    for model, rows in inputs.items():
        values = ablation["admitted_boxes"][model][case]
        low_boxes = {method: {row["frame"]: row["eligible_xyxy"] for row in value}
                     for method, value in values.items()}
        scores[model] = summarize(replay(rows, source), annotations["labels"], low_boxes,
                                  source["width"], source["height"])
    result = {"sha256": {p.name: digest(p) for p in (label_path, predictor, low_path, prior)},
              "note": "Perturbation is +/-12 px tightening or widening of the manual box. Consecutive frame counts on one source.",
              "results": scores}
    (out / "dense_mobile_localization.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for model, results in scores.items():
        print(model, results["summary"]["all"])


if __name__ == "__main__":
    main()
