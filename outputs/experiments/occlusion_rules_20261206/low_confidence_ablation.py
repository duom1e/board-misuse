"""Replay a low-confidence ablation on the frozen four-window detections."""
import json
from pathlib import Path

from compare_frozen_weights import area_is_usable, digest, iou, read_json, score

HIGH = 0.25
LOW = 0.05
MIN_SUPPORT_IOU = 0.35


def methods(rows, source):
    current_cutoff, geometry_only, anchor_supported = [], [], []
    strong_anchor, strong_frame = [], None
    for row in rows:
        idx = row["frame"]
        usable = [box for box in row["raw"] if area_is_usable(box, source)]
        strong = [box for box in usable if box["score"] >= HIGH]
        weak = [box for box in usable if LOW <= box["score"] < HIGH]
        if strong:
            strong_anchor, strong_frame = strong, idx
        eligible = strong_frame is not None and idx - strong_frame <= source["fps"]
        supported = []
        if eligible and not strong:
            supported = [
                box for box in weak
                if any(iou(box["xyxy"], anchor["xyxy"]) >= MIN_SUPPORT_IOU for anchor in strong_anchor)
            ]
        # The shared evaluator retains the original confidence except for the explicit
        # admission decision below. Original scores remain in the frozen input files.
        current_cutoff.append({"frame": idx, "raw": strong})
        geometry_only.append({"frame": idx, "raw": [{**box, "score": HIGH} for box in strong + weak]})
        anchor_supported.append({"frame": idx, "raw": [{**box, "score": HIGH} for box in strong + supported]})
    return {"high_area_limited": current_cutoff, "ungated_low_area_limited": geometry_only,
            "low_with_recent_anchor_and_area": anchor_supported}


def main():
    out = Path(__file__).resolve().parent
    old = out.parent / "occlusion_events_20261205"
    prior = old / "frozen_yolo_replay.json"
    supplements = old / "supplemental_replay.json"
    two_weight_file = out / "two_frozen_weights.json"
    baseline = read_json(two_weight_file)
    sources = {source["id"]: source for source in read_json(old / "source_anchors.json")}
    fixed_source = read_json(old / "fixed_partial_source.json")
    sources[fixed_source["id"]] = fixed_source
    labels = read_json(old / "replay_labels.json")
    supplement_labels = read_json(old / "supplemental_review_labels.json")
    cases = {
        "default": baseline["default_predictions"],
        "candidate": {
            **read_json(prior)["cases"],
            "fixed_partial": read_json(supplements)["fixed_partial"]["predictions"],
        },
    }
    outputs = {}
    observed = {}
    for model, windows in cases.items():
        observed[model] = {}
        outputs[model] = {}
        for key, rows in windows.items():
            tested = methods(rows, sources[key])
            observed[model][key] = {}
            outputs[model][key] = {}
            for policy, replay in tested.items():
                result = score({key: replay}, sources, labels, supplement_labels)
                observed[model][key][policy] = result[key]["single"]
                outputs[model][key][policy] = [
                    {"frame": row["frame"], "eligible_xyxy": [box["xyxy"] for box in row["raw"]]} for row in replay
                ]
                # Controlled dropout is only scored by the independent fixed-camera diagnostic.
                observed[model][key][policy].pop("controlled_dropout_old_position_false", None)
    result = {
        "design": "Exploratory after original scores were available. No history-only output. Weak candidates never refresh strong anchor.",
        "low_conf": LOW, "strong_conf": HIGH, "min_iou_with_strong": MIN_SUPPORT_IOU,
        "max_seconds_since_strong": 1.0, "maximum_exclusive_image_area_fraction": .60,
        "replay_sha256": {p.name: digest(p) for p in (prior, supplements, two_weight_file)},
        "metrics": observed, "admitted_boxes": outputs,
    }
    (out / "low_confidence_ablation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
