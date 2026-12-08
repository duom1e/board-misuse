"""Recompute baseline localization and oracle translation limits for one mobile clip."""

import hashlib
import json
from pathlib import Path
from statistics import mean, median


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dimensions(box):
    return box[2] - box[0], box[3] - box[1]


def area(box):
    width, height = dimensions(box)
    return max(0.0, width) * max(0.0, height)


def iou(a, b):
    common = area([
        max(a[0], b[0]), max(a[1], b[1]),
        min(a[2], b[2]), min(a[3], b[3]),
    ])
    union = area(a) + area(b) - common
    return common / union if union else 0.0


def max_iou_without_clipping(a, b):
    overlap_width, overlap_height = map(min, zip(dimensions(a), dimensions(b)))
    overlap = overlap_width * overlap_height
    return overlap / (area(a) + area(b) - overlap)


def breakpoint_shifts(source_lo, source_hi, target_lo, target_hi, image_limit):
    # Within each interval induced by these shifts, the IoU for one fixed other axis
    # is a ratio of linear functions and reaches a maximum at an endpoint.
    return {
        boundary - side
        for boundary in (0.0, target_lo, target_hi, image_limit)
        for side in (source_lo, source_hi)
    }


def max_iou_with_clipping(a, b, width, height):
    x_shifts = breakpoint_shifts(a[0], a[2], b[0], b[2], width)
    y_shifts = breakpoint_shifts(a[1], a[3], b[1], b[3], height)
    return max(
        iou([max(0, a[0] + dx), max(0, a[1] + dy),
             min(width, a[2] + dx), min(height, a[3] + dy)], b)
        for dx in x_shifts
        for dy in y_shifts
    )


def summary(records, mode):
    values = [row[mode] for row in records if row[mode] is not None]
    return {
        "positives": len(records),
        "reported": len(values),
        "hits_at_iou_025": sum(value >= 0.25 for value in values),
        "hits_at_iou_04": sum(value >= 0.40 for value in values),
        "hits_at_iou_05": sum(value >= 0.50 for value in values),
        "hits_at_iou_06": sum(value >= 0.60 for value in values),
        "hits_at_iou_075": sum(value >= 0.75 for value in values),
        "median_iou_where_reported": round(median(values), 6) if values else None,
        "mean_iou_with_missing_as_zero": round(sum(values) / len(records), 6) if records else None,
    }


def main():
    labels_dir = Path(__file__).resolve().parent
    experiment_root = labels_dir.parents[1]
    label_path = labels_dir / "first_person_board_labels.json"
    cache_path = experiment_root / "occlusion_events_20261205" / "frozen_yolo_replay.json"
    labels = read_json(label_path)
    cache = read_json(cache_path)
    width, height = labels["width"], labels["height"]
    source_frame = {row["frame"]: row for row in cache["cases"]["mobile_partial"]}
    assert set(source_frame) == {row["frame"] for row in labels["labels"]}
    records = []
    for label in labels["labels"]:
        reference = label["visible_bounding_box_xyxy"]
        if reference is None:
            continue
        row = source_frame[label["frame"]]
        current = [entry["xyxy"] for entry in row["own"]]
        hold = [entry["xyxy"] for entry in row["hold"]]
        guarded = [box for box in hold if area(box) / (width * height) < 0.60]
        oracle = [max_iou_without_clipping(box, reference) for box in hold]
        clipped_oracle = [max_iou_with_clipping(box, reference, width, height) for box in hold]
        records.append({
            "frame": row["frame"],
            "time_s": row["time_s"],
            "edge_truncation": label["edge_truncation"],
            "historical_source_frame": row["held_from"],
            "current": max((iou(box, reference) for box in current), default=None),
            "hold": max((iou(box, reference) for box in hold), default=None),
            "hold_area_guard": max((iou(box, reference) for box in guarded), default=None),
            "hold_translation_oracle_unclipped": max(oracle, default=None),
            "hold_translation_oracle_clipped": max(clipped_oracle, default=None),
        })
    modes = ("current", "hold", "hold_area_guard", "hold_translation_oracle_unclipped",
             "hold_translation_oracle_clipped")
    groups = {
        "all_positives": records,
        "without_truncation": [row for row in records if row["edge_truncation"] is None],
        "with_truncation": [row for row in records if row["edge_truncation"] is not None],
        "history_only": [row for row in records if row["historical_source_frame"] is not None],
    }
    result = {
        "source_video_id": labels["source_video_id"],
        "annotation_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
        "cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        "cache_decision_conf": cache["decision_conf"],
        "first_shot_end_frame_inclusive": 4138,
        "first_stove_shot_frame": 4139,
        "metric_note": "Best IoU over emitted boxes per frame. The translation oracles use the target label and are diagnostic ceilings, not causal methods. Unclipped translation preserves box size and ignores boundaries. Clipped translation treats exact clipping at the visible image rectangle as admissible.",
        "groups": {
            group: {mode: summary(rows, mode) for mode in modes}
            for group, rows in groups.items()
        },
        "rows": records,
    }
    (labels_dir / "mobile_translation_ceiling.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
