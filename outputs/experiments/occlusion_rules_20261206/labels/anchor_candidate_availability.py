"""Inspect availability and arrival confirmation of small boxes in two cached clips."""

import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a, b):
    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return common / (area(a) + area(b) - common)


def screen(rows, image_area, confidence, confirmation_count, boxes_must_be_localizable):
    """Only current boxes are emitted, when linked to a chain through preceding sampled frames."""
    prior = []
    emitted = {}
    for row in rows:
        current = []
        for candidate in row["raw"]:
            score = candidate["score"]
            box = candidate["xyxy"]
            if score < confidence:
                continue
            if boxes_must_be_localizable and area(box) / image_area >= 0.60:
                continue
            previous_lengths = [length for previous_box, length in prior if iou(box, previous_box) >= 0.5]
            current.append((box, 1 + max(previous_lengths, default=0)))
        emitted[row["frame"]] = [box for box, length in current if length >= confirmation_count]
        prior = current
    return emitted


def located_frames(outputs, references):
    return [frame for frame, ref in references.items() if any(iou(b, ref) >= 0.5 for b in outputs[frame])]


def main():
    folder = Path(__file__).resolve().parent
    previous = folder.parents[1] / "occlusion_events_20261205"
    label_path = folder / "first_person_board_labels.json"
    cache_path = previous / "frozen_yolo_replay.json"
    labels = load(label_path)
    cache = load(cache_path)
    pan_source = next(row for row in load(previous / "source_anchors.json") if row["id"] == "mobile_pan")
    visible = {row["frame"]: row["visible_bounding_box_xyxy"] for row in labels["labels"] if row["state"] == "present"}
    out_of_view = load(previous / "replay_labels.json")["mobile_pan"]["no_board_frames"]
    mobile_rows = cache["cases"]["mobile_partial"]
    pan_rows = cache["cases"]["mobile_pan"]
    positive_area = labels["width"] * labels["height"]
    negative_area = pan_source["width"] * pan_source["height"]
    levels = {}
    for confidence in (0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25):
        positive_raw = screen(mobile_rows, positive_area, confidence, 1, False)
        negative_raw = screen(pan_rows, negative_area, confidence, 1, False)
        level = dict(
            positives=len(visible),
            negatives=len(out_of_view),
            pos_reports_without_area_guard=sum(bool(positive_raw[f]) for f in visible),
            neg_reports_without_area_guard=[f for f in out_of_view if negative_raw[f]],
            confirmations={},
        )
        for observation_count in (1, 2, 3):
            pos = screen(mobile_rows, positive_area, confidence, observation_count, True)
            neg = screen(pan_rows, negative_area, confidence, observation_count, True)
            level["confirmations"][observation_count] = dict(
                pos_located_frames=located_frames(pos, visible),
                pos_reports=sum(bool(pos[f]) for f in visible),
                neg_frames=[f for f in out_of_view if neg[f]],
            )
        levels[confidence] = level
    result = dict(
        status="Post-hoc cache probe, two tiny development clips. Do not derive an operating point from these results.",
        cache_sha256=hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        labels_sha256=hashlib.sha256(label_path.read_bytes()).hexdigest(),
        positive_clip="BV1UALG6XEPE partial occlusion and reveal",
        negative_clip="BV1nm4y1Z7qs pan out",
        guard_note="Every accepted candidate covers <60% of the image. The current-frame proposal is never replaced with a history box. Two or three confirmations mean linking through consecutive 5-Hz samples at pairwise IoU>=0.5 and are scored only after the qualifying count is reached.",
        levels=levels,
    )
    (folder / "anchor_candidate_availability.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for conf, scores in levels.items():
        summaries = [(n, len(s["pos_located_frames"]), len(s["neg_frames"])) for n, s in scores["confirmations"].items()]
        print(conf, summaries)


if __name__ == "__main__":
    main()
