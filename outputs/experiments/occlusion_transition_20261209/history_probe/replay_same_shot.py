"""Compare previous-board rules on previously labeled real same-shot candidate misses."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import cv2

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
ROOT = EXPERIMENTS.parents[1]
sys.path.insert(0, str(EXPERIMENTS / "occlusion_support_20261208"))
from run_support import PROTOCOL, overlap, past_context, read, sha, usable, write

EXIT = EXPERIMENTS / "occlusion_exit_20261206"
EVENTS = EXPERIMENTS / "occlusion_events_20261205"
YOLO_PATH = EXPERIMENTS / "occlusion_async_20261207/timed_yolo.json"
EXIT_TRUTH = EXIT / "annotations/exit_windows_labels.json"
WHITE_TRUTH = EXIT / "annotations/white_reentry_labels.json"
FIXED_SOURCE = EVENTS / "fixed_partial_source.json"
FIXED_PRED = EVENTS / "supplemental_replay.json"
FIXED_BASE = EVENTS / "frozen_yolo_replay.json"
FIXED_TRUTH = HERE / "fixed_board_reference.json"
QWEN_CASES = {
    "qwen_exit_predictions.json": {"green_pan": "mobile_pan", "wood_hold_cut": "mobile_hard_cut"},
    "supplement_qwen_predictions.json": {"fish_return_review": "mobile_pan_return"},
    "white_return_qwen.json": {"white_return": "mobile_white_return"},
}
VIEWS = ("raw_board", "aligned_board", "gated_board")
IOU = .50
CONFIDENCE = .25


def native_frames(case, needs):
    path = ROOT / case["source"]
    assert sha(path) == case["source_sha256"], path
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), path
    hashes, frames = {}, {}
    try:
        assert abs(cap.get(cv2.CAP_PROP_FPS) - case["fps"]) < .01
        hints = {r["frame"]: r.get("decoded_bgr_sha256") for r in case["labels"]}
        for index in sorted(needs):
            assert cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == index + 1 and image.shape[:2] == (case["height"], case["width"])
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            assert not hints.get(index) or hints[index] == digest, (case["id"], index)
            hashes[index] = digest
            frames[index] = image
    finally:
        cap.release()
    return frames, hashes


def breakdown_eligible_predictions(case, current_boxes, zone):
    return [b for b in current_boxes if usable(b, case["width"], case["height"], zone)]


def best_overlap(box, ref):
    return overlap(box, ref)[0] if box and ref else None


def crossed_unknown_or_exit(case, old, current):
    boundary = case.get("boundary", {})
    if current["state"] != "present":
        return False
    for r in case["labels"]:
        if old < r["frame"] < current["frame"] and r["state"] != "present":
            return True
    exit_points = [boundary[k] for k in ("first_certain_out_of_view", "first_certain_reentry", "next_shot_first_frame")
                   if k in boundary]
    return any(old < f <= current["frame"] for f in exit_points)


def make_rows(case, predictions, cfg):
    label_by_frame = {r["frame"]: r for r in case["labels"]}
    missed_pool, plans = [], []
    last = None
    for frame, current_boxes in sorted(predictions.items()):
        boxes = breakdown_eligible_predictions(case, current_boxes, cfg["current"])
        if boxes:
            last = (frame, boxes[0]) if len(boxes) == 1 else None
            continue
        label = label_by_frame.get(frame)
        if not label or label["state"] == "uncertain":
            continue
        ref = label["visible_bounding_box_xyxy"]
        present = label["state"] == "present"
        if present and not ref:
            continue
        counter = {"frame": frame, "state": label["state"], "eligible": False}
        missed_pool.append(counter)
        if not last or (frame - last[0]) / case["fps"] > cfg["history"]["max_age_seconds"]:
            counter["excluded"] = "missing_unique_recent_model_board"
            continue
        old, previous_board = last
        past_label = label_by_frame.get(old)
        past_ref = past_label["visible_bounding_box_xyxy"] if past_label and past_label["state"] == "present" else None
        prior_iou = best_overlap(previous_board, past_ref)
        if prior_iou is None or prior_iou < IOU:
            counter["excluded"] = "recent_anchor_not_verified_overhalf_iou"
            continue
        if crossed_unknown_or_exit(case, old, label):
            counter["excluded"] = "intervening_exit_or_unknown"
            continue
        counter["eligible"] = True
        plans.append((old, frame, previous_board, prior_iou))
    if not plans:
        return {"source_id": case["video_id"], "n_model_frames": len(predictions), "miss_pool": missed_pool, "rows": []}
    source, frame_hashes = native_frames(case, {f for a, b, *_ in plans for f in (a, b)})
    out = []
    for old, current, prior, prior_iou in plans:
        age = (current - old) / case["fps"]
        recovered = past_context(source[old], source[current], prior, age, cfg["history"], cfg["current"])
        label = label_by_frame[current]
        ref = label["visible_bounding_box_xyxy"]
        out.append({"frame": current, "past_frame": old, "age_s": age, "state": label["state"],
                    "reference_box": ref, "past_anchor_quality_iou": prior_iou,
                    "iou": {key: best_overlap(recovered[key], ref) for key in VIEWS},
                    "replay": recovered})
    return {"source_id": case["video_id"], "n_model_frames": len(predictions), "native_bgr_sha256": frame_hashes,
            "miss_pool": missed_pool, "rows": out}


def summarize(samples):
    summary = {}
    for scope, group in samples.items():
        rows = [r for s in group for r in s["rows"]]
        misses = [r for s in group for r in s["miss_pool"]]
        positives = [r for r in rows if r["state"] == "present"]
        negatives = [r for r in rows if r["state"] != "present"]
        summary[scope] = {"all_gt_evaluable_empty_current": len(misses), "positives_with_verified_anchor": len(positives),
                          "negatives_with_verified_anchor": len(negatives),
                          "dropped_pairing": dict(Counter(r["excluded"] for r in misses if not r["eligible"])),
                          "localization_hits": {k: sum(r["iou"][k] is not None and r["iou"][k]>=IOU for r in positives) for k in VIEWS},
                          "positive_any_box": {k: sum(r["replay"][k] is not None for r in positives) for k in VIEWS},
                          "negative_stale_boxes": {k: sum(r["replay"][k] is not None for r in negatives) for k in VIEWS}}
    return summary


def main():
    cfg = read(PROTOCOL)
    truth = {c["id"]: c for path in (EXIT_TRUTH, WHITE_TRUTH) for c in read(path)["cases"]}
    input_hashes = {}
    paths = [PROTOCOL, EXIT_TRUTH, WHITE_TRUTH, FIXED_TRUTH, FIXED_SOURCE, FIXED_PRED, FIXED_BASE, YOLO_PATH,
             EXPERIMENTS / "occlusion_support_20261208/support_motion.py",
             EXPERIMENTS / "occlusion_support_20261208/support_rules.py"]
    yolo = read(YOLO_PATH)
    legacy = read(FIXED_BASE)
    assert yolo["weights_sha256"] == legacy["model_sha256"] and yolo["imgsz"] == legacy["imgsz"] == 640
    archived = read(FIXED_PRED)
    assert archived["primary_replay_sha256"] == sha(FIXED_BASE)
    fixed = read(FIXED_SOURCE)
    fixed["source_sha256"] = fixed["sha256"]
    fixed["labels"] = read(FIXED_TRUTH)["labels"]
    data = defaultdict(dict)
    for name, raw in yolo["cases"].items():
        pred = {r["frame"]: [b["xyxy"] for b in r["boxes"] if b["score"] >= CONFIDENCE] for r in raw}
        data["moving_yolo"][name] = make_rows(truth[name], pred, cfg)
    fixed_rows = archived["fixed_partial"]["predictions"]
    data["fixed_yolo"]["fixed_partial"] = make_rows(
        fixed, {r["frame"]: [b["xyxy"] for b in r["own"]] for r in fixed_rows}, cfg)

    for filename, contexts in QWEN_CASES.items():
        path = EXIT / filename
        paths.append(path)
        batch = read(path)
        assert batch["stage"] == "complete"
        for key, label_set in contexts.items():
            rows = [r for r in batch["rows"] if r["case"] == key and "pixel_boxes" in r]
            pred = {r["frame"]: r["pixel_boxes"]["boards"] for r in rows}
            data["moving_qwen"][label_set] = make_rows(truth[label_set], pred, cfg)
    for path in paths:
        input_hashes[path.relative_to(ROOT).as_posix()] = sha(path)

    totals = summarize({key: list(value.values()) for key, value in data.items()})
    write(HERE / "history_replay.json", {
        "scope": "Previously reviewed sources, valid anchor audit conditional on visually verified prior YOLO/Qwen localization. Keep source/model arms separate. No cached results merged into primary transition metric, no tuning and no online latency claim.",
        "eligibility": "Current no usable automatic boxes, GT exact frame with visible reference if present, most recent single same-model usable proposal age <= 1.5 s, positive earlier reference IoU >= .5. Later GT is for scoring only. Positive pairs skip an annotated intervening exit/cut/uncertainty; negatives intentionally retain the true exit or cut. Frames from one episode are correlated.",
        "weights_sha256": yolo["weights_sha256"], "input_sha256": input_hashes, "summary": totals, "cases": data
    })
    for key, value in totals.items():
        print(key, value)
    for key, cases in data.items():
        for name, segment in cases.items():
            if segment["rows"]:
                print(key, name, [(a["past_frame"], a["frame"], a["state"],
                                    [round(a["iou"][k], 3) if a["iou"][k] is not None else None for k in VIEWS],
                                    a["replay"]["decision"]) for a in segment["rows"]])


if __name__ == "__main__":
    main()

