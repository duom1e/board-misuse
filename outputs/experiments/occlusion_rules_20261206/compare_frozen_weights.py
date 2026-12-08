"""Compare the current and candidate frozen board detectors on the existing 5 Hz replay."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch
import ultralytics
from ultralytics import YOLO

CONF = 0.25
IMAGE_AREA_LIMIT = 0.60


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_images(path, frame_numbers):
    capture = cv2.VideoCapture(str(path))
    images = []
    try:
        for number in frame_numbers:
            capture.set(cv2.CAP_PROP_POS_FRAMES, number)
            ok, image = capture.read()
            if not ok or capture.get(cv2.CAP_PROP_POS_FRAMES) != number + 1:
                raise ValueError(f"Could not decode {path.name} frame {number}")
            images.append(image)
    finally:
        capture.release()
    return images


def cache_default(root, model_path, source, frame_numbers):
    model = YOLO(str(model_path))
    device = 0 if torch.cuda.is_available() else "cpu"
    images = read_images(root / source["source"], frame_numbers)
    rows = []
    for start in range(0, len(images), 8):
        results = model.predict(images[start:start + 8], imgsz=640, conf=.01,
                                device=device, rect=True, verbose=False)
        for result in results:
            rows.append([
                {"score": float(score), "xyxy": [float(x) for x in box]}
                for score, box in zip(result.boxes.conf.tolist(), result.boxes.xyxy.tolist())
            ])
    if len(rows) != len(frame_numbers):
        raise ValueError(f"Mismatch in cached frame count for {source['id']}")
    return [{"frame": number, "raw": boxes} for number, boxes in zip(frame_numbers, rows)]


def area(coords):
    return max(0, coords[2] - coords[0]) * max(0, coords[3] - coords[1])


def iou(a, b):
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - overlap
    return overlap / union if union else 0.0


def area_is_usable(box, source):
    return area(box["xyxy"]) / (source["width"] * source["height"]) < IMAGE_AREA_LIMIT


def replay(rows, source, mask_after=None):
    last_frame, history = None, []
    good_frame, good_history = None, []
    result = {}
    for row in rows:
        frame = row["frame"]
        raw = row["raw"] if mask_after is None or frame < mask_after else []
        current = [box for box in raw if box["score"] >= CONF]
        current_usable = [box for box in current if area_is_usable(box, source)]
        if current:
            last_frame, history = frame, current
        if current_usable:
            good_frame, good_history = frame, current_usable
        retained = history if last_frame is not None and frame - last_frame <= source["fps"] else []
        retain_usable = good_history if good_frame is not None and frame - good_frame <= source["fps"] else []
        result[frame] = {
            "single": current,
            "hold": retained,
            "hold_output_area_filter": [box for box in retained if area_is_usable(box, source)],
            "hold_anchor_area_filter": retain_usable,
            "last_own": last_frame,
            "last_usable_own": good_frame,
        }
    return result


def count_matching(replayed, frames, method, is_match):
    return [int(frame) for frame in frames if any(is_match(box, frame) for box in replayed[int(frame)][method])]


def score(cases, sources, labels, extra_labels):
    results = {}
    for case, rows in cases.items():
        regular = replay(rows, sources[case])
        dropout = replay(rows, sources[case], mask_after=765) if case == "fixed_shift" else None
        results[case] = {}
        for method in ("single", "hold", "hold_output_area_filter", "hold_anchor_area_filter"):
            metric = {}
            if case == "fixed_shift":
                a = labels[case]["old_position_clear_frames"]
                old = lambda b, _: (b["xyxy"][0] + b["xyxy"][2]) / 2 >= labels[case]["old_only_center_x_min"]
                metric["old_position_false"] = dict(n=len(a), frames=count_matching(regular, a, method, old))
                metric["controlled_dropout_old_position_false"] = dict(n=len(a), frames=count_matching(dropout, a, method, old))
                gt = labels[case]["new_board_xyxy"]
                loc = lambda b, f: iou(b["xyxy"], gt[f]) >= .50
                metric["new_position_iou50"] = dict(n=len(gt), frames=count_matching(regular, gt, method, loc))
            if case == "mobile_pan":
                a = labels[case]["no_board_frames"]
                metric["out_of_view_reported"] = dict(n=len(a), frames=count_matching(regular, a, method, lambda *_: True))
            if case == "mobile_partial":
                a = labels[case]["visible_same_board_frames"]
                metric["board_presence"] = dict(n=len(a), frames=count_matching(regular, a, method, lambda *_: True))
                gt = extra_labels["mobile_reference_visible_box_xyxy"]
                hits = lambda b, f: iou(b["xyxy"], gt[f]) >= .50
                metric["two_previous_geometry_labels_iou50"] = dict(n=len(gt), frames=count_matching(regular, gt, method, hits))
            if case == "fixed_partial":
                for state, a in extra_labels["fixed_partial_presence_frames"].items():
                    metric[state] = dict(n=len(a), frames=count_matching(regular, a, method, lambda *_: True))
            results[case][method] = metric
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/CodexProjects/board-misuse"))
    args = parser.parse_args()
    root = args.root.resolve()
    current_dir = Path(__file__).resolve().parent
    old = current_dir.parent / "occlusion_events_20261205"
    sources = {r["id"]: r for r in read_json(old / "source_anchors.json")}
    extra_source = read_json(old / "fixed_partial_source.json")
    sources[extra_source["id"]] = extra_source
    manifest = read_json(root / "outputs" / "active_models.json")
    weights = Path(manifest["board"]["weights"])
    main_replay = read_json(old / "frozen_yolo_replay.json")
    supplemental = read_json(old / "supplemental_replay.json")
    candidate = {
        **main_replay["cases"],
        "fixed_partial": supplemental["fixed_partial"]["predictions"],
    }
    labels = read_json(old / "replay_labels.json")
    extra_labels = read_json(old / "supplemental_review_labels.json")
    default = {}
    for key, rows in candidate.items():
        source = sources[key]
        if digest(root / source["source"]) != source["sha256"]:
            raise ValueError(f"Source hash mismatch for {key}")
        frames = [row["frame"] for row in rows]
        default[key] = cache_default(root, weights, source, frames)
    result = {
        "software": {"ultralytics": ultralytics.__version__, "opencv": cv2.__version__, "torch": torch.__version__},
        "decision_confidence": CONF,
        "inference_confidence": .01,
        "iou_threshold": .5,
        "input_size": 640,
        "area_limit": IMAGE_AREA_LIMIT,
        "hold_seconds": 1,
        "default_weights": str(weights),
        "default_weights_sha256": digest(weights),
        "candidate_weights": main_replay["model"],
        "candidate_weights_sha256": main_replay["model_sha256"],
        "previous_inputs_sha256": {f: digest(old / f) for f in [
            "frozen_yolo_replay.json", "supplemental_replay.json", "replay_labels.json",
            "supplemental_review_labels.json", "source_anchors.json", "fixed_partial_source.json"]},
        "default_predictions": default,
        "metrics": {
            "default": score(default, sources, labels, extra_labels),
            "candidate": score(candidate, sources, labels, extra_labels),
        },
    }
    target = current_dir / "two_frozen_weights.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(map(len, default.values()))} corresponding samples. Wrote {target}")


if __name__ == "__main__":
    main()
