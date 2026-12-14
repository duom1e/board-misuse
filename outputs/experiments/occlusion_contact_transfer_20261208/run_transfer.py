"""Run the locked cross-source replay with frozen detectors and separate human scoring."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

import cv2
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.parent / "occlusion_auto_contact_20261208"
QWEN = HERE.parent / "occlusion_localize_20261208"
PROTOCOL = HERE / "protocol.json"
TRUTH = HERE / "transfer_truth.json"
MANIFEST = HERE / "transfer_qwen_manifest.json"
QWEN_OUT = HERE / "transfer_qwen_predictions.json"
FOOD_OUT = HERE / "transfer_foodseg_predictions.json"
SCORE_OUT = HERE / "transfer_scores.json"
ARMS = ("qwen", "foodseg_025", "foodseg_005", "hybrid", "hybrid_ungated")
sys.path.insert(0, str(PRIOR))
from replay_hybrid_food import merge
from run_food_detectors import all_frames, read, sha
from score_automatic_contact import SCORED, categorize, locate, match, overlap, usable


def write(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def valid_box(box, width, height):
    return len(box) == 4 and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height


def verify(manifest, truth, predicted=None):
    assert manifest["labels_sha256"] == sha(TRUTH)
    assert manifest["protocol_sha256"] == sha(PROTOCOL)
    assert set(manifest["sets"]) == set(truth["sources"])
    assert manifest["runner_sha256"] == sha(QWEN / "contact_qwen.py")
    if predicted is not None:
        assert predicted["manifest_sha256"] == sha(MANIFEST)
        assert predicted["stage"] == "complete"


def prepare(files):
    combined = {"protocol_sha256": sha(PROTOCOL), "parts_sha256": {}, "sources": {}, "labels": []}
    excluded = set(read(PROTOCOL)["excluded_contact_pilot_sources"])
    for path in files:
        part = read(path)
        assert set(part["sources"]).isdisjoint(set(combined["sources"]) | excluded)
        combined["parts_sha256"][path.parent.name + "/" + path.name] = sha(path)
        combined["sources"].update(part["sources"])
        combined["labels"].extend(part["labels"])
    camera_types = Counter(x["camera_in_reviewed_interval"] for x in combined["sources"].values())
    assert camera_types["fixed"] >= 2 and camera_types["moving"] >= 2
    assert len(set(row["label_id"] for row in combined["labels"])) == len(combined["labels"])
    frame_groups = defaultdict(list)
    for label in combined["labels"]:
        video_id = label["source_id"]
        assert re.fullmatch(r"BV[A-Za-z0-9]+", video_id)
        width, height = combined["sources"][video_id]["native_wh"]
        relation = label["relation"]
        target, board = label["target_food_roi_xyxy"], label["visible_board_roi_xyxy"]
        assert relation in {*SCORED, "unknown", "no_target"}
        assert (target is None) == (relation == "no_target")
        if target:
            assert valid_box(target, width, height)
        if board:
            assert valid_box(board, width, height)
        if relation in {"direct", "container_over_board", "container_beside_board"}:
            assert board
        assert label["observation"].strip()
        frame_groups[(video_id, label["source_frame"])].append(label)
    for frame_labels in frame_groups.values():
        assert len({label["decoded_bgr_sha256"] for label in frame_labels}) == 1
        assert len(frame_labels) == 1 or all(label["relation"] != "no_target" for label in frame_labels)
    frames = all_frames(combined)
    sets = {video: {"keyframes": []} for video in combined["sources"]}
    for (video, frame), image in sorted(frames.items()):
        directory = HERE / "inputs" / video
        directory.mkdir(parents=True, exist_ok=True)
        jpg = directory / f"{frame}.jpg"
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(jpg, quality=96, subsampling=0)
        sets[video]["keyframes"].append({"frame": frame, "image": jpg.relative_to(HERE).as_posix(),
                                        "image_sha256": sha(jpg)})
    write(TRUTH, combined)
    write(MANIFEST, {"labels_sha256": sha(TRUTH), "protocol_sha256": sha(PROTOCOL),
                     "runner_sha256": sha(QWEN / "contact_qwen.py"), "sets": sets})
    print("input frames:", len(frames), "labels:", len(combined["labels"]), dict(camera_types))


def run_qwen():
    manifest, truth = read(MANIFEST), read(TRUTH)
    verify(manifest, truth)
    sys.path.insert(0, str(QWEN))
    import contact_qwen
    contact_qwen.OUT = HERE
    sys.argv = ["contact_qwen.py", "--manifest", str(MANIFEST), "--output", str(QWEN_OUT)]
    contact_qwen.main()


def foodseg():
    import torch
    import ultralytics
    from ultralytics import YOLO

    manifest, truth = read(MANIFEST), read(TRUTH)
    verify(manifest, truth)
    spec = read(PROTOCOL)["foodseg"]
    size = spec["image_size"]
    frames = all_frames(truth)
    weights = Path(read(ROOT / "outputs/active_models.json")["foodseg"]["weights"])
    previous = read(PRIOR / "automatic_food_predictions.json")["detectors"]["foodseg"]
    assert sha(weights) == previous["weight_sha256"], "FoodSeg differs from the previous round"
    model = YOLO(str(weights))

    def predict(image):
        return model.predict(image, imgsz=size, rect=spec["rect"],
                             conf=spec["cache_minimum_confidence"], device=0, verbose=False)[0]

    predict(next(iter(frames.values())))
    rows = []
    for (video, frame), image in sorted(frames.items()):
        started = perf_counter()
        result = predict(image)
        elapsed = (perf_counter() - started) * 1000
        boxes = [
            {"box": box, "score": conf, "category": model.names[int(cls)], "engine": "foodseg"}
            for box, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                      result.boxes.cls.tolist(), strict=True)
            if box[0] < box[2] and box[1] < box[3]
        ]
        rows.append({"source_id": video, "frame": frame, "boxes": boxes, "elapsed_ms": elapsed})
    artifact = {"stage": "complete", "manifest_sha256": sha(MANIFEST), "weights_sha256": sha(weights),
                "weight_relative_path": weights.relative_to(ROOT).as_posix(), "configuration": spec,
                "opencv": cv2.__version__, "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                "device": torch.cuda.get_device_name(0), "rows": rows,
                "median_ms": round(median(row["elapsed_ms"] for row in rows), 3)}
    write(FOOD_OUT, artifact)
    print("FoodSeg frames", len(rows), "median milliseconds", artifact["median_ms"])


def stats(rows, loads):
    results = {}
    for camera in ("all", "fixed", "moving"):
        for arm in ARMS:
            arm_rows = [row for row in rows if row["arm"] == arm and camera in {"all", row["camera"]}]
            arm_loads = [row for row in loads if row["arm"] == arm and camera in {"all", row["camera"]}]
            groups = {"board_in_view": [row for row in arm_rows
                                        if row["relation"] in SCORED and row["relation"] != "container_board_out_of_view"],
                      "all_known": [row for row in arm_rows if row["relation"] in SCORED]}
            for relation in sorted({*SCORED, "unknown"}):
                groups[relation] = [row for row in arm_rows if row["relation"] == relation]
            results.setdefault(camera, {})[arm] = {
                "groups": {group: {"n": len(items), "matched": sum(row["prediction"] is not None for row in items),
                                    "outcomes": dict(Counter(row["outcome"] for row in items))}
                           for group, items in groups.items()},
                "workload": {"frames": len(arm_loads),
                             "food_boxes": sum(row["food_boxes"] for row in arm_loads),
                             "region_candidates": sum(row["region_candidates"] for row in arm_loads),
                             "no_target_frames": sum(row["no_target_control"] for row in arm_loads),
                             "no_target_predicted_food": sum(row["food_boxes"] for row in arm_loads
                                                             if row["no_target_control"]),
                             "no_target_predicted_region": sum(row["region_candidates"] for row in arm_loads
                                                               if row["no_target_control"])}
            }
    return results


def paired_rows(rows):
    baseline = {row["label_id"]: row for row in rows if row["arm"] == "qwen"}
    paired = []
    for current in rows:
        if current["arm"] != "hybrid":
            continue
        original = baseline[current["label_id"]]
        if original["outcome"] == current["outcome"] and not current["extra_id"]:
            continue
        paired.append({"label_id": current["label_id"], "source_id": current["source_id"],
                       "frame": current["frame"], "camera": current["camera"], "relation": current["relation"],
                       "qwen_outcome": original["outcome"], "qwen_match_iou": original["match_iou"],
                       "hybrid_outcome": current["outcome"], "hybrid_match_iou": current["match_iou"],
                       "hybrid_extra_id": current["extra_id"]})
    return paired


def score():
    manifest, truth = read(MANIFEST), read(TRUTH)
    qwen, yolo = read(QWEN_OUT), read(FOOD_OUT)
    spec = read(PROTOCOL)["foodseg"]
    verify(manifest, truth, qwen)
    assert yolo["stage"] == "complete" and yolo["manifest_sha256"] == sha(MANIFEST)
    groups = defaultdict(list)
    for label in truth["labels"]:
        groups[(label["source_id"], label["source_frame"])].append(label)
    boxes_qwen = {(row["case"], row["frame"]): row.get("pixel_boxes") for row in qwen["rows"]}
    boxes_yolo = {(row["source_id"], row["frame"]): row["boxes"] for row in yolo["rows"]}
    assert len(boxes_yolo) == len(yolo["rows"]) and len(boxes_qwen) == len(qwen["rows"])
    assert set(boxes_yolo) == set(boxes_qwen) == set(groups)
    all_extras, loads, contextual_boxes = [], [], {}
    metric_rows = {"strict_iou": [], "grouped_roi": []}
    for (video, frame), labels in sorted(groups.items()):
        key = (video, frame)
        source = truth["sources"][video]
        width, height = source["native_wh"]
        camera = source["camera_in_reviewed_interval"]
        regions = boxes_qwen[key] or {"boards": [], "containers": [], "food": []}
        targets = [label for label in labels if label["relation"] != "no_target"]
        boards = [box for box in regions["boards"] if usable(box, width, height)]
        containers = regions["containers"]

        def locate_box(box):
            return locate(box["box"], boards, containers)

        q_boxes = [{"engine": "qwen", "score": 1., "box": box} for box in regions["food"]]
        y_boxes = [box for box in boxes_yolo[key] if box["score"] >= spec["hybrid_confidence"]]
        merged = merge(q_boxes, y_boxes)
        additions = [box for box in merged[len(q_boxes):]
                     if locate_box(box)["location"] != "uncertain"]
        contextual_boxes[f"{video}/{frame}"] = {
            "qwen_parse_ok": boxes_qwen[key] is not None,
            "qwen_food": q_boxes, "usable_qwen_boards": boards, "qwen_containers": containers,
            "low_foodseg_before_dedup": len(y_boxes)
        }
        extra_ids = {}
        for index, box in enumerate(additions, start=1):
            extra_id = f"{video}-F{frame}-E{index:02d}"
            extra_ids[id(box)] = extra_id
            all_extras.append({"extra_id": extra_id, "source_id": video, "frame": frame, "camera": camera,
                               "prediction": box, "geometry": locate_box(box),
                               "max_iou_with_qwen_food": max(
                                   (overlap(box["box"], q["box"])[0] for q in q_boxes), default=0.)})
        arms = {"qwen": q_boxes,
                "foodseg_025": [box for box in y_boxes if box["score"] >= spec["baseline_confidence"]],
                "foodseg_005": y_boxes, "hybrid": q_boxes + additions, "hybrid_ungated": merged}
        for arm, predictions in arms.items():
            locations = [locate_box(box) for box in predictions]
            loads.append({"arm": arm, "source_id": video, "frame": frame, "camera": camera,
                          "food_boxes": len(predictions), "no_target_control": not targets,
                          "region_candidates": sum(loc["location"] != "uncertain" for loc in locations)})
            for metric, rows in metric_rows.items():
                for label, assignment in zip(targets, match(targets, predictions, metric), strict=True):
                    index = assignment[0] if assignment else None
                    box = predictions[index] if index is not None else None
                    location = locations[index]["location"] if index is not None else "missing"
                    manual_board = label["visible_board_roi_xyxy"]
                    board_oracle = (locate(box["box"], [manual_board] if manual_board else [], containers)["location"]
                                    if box else "missing")
                    reference_target = locate(label["target_food_roi_xyxy"], boards, containers)["location"]
                    rows.append({"arm": arm, "source_id": video, "frame": frame, "camera": camera,
                                 "label_id": label["label_id"], "relation": label["relation"],
                                 "prediction": box, "extra_id": extra_ids.get(id(box)) if arm == "hybrid" else None,
                                 "match_iou": assignment[1] if assignment else None, "predicted_location": location,
                                 "outcome": categorize(label["relation"], location),
                                 "diagnostic_manual_board_location": board_oracle,
                                 "diagnostic_manual_food_location": reference_target})
    artifact = {"protocol_sha256": sha(PROTOCOL), "truth_sha256": sha(TRUTH),
                "prediction_sha256": {"qwen": sha(QWEN_OUT), "foodseg": sha(FOOD_OUT)},
                "rule_files_sha256": {path.name: sha(path) for path in (
                    ROOT / "outputs/food_region_gate.py", PRIOR / "replay_hybrid_food.py",
                    PRIOR / "score_automatic_contact.py")},
                "parse_failures": [{"source_id": video, "frame": frame} for (video, frame), val in boxes_qwen.items()
                                   if val is None],
                "qwen_median_seconds": median(row["elapsed_s"] for row in qwen["rows"]),
                "foodseg_median_ms": yolo["median_ms"],
                "summary": {metric: stats(rows, loads) for metric, rows in metric_rows.items()},
                "paired_changes_or_yolo_matches": {metric: paired_rows(rows) for metric, rows in metric_rows.items()},
                "individual_scores": metric_rows, "per_frame_load": loads, "context_boxes": contextual_boxes,
                "added_after_gate": all_extras}
    write(SCORE_OUT, artifact)
    for camera, rows in artifact["summary"]["strict_iou"].items():
        for arm, res in rows.items():
            print(camera, arm, res["groups"]["board_in_view"], res["workload"])
    print("Added boxes needing inspection:", len(all_extras))


def sheets():
    result, manifest = read(SCORE_OUT), read(MANIFEST)
    inputs = {(video, itm["frame"]): HERE / itm["image"] for video, case in manifest["sets"].items()
              for itm in case["keyframes"]}
    out = HERE / "extra_review"
    out.mkdir(exist_ok=True)
    for index, extra in enumerate(result["added_after_gate"], start=1):
        key = (extra["source_id"], extra["frame"])
        with Image.open(inputs[key]) as source:
            image = source.convert("RGB")
        image_width, image_height = image.size
        box = extra["prediction"]["box"]
        x1, y1, x2, y2 = box
        delta = max(15., (x2 - x1) / 5, (y2 - y1) / 5)
        crop = image.crop((int(max(0, x1 - delta)), int(max(0, y1 - delta)),
                           int(min(image_width, x2 + delta + 1)), int(min(image_height, y2 + delta + 1))))
        context = result["context_boxes"][f"{key[0]}/{key[1]}"]
        marked = image.copy()
        draw = ImageDraw.Draw(marked)
        for proposal in context["qwen_food"]:
            draw.rectangle(proposal["box"], outline="#6be6ff", width=3)
        draw.rectangle(box, outline="#ff72da", width=5)
        panel = Image.new("RGB", (850, 380), "#151923")
        draw = ImageDraw.Draw(panel)
        header = f"{extra['extra_id']}    {extra['geometry']['location']}    {extra['prediction']['score']:.3f}"
        draw.text((10, 9), header, fill="#ffffff")
        draw.text((10, 29), "Pink: added FoodSeg      Cyan: existing Qwen food      Right: unmarked crop", fill="#ffffff")
        for start, part, slot in ((10, marked, 520), (540, crop, 300)):
            fit = ImageOps.contain(part, (slot, 320), Image.Resampling.LANCZOS)
            panel.paste(fit, (start + (slot - fit.width) // 2, 51 + (320 - fit.height) // 2))
        panel.save(out / f"{index:03d}_{extra['extra_id']}.jpg", quality=91)
    print("Audit panels:", len(result["added_after_gate"]))


def diagnose(audits):
    results, truth, qwen = read(SCORE_OUT), read(TRUTH), read(QWEN_OUT)
    assert results["truth_sha256"] == sha(TRUTH) and results["prediction_sha256"]["qwen"] == sha(QWEN_OUT)
    by_label = {row["label_id"]: row for row in truth["labels"]}
    raw_regions = {(row["case"], row["frame"]): row.get("pixel_boxes") for row in qwen["rows"]}
    failures, method_counts = [], defaultdict(Counter)
    for row in results["individual_scores"]["strict_iou"]:
        if row["arm"] != "qwen" or row["relation"] not in SCORED:
            continue
        label = by_label[row["label_id"]]
        key = (row["source_id"], row["frame"])
        regions = results["context_boxes"][f"{key[0]}/{key[1]}"]
        width, height = truth["sources"][key[0]]["native_wh"]
        boards, containers = regions["usable_qwen_boards"], regions["qwen_containers"]
        manual_board = [label["visible_board_roi_xyxy"]] if label["visible_board_roi_xyxy"] else []
        prediction = row["prediction"]
        modes = {"current": {"location": "missing"}, "replace_board": {"location": "missing"},
                 "ignore_containers": {"location": "missing"},
                 "replace_board_ignore_containers": {"location": "missing"}}
        if prediction:
            food = prediction["box"]
            modes = {"current": locate(food, boards, containers),
                     "replace_board": locate(food, manual_board, containers),
                     "ignore_containers": locate(food, boards, []),
                     "replace_board_ignore_containers": locate(food, manual_board, [])}
        mode = locate(label["target_food_roi_xyxy"], manual_board, [])
        modes["human_rois_no_containers"] = mode
        for name, result in modes.items():
            result["outcome"] = categorize(row["relation"], result["location"])
            method_counts[name][row["relation"] + ":" + result["outcome"]] += 1
        if row["outcome"] == "correct_candidate":
            continue
        raw_boards = (raw_regions[key] or {"boards": []})["boards"]
        board_box_sizes = [
            {"area_fraction": (b[2] - b[0]) * (b[3] - b[1]) / (width * height),
             "short_side_fraction": min(b[2] - b[0], b[3] - b[1]) / min(width, height),
             "usable": usable(b, width, height)}
            for b in raw_boards
        ]
        failures.append({"source_id": key[0], "frame": key[1], "label_id": row["label_id"],
                         "relation": row["relation"], "food_matched_iou": row["match_iou"],
                         "raw_board_sizes": board_box_sizes,
                         "max_container_iou_with_manual_board": max(
                             (overlap(c, manual_board[0])[0] for c in containers), default=0.) if manual_board else None,
                         "modes": modes})
    reviewed = {}
    for path in audits:
        for item in read(path):
            assert item["extra_id"] not in reviewed
            assert item["visual"] in {"distinct_food", "duplicate_food", "not_food", "unclear"}
            assert item["supported_region"] is None or type(item["supported_region"]) is bool
            assert item["observation"].strip()
            reviewed[item["extra_id"]] = item
    expected = {item["extra_id"] for item in results["added_after_gate"]}
    assert set(reviewed) == expected
    write(HERE / "transfer_diagnostics.json", {
        "scores_sha256": sha(SCORE_OUT),
        "audits_sha256": {path.parent.name + "/" + path.name: sha(path) for path in audits},
        "scope": "Counterfactual replay for diagnosis only. Manual boxes enter once for each scored target. Removing all container boxes is a negative ablation; it cannot output container_candidate.",
        "methods_by_truth_and_outcome": method_counts, "baseline_failure_modes": failures,
        "extra_box_counts": dict(Counter(item["visual"] for item in reviewed.values())),
        "extra_boxes_with_visual_support": sum(item["supported_region"] is True for item in reviewed.values()),
        "extra_box_audit": list(reviewed.values())
    })
    print("Qwen failed groups analyzed:", len(failures), "extras reviewed:", len(reviewed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "foodseg", "qwen", "score", "sheets", "diagnose"))
    parser.add_argument("annotations", nargs="*", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        if not args.annotations:
            parser.error("prepare requires the annotation manifests")
        prepare(args.annotations)
        return
    if args.phase == "diagnose":
        diagnose(args.annotations)
        return
    actions = {"foodseg": foodseg, "qwen": run_qwen, "score": score, "sheets": sheets}
    actions[args.phase]()


if __name__ == "__main__":
    main()

