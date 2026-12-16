"""Replay support-zone and causal past-board ablations on locked native video frames."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QWEN = HERE.parent / "occlusion_localize_20261208"
PRIOR = HERE.parent / "occlusion_auto_contact_20261208"
sys.path.insert(0, str(PRIOR))
from score_automatic_contact import SCORED, match, overlap
from support_rules import appearance, local_support, locate, usable, visible_warped_board

PROTOCOL = HERE / "protocol.json"
TRUTH = HERE / "support_truth.json"
MANIFEST = HERE / "support_qwen_manifest.json"
PREDICTIONS = HERE / "support_qwen_predictions.json"
SCORES = HERE / "support_scores.json"
CATEGORIES = {"direct": "board_candidate", **{r: "container_candidate" for r in SCORED if r != "direct"},
              "off_board": "uncertain", "no_board": "uncertain", "unknown": "uncertain", "no_target": "uncertain"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def targets_and_history(truth):
    groups = defaultdict(list)
    histories = {}
    for label in truth["labels"]:
        key = label["source_id"], label["source_frame"]
        groups[key].append(label)
        history = label["history"]["source_frame"]
        if key in histories:
            assert histories[key] == history, f"Inconsistent prior frames for {key}"
        histories[key] = history
    return groups, histories


def native_frames(truth):
    groups, histories = targets_and_history(truth)
    videos_checked, ordered = {}, defaultdict(set)
    for (video, frame), past in histories.items():
        ordered[video].update((frame, past))
    fingerprints = {key: labels[0]["decoded_bgr_sha256"] for key, labels in groups.items()}
    for key, labels in groups.items():
        digests = {r["history"].get("decoded_bgr_sha256") for r in labels} - {None}
        if digests:
            assert len(digests) == 1
            old = key[0], histories[key]
            digest = digests.pop()
            assert old not in fingerprints or fingerprints[old] == digest
            fingerprints[old] = digest
    for video, indexes in sorted(ordered.items()):
        meta = truth["sources"][video]
        path = ROOT / meta["project_relative_path"]
        assert sha(path) == meta["source_sha256"], video
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened(), video
        try:
            width, height = meta["native_wh"]
            assert abs(cap.get(cv2.CAP_PROP_FPS) - meta["fps"]) < 0.01
            for idx in sorted(indexes):
                assert cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, image = cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == idx+1 and image.shape[:2] == (height, width)
                key = video, idx
                digest = hashlib.sha256(image.tobytes()).hexdigest()
                assert key not in fingerprints or digest == fingerprints[key], key
                videos_checked[key] = image
        finally:
            cap.release()
    return videos_checked


def merge_truth(parts):
    cfg = read(PROTOCOL)
    truth = {"parts_sha256": {}, "sources": {}, "labels": []}
    for item in parts:
        part = read(item)
        assert set(part["sources"]).isdisjoint(set(truth["sources"]) | set(cfg["excluded_prior_contact_bvids"]))
        truth["parts_sha256"][item.parent.name + "/" + item.name] = sha(item)
        truth["sources"].update(part["sources"])
        truth["labels"].extend(part["labels"])
    assert len({row["label_id"] for row in truth["labels"]}) == len(truth["labels"])
    cameras = Counter(s["camera_in_reviewed_interval"] for s in truth["sources"].values())
    assert set(cameras).issubset({"fixed", "moving"}) and min(cameras.values()) >= 2
    for r in truth["labels"]:
        source = truth["sources"][r["source_id"]]
        w, h = source["native_wh"]
        assert r["relation"] in CATEGORIES and r["observation"].strip()
        assert bool(r["target_food_roi_xyxy"]) or r["relation"] in {"no_target", "no_board"}
        label_past = r["history"]
        assert 0 <= label_past["source_frame"] < r["source_frame"]
        assert (r["source_frame"] - label_past["source_frame"]) / source["fps"] <= cfg["history"]["max_age_seconds"]
        assert type(label_past["same_shot"]) is bool
        assert label_past["same_board_support"] is None or type(label_past["same_board_support"]) is bool
        for box in (r["target_food_roi_xyxy"], r["visible_board_roi_xyxy"], r.get("manual_support_roi_xyxy"),
                    label_past.get("visible_board_roi_xyxy")):
            if box:
                assert len(box) == 4 and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h, r["label_id"]
    return truth, cameras


def prepare(parts, batch=""):
    truth, cameras = merge_truth(parts)
    frames = native_frames(truth)
    groups, histories = targets_and_history(truth)
    sets = {name: {"keyframes": []} for name in sorted(truth["sources"])}
    for (video, index), image in sorted(frames.items()):
        directory = HERE / "inputs" / video
        directory.mkdir(parents=True, exist_ok=True)
        jpg = directory / f"{index}.jpg"
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(jpg, quality=96, subsampling=0)
        sets[video]["keyframes"].append({"frame": index, "image": jpg.relative_to(HERE).as_posix(),
                                       "image_sha256": sha(jpg), "role": "anchor" if (video, index) in groups else "history"})
    truth_path, manifest_path, _ = artifact_paths(batch)
    write(truth_path, truth)
    write(manifest_path, {"labels_sha256": sha(truth_path), "protocol_sha256": sha(PROTOCOL),
                          "runner_sha256": sha(QWEN / "contact_qwen.py"), "sets": sets})
    print("Labels", len(truth["labels"]), "anchors", len(histories), "unique model frames", len(frames), dict(cameras))


def artifact_paths(batch):
    if not batch:
        return TRUTH, MANIFEST, PREDICTIONS
    return tuple(p.with_name(f"{p.stem}_{batch}{p.suffix}") for p in (TRUTH, MANIFEST, PREDICTIONS))


def verified_inputs(batch=""):
    truth_path, manifest_path, _ = artifact_paths(batch)
    truth, manifest = read(truth_path), read(manifest_path)
    assert sha(truth_path) == manifest["labels_sha256"]
    assert sha(PROTOCOL) == manifest["protocol_sha256"]
    assert sha(QWEN / "contact_qwen.py") == manifest["runner_sha256"]
    return truth, manifest


def run_qwen(batch=""):
    verified_inputs(batch)
    _, manifest_path, predictions_path = artifact_paths(batch)
    sys.path.insert(0, str(QWEN))
    import contact_qwen

    contact_qwen.OUT = HERE
    sys.argv = ["contact_qwen.py", "--manifest", str(manifest_path), "--output", str(predictions_path)]
    contact_qwen.main()


def combine(parts):
    prepare(parts)
    truth, complete = verified_inputs()
    cameras = Counter(s["camera_in_reviewed_interval"] for s in truth["sources"].values())
    assert min(cameras["fixed"], cameras["moving"]) >= 2
    combined, seen = None, {}
    for batch in ("fixed", "moving"):
        _, manifest_path, predictions_path = artifact_paths(batch)
        _, batch_manifest = verified_inputs(batch)
        original = read(predictions_path)
        assert original["manifest_sha256"] == sha(manifest_path) and original["stage"] == "complete"
        values = {k: v for k, v in original.items() if k not in {"manifest_sha256", "rows"}}
        if combined is None:
            combined = {**values, "manifest_sha256": sha(MANIFEST), "rows": [], "batches_sha256": {}}
        else:
            assert all(combined[k] == v for k, v in values.items())
        assert not set(seen) & set(batch_manifest["sets"])
        seen.update(batch_manifest["sets"])
        combined["rows"].extend(original["rows"])
        combined["batches_sha256"][batch] = sha(predictions_path)
    assert seen == complete["sets"]
    combined["rows"].sort(key=lambda r: (r["case"], r["frame"]))
    write(PREDICTIONS, combined)


def past_context(previous, current, old_board, age, options, board_options):
    from support_motion import register_board

    result = {"raw_board": old_board, "aligned_board": None, "gated_board": None,
              "motion": None, "appearance": None, "decision": "no_unambiguous_usable_past_board"}
    if old_board is None:
        return result
    if not 0. < age <= options["max_age_seconds"]:
        result["decision"] = "past_board_age"
        return result
    result["motion"] = motion = register_board(previous, current, old_board)
    if not motion["accepted"]:
        result["decision"] = "background_registration_rejected"
        return result
    h, w = current.shape[:2]
    matrix = motion["matrix"]
    bbox, visible = visible_warped_board(old_board, matrix, w, h, options["minimum_visible_fraction"])
    result["warped_visible_fraction"] = visible
    if bbox is None or not usable(bbox, w, h, board_options):
        result["decision"] = "warped_board_roi_unusable"
        return result
    result["aligned_board"] = bbox
    result["appearance"] = check = appearance(previous, current, old_board, matrix, options["appearance_gate"])
    if check["accepted"]:
        result["gated_board"] = bbox
        result["decision"] = "local_appearance_accepted"
    else:
        result["decision"] = check["reason"]
    return result


def assign(food, boards, containers, local, cfg):
    if local:
        return local_support(food, boards, containers, cfg)
    return locate(food, boards, containers)


def outcome(row, location):
    kind = row["relation"]
    if kind in {"unknown", "no_target", "no_board", "off_board"}:
        return "control_" + location
    if location == "missing_food":
        return location
    if location == "uncertain":
        return "abstained"
    return "correct" if location == CATEGORIES[kind] else "wrong_" + location


def stats(rows, controls, variants):
    grouped = {}
    for camera in ("all", "fixed", "moving"):
        grouped[camera] = {}
        for method in variants:
            records = [r for r in rows if camera in {"all", r["camera"]} and r["method"] == method]
            results = {}
            known_in_view = [r for r in records if r["relation"] in SCORED and r["relation"] != "container_board_out_of_view"]
            known_all = [r for r in records if r["relation"] in SCORED]
            for category in ("known_in_view", "known_all", *sorted(CATEGORIES)):
                if category == "known_in_view":
                    cohort = known_in_view
                elif category == "known_all":
                    cohort = known_all
                else:
                    cohort = [r for r in records if r["relation"] == category]
                results[category] = {"n": len(cohort), "outcomes": dict(Counter(r["outcome"] for r in cohort))}
            frame_cohort = [r for r in controls if camera in {"all", r["camera"]} and r["method"] == method]
            results["control_frames"] = {"n": len(frame_cohort),
                                          "board_candidates": sum(r["board_candidates"] for r in frame_cohort),
                                          "container_candidates": sum(r["container_candidates"] for r in frame_cohort),
                                          "food_boxes": sum(r["food_boxes"] for r in frame_cohort)}
            grouped[camera][method] = results
    return grouped


def diagnostic_manual_regions(label, cfg):
    board = label["visible_board_roi_xyxy"]
    container = label.get("manual_container_roi_xyxy")
    food = label["target_food_roi_xyxy"]
    support = label.get("manual_support_roi_xyxy")
    if food is None:
        return None
    boards, containers = [board] if board else [], [container] if container else []
    return {
        "label_id": label["label_id"], "relation": label["relation"], "case_type": label.get("case_type"),
        "manual_container_box_available": container is not None,
        "manual_whole_box_result": locate(food, boards, containers),
        "manual_food_box_local_result": local_support(food, boards, containers, cfg),
        "manual_support_region_result": locate(support, boards, containers) if support else None,
    }


def score():
    truth, manifest = verified_inputs()
    model = read(PREDICTIONS)
    cfg = read(PROTOCOL)
    assert model["stage"] == "complete" and model["manifest_sha256"] == sha(MANIFEST)
    keyframes = native_frames(truth)
    predicted = {(r["case"], r["frame"]): r.get("pixel_boxes") for r in model["rows"]}
    assert len(model["rows"]) == len(predicted) and set(predicted) == set(keyframes)
    empty = {"boards": [], "food": [], "containers": []}
    variants = cfg["ablation"]
    rows, state, controls, roi_diagnostics, miss_diagnostics, area_diagnostics = [], [], [], [], [], []
    groups, histories = targets_and_history(truth)
    for key, labels in sorted(groups.items()):
        video, frame = key
        previous = histories[key]
        previous_key = video, previous
        source = truth["sources"][video]
        camera = source["camera_in_reviewed_interval"]
        age = (frame - previous) / source["fps"]
        w, h = source["native_wh"]
        current_result, previous_result = predicted[key] or empty, predicted[previous_key] or empty
        boxes = [b for b in current_result["boards"] if usable(b, w, h, cfg["current"])]
        short_max = cfg["current"]["board_short_max_exclusive"]
        short_only_boxes = [b for b in current_result["boards"]
                            if min(b[2]-b[0], b[3]-b[1]) < short_max * min(w, h)]
        past = [b for b in previous_result["boards"] if usable(b, w, h, cfg["current"])]
        containers = current_result["containers"]
        ctx = past_context(keyframes[previous_key], keyframes[key], past[0] if len(past) == 1 else None,
                           age, cfg["history"], cfg["current"])
        state.append({"source": video, "frame": frame, "previous_frame": previous, "camera": camera,
                      "age_s": age, "current_usable_boards": boxes, "past_usable_boards": past,
                      "same_shot_human": labels[0]["history"]["same_shot"],
                      "same_board_support_human": labels[0]["history"]["same_board_support"], **ctx})
        proposals = [{"box": b, "score": 1.} for b in current_result["food"]]
        targets = [r for r in labels if r["target_food_roi_xyxy"]]
        matches = match(targets, proposals, "strict_iou")
        grouped_matches = match(targets, proposals, "grouped_roi")
        for label, selected, grouped_match in zip(targets, matches, grouped_matches, strict=True):
            gold_food = label["target_food_roi_xyxy"]
            have_board = bool(label["visible_board_roi_xyxy"])
            if selected is None or not boxes:
                evidence = {"label_id": label["label_id"], "relation": label["relation"], "camera": camera,
                            "food_matched": selected is not None, "n_food_proposals": len(proposals),
                            "max_food_iou": max((overlap(p["box"], gold_food)[0] for p in proposals), default=0.),
                            "grouped_food_match": grouped_match is not None,
                            "current_region_for_grouped_match": locate(proposals[grouped_match[0]]["box"], boxes,
                                                                      containers) if grouped_match else None,
                            "visible_board_annotated": have_board,
                            "raw_model_board_boxes": current_result["boards"], "usable_board_boxes": boxes}
                miss_diagnostics.append(evidence)
            if selected and short_only_boxes != boxes:
                food = proposals[selected[0]]["box"]
                reference = label["visible_board_roi_xyxy"]
                before, after = locate(food, boxes, containers), locate(food, short_only_boxes, containers)
                area_diagnostics.append({"label_id": label["label_id"], "relation": label["relation"],
                                         "best_raw_board_iou": max((overlap(b, reference)[0] for b in short_only_boxes),
                                                                   default=0.) if reference else None,
                                         "baseline": before, "drop_area_limit_keep_short_side": after})
            if label.get("manual_support_roi_xyxy") and selected:
                local = local_support(proposals[selected[0]]["box"], boxes, containers, cfg["local"])
                region = local["local_support_roi_xyxy"]
                annotated = label["manual_support_roi_xyxy"]
                roi_diagnostics.append({"label_id": label["label_id"], "camera": camera,
                                        "proxy_roi": region, "manual_roi": annotated,
                                        "iou": overlap(region, annotated)[0],
                                        "manual_support_coverage_by_proxy": overlap(region, annotated)[2]})
        spec = {"current_whole": (None, False), "current_local": (None, True),
                "history_raw_whole": (ctx["raw_board"], False),
                "history_aligned_whole": (ctx["aligned_board"], False),
                "history_gated_whole": (ctx["gated_board"], False),
                "history_gated_local": (ctx["gated_board"], True)}
        for method in variants:
            substitute, local = spec[method]
            boards = boxes or ([substitute] if substitute is not None else [])
            decisions = [assign(item["box"], boards, containers, local, cfg["local"]) for item in proposals]
            if not targets or all(r["relation"] in {"no_target", "no_board"} for r in labels):
                controls.append({"source": video, "frame": frame, "camera": camera, "method": method,
                                 "relations": sorted({r["relation"] for r in labels}), "food_boxes": len(decisions),
                                 "board_candidates": sum(d["location"] == "board_candidate" for d in decisions),
                                 "container_candidates": sum(d["location"] == "container_candidate" for d in decisions)})
            for label, selected in zip(targets, matches, strict=True):
                mark = decisions[selected[0]] if selected else {"location": "missing_food"}
                ref = label["visible_board_roi_xyxy"]
                history_iou = overlap(substitute, ref)[0] if ref and substitute else None
                rows.append({"label_id": label["label_id"], "source": video, "frame": frame, "camera": camera,
                             "relation": label["relation"], "case_type": label.get("case_type"),
                             "method": method, "matched_iou": selected[1] if selected else None, "decision": mark,
                             "history_used": substitute is not None and not boxes, "history_vs_truth_iou": history_iou,
                             "outcome": outcome(label, mark["location"])})
    baseline = {r["label_id"]: r["outcome"] for r in rows if r["method"] == "current_whole"}
    changes = [{"label_id": r["label_id"], "method": r["method"], "camera": r["camera"], "relation": r["relation"],
                "baseline": baseline[r["label_id"]], "new": r["outcome"]}
               for r in rows if r["outcome"] != baseline[r["label_id"]]]
    summary = stats(rows, controls, variants)
    manual_diagnostic = [audit for label in truth["labels"]
                         if (audit := diagnostic_manual_regions(label, cfg["local"])) is not None]
    result = {"protocol_sha256": sha(PROTOCOL), "truth_sha256": sha(TRUTH), "prediction_sha256": sha(PREDICTIONS),
              "motion_source_sha256": sha(HERE / "support_motion.py"), "rule_source_sha256": sha(HERE / "support_rules.py"),
              "parse_failures": [{"source": v, "frame": n} for (v, n), p in sorted(predicted.items()) if p is None],
              "median_qwen_seconds": median(r["elapsed_s"] for r in model["rows"]),
              "summary": summary, "paired_changes": changes, "evaluated_food_groups": rows,
              "history_audit": state, "controls": controls, "manual_support_overlap_audit": roi_diagnostics,
              "manual_regions_diagnostic_only": manual_diagnostic, "miss_diagnostics": miss_diagnostics,
              "posthoc_area_limit_diagnostics": area_diagnostics}
    write(SCORES, result)
    for c, methods in summary.items():
        for m, item in methods.items():
            print(c, m, item["known_in_view"], "offboard", item["off_board"], flush=True)
    print("pairs:", len(state), "changes:", len(changes), "parse failures:", len(result["parse_failures"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "qwen", "combine", "score"))
    cli.add_argument("--batch", choices=("fixed", "moving"), default="")
    cli.add_argument("parts", nargs="*", type=Path)
    args = cli.parse_args()
    if args.phase == "prepare":
        if not args.parts:
            cli.error("supply the preannotation files")
        prepare(args.parts, args.batch)
    elif args.phase == "qwen":
        run_qwen(args.batch)
    elif args.phase == "combine":
        if len(args.parts) != 2:
            cli.error("supply fixed and mobile preannotation files")
        combine(args.parts)
    else:
        score()


if __name__ == "__main__":
    main()
