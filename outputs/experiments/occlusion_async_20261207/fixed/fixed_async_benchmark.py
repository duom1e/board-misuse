"""Reproduce delayed-positive diagnostics on fixed views using frozen inputs."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
RULES = EXP / "occlusion_rules_20261206" / "fixed" / "protocol.json"
ANCHOR = EXP / "occlusion_anchor_20261206" / "fixed" / "fixed_multi_region_results.json"
EXIT = EXP / "occlusion_exit_20261206"
ONLINE = EXP / "occlusion_online_20261207"
PROTOCOL = HERE / "protocol.json"
POLICIES = {
    "yolo_hold_only": ("one_second", "none"),
    "yolo_counter_only": ("two_of_three", "none"),
    "counter_plus_arrival_ttl": ("two_of_three", "arrival"),
    "counter_plus_capture_ttl": ("two_of_three", "capture"),
    "counter_plus_capture_ttl_and_vacancy": ("two_of_three", "capture_vacancy"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def overlap_probe(box, probe):
    overlap = [max(box[0], probe[0]), max(box[1], probe[1]), min(box[2], probe[2]), min(box[3], probe[3])]
    return area(overlap) / area(probe)


def replay(clip, case_cfg, rule, fps, scenario, delay, policy):
    base, rule_type = POLICIES[policy]
    selected = clip["natural_and_controlled"][scenario]
    base_rows = selected[base]["rows"]
    evidence = {r["frame"]: r["confirmed_patches"] for r in selected["two_of_three"]["rows"]}
    captured = case_cfg["capture_frame"]
    arrives = captured + round(fps * delay)
    assert any(row["frame"] == captured for row in base_rows)
    assert any(row["frame"] == arrives for row in base_rows)
    if case_cfg["id"] == "fixed_shift":
        src = next(row for row in clip["natural_and_controlled"]["natural"]["one_second"]["rows"] if row["frame"] == captured)
        proposal = max(src["emitted"], key=lambda box: box["score"])["xyxy"]
    else:
        proposal = rule["preexisting_retention_seed"]
    assert overlap_probe(proposal, clip["probes"][0]) >= rule["empty_patch_overlap"]
    valid_until = (arrives if rule_type == "arrival" else captured) + round(fps * rule["history_seconds"])
    active = False
    status = "no_reply_policy" if rule_type == "none" else "not_arrived"
    first_matching_vacancy = None
    results = []
    for row in base_rows:
        frame = row["frame"]
        if frame >= captured and first_matching_vacancy is None:
            votes = sum(overlap_probe(proposal, clip["probes"][i]) >= rule["empty_patch_overlap"]
                        for i in evidence[frame])
            if votes >= rule["empty_patch_votes"]:
                first_matching_vacancy = frame
        if frame == arrives and rule_type != "none":
            if frame > valid_until:
                status = "rejected_capture_expired"
            elif rule_type == "capture_vacancy" and first_matching_vacancy is not None:
                status = "rejected_roi_vacated"
            else:
                active = True
                status = "accepted"
        if active and (frame > valid_until or (rule_type == "capture_vacancy" and first_matching_vacancy is not None)):
            active = False
        use_reply = active and not row["emitted"]
        boxes = [proposal] if use_reply else [box["xyxy"] for box in row["emitted"]]
        results.append({
            "frame": frame,
            "qwen_surrogate_emitted": use_reply,
            "emitted_boxes_xyxy": boxes,
            "roi_reported": any(overlap_probe(box, clip["probes"][0]) >= rule["empty_patch_overlap"] for box in boxes),
        })
    evaluation = {}
    for label, (start, end) in case_cfg["roi_truth_windows"].items():
        cohort = [row for row in results if start <= row["frame"] <= end]
        evaluation[label] = {
            "n": len(cohort),
            "roi_reported_frames": [row["frame"] for row in cohort if row["roi_reported"]],
            "synthetic_qwen_frames": [row["frame"] for row in cohort if row["qwen_surrogate_emitted"]],
        }
    return {
        "capture": captured, "arrival": arrives, "capture_to_arrival_s": delay,
        "box_xyxy": proposal, "reply_status": status, "expiry_frame_inclusive": valid_until if rule_type != "none" else None,
        "first_roi_counterevidence_at_or_after_capture": first_matching_vacancy,
        "evaluation": evaluation, "trace": results,
    }


def summarize_steel(rule):
    paths = {
        "labels": EXIT / "transfer" / "steel_bowl_board_presence.json",
        "yolo": EXIT / "frozen_yolo_exit.json",
        "4b_full": EXIT / "supplement_qwen_predictions.json",
        "2b_paired": ONLINE / "qwen_2b_comparison.json",
        "4b_compact": ONLINE / "qwen_4b_comparison.json",
    }
    labels = read(paths["labels"])
    frames = {row["frame"]: row for row in labels["labels"]}
    fps = labels["fps"]
    width, height = labels["width"], labels["height"]
    def joint(box):
        return (area(box) < rule["localization_max_area_exclusive"] * width * height
                and min(box[2] - box[0], box[3] - box[1]) / min(width, height)
                < rule["localization_max_short_side_exclusive"])
    yolo = {}
    for model, doc in read(paths["yolo"])["models"].items():
        clip = doc["clips"]["steel"]
        assert clip["video_sha256"] == labels["source_sha256"]
        assert set(frames) == {row["frame"] for row in clip["rows"]}
        by_condition = {}
        for row in clip["rows"]:
            f = row["frame"]
            det = [b["xyxy"] for b in row["boxes"] if b["score"] >= rule["detector_confidence"]]
            condition = frames[f]["condition"]
            bucket = by_condition.setdefault(condition, {"n": 0, "reported": 0, "joint_guard_retained": 0})
            bucket["n"] += 1
            bucket["reported"] += bool(det)
            bucket["joint_guard_retained"] += any(joint(b) for b in det)
        yolo[model] = by_condition
    qwen = {}
    for setup in ("4b_full", "2b_paired", "4b_compact"):
        source = read(paths[setup])
        assert source["stage"] == "complete"
        for row in source["rows"]:
            if row["case"] != "real_steel_occluder_review":
                continue
            mode = "2b_" + row["mode"] if setup == "2b_paired" else setup
            boxes = row.get("boards", row.get("pixel_boxes", {}).get("boards", []))
            arrival = row["frame"] + row["elapsed_s"] * fps
            age_ok = row["elapsed_s"] <= rule["history_seconds"]
            record = {
                "capture_frame": row["frame"], "arrival_frame_float": round(arrival, 3),
                "arrival_before_window_end": arrival <= max(frames), "duration_s": row["elapsed_s"],
                "within_capture_age": age_ok, "parsed": "parse_error" not in row, "boxes_xyxy": boxes,
                "reported": bool(boxes), "joint_guard_retained": any(joint(box) for box in boxes),
                "eligible_as_current_location": arrival <= max(frames) and age_ok and any(joint(box) for box in boxes),
            }
            qwen.setdefault(mode, []).append(record)
    return {"source_video": labels["source_video_id"], "labels": len(frames), "raw_yolo": yolo, "qwen": qwen,
            "files_sha256": {key: sha(path) for key, path in paths.items()}}


def main():
    clip = read(ANCHOR)["cases"]
    config = read(PROTOCOL)
    config["preexisting_retention_seed"] = read(RULES)["fixed_partial"]["manual_seed_history_box_xyxy"]
    by_case = {}
    for key, fps in (("shift", 25), ("retained", 30)):
        v = config[key]
        by_case[key] = {
            scene: {
                str(delay): {policy: replay(clip[v["id"]], v, config, fps, scene, delay, policy) for policy in POLICIES}
                for delay in config["delays_seconds"]}
            for scene in ("natural", "controlled_dropout")}
    output = {
        "inputs_sha256": {p.name: sha(p) for p in (RULES, ANCHOR, PROTOCOL)},
        "description": "Each scenario contains one guaranteed delayed positive surrogate, scored on original image/time traces. All async additions are explicitly synthetic. One matched counterevidence watermark blocks earlier delayed boxes until a new post-watermark capture. ROI vacating is not physical global absence.",
        "fixed_replay": by_case, "real_steel_bowl": summarize_steel(config),
    }
    (HERE / "fixed_async_benchmark.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for case, scenes in by_case.items():
        for scene, latency in scenes.items():
            for delay, policies in latency.items():
                print(case, scene, delay, {p: {k: len(v["roi_reported_frames"]) for k, v in t["evaluation"].items()}
                                           for p, t in policies.items()})


if __name__ == "__main__":
    main()
