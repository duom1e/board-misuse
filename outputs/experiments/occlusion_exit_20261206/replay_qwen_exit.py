"""Compare Qwen historical-box output policies across exit and shot changes."""
from pathlib import Path
from statistics import median
import math

from prepare_exit_frames import OUT, digest, write
from scene_exit_evidence import read


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def iou(a, b):
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap / (area(a) + area(b) - overlap) if area(a) + area(b) > overlap else 0


def decode_state(output, full_area, methods):
    if output is None:
        return "unscheduled", None
    if "parse_error" in output:
        return "parse_error", None
    boxes = output["pixel_boxes"]["boards"]
    clean = [box for box in boxes if 0 < area(box) < methods["max_anchor_image_fraction_exclusive"] * full_area]
    if not clean:
        return ("explicit_empty" if not boxes else "oversize"), None
    return "box", max(clean, key=area)


def policy_replay(flags, rows, schedule, outputs, methods, policy, n_reject):
    result = []
    frame_with_box, last_box = None, None
    frame_since = 0
    misses = 0
    for row in rows:
        frame = row["frame"]
        status, current = decode_state(outputs.get(frame) if frame in schedule else None, row["image_area"], methods)
        decision = []
        flags_now = flags[frame]
        if flags_now and policy in ("coarse_cut", "native_cut", "native_cut_empty"):
            if last_box is not None:
                decision += ["cut_cancelled_history"]
            last_box = None
            frame_with_box = None
        if current:
            frame_with_box, last_box = frame, current
            misses, frame_since = 0, 0
        elif last_box is not None:
            if status == "explicit_empty":
                misses += 1
            elif status != "unscheduled":
                misses = 0
            frame_since = 0 if row["valid_registration"] else frame_since + 1
            if (policy in ("explicit_empty", "native_cut_empty") and misses >= 1) or (
                policy == "two_motion_rejects" and frame_since >= n_reject
            ):
                decision += ["empty_answer_cancelled_history" if policy != "two_motion_rejects" else "motion_cancelled_history"]
                last_box = None
                frame_with_box = None
        if frame_with_box is not None and frame - frame_with_box > methods["history_seconds"] * row["fps"]:
            decision += ["history_expired"]
            last_box = None
            frame_with_box = None
        delivered = current if policy == "current_only" else last_box
        result.append({"frame": frame, "status": status, "box": delivered, "geometry_reference": row.get("ref"),
                       "joint_iou": iou(delivered, row["ref"]) if delivered and row.get("ref") else None,
                       "anchor_frame": frame_with_box if delivered else None, "decisions": decision})
    return result


def observed_rows(rows, interval):
    return [r for r in rows if interval[0] <= r["frame"] <= interval[1]]


def score(rows, truth, fps):
    before = observed_rows(rows, truth["confirmed_present_sample_span"])
    after = observed_rows(rows, truth["confirmed_absent_sample_span"])
    after_reported = [r["frame"] for r in after if r["box"] is not None]
    latest = max(after_reported, default=None)
    sustained_clear = next((r["frame"] for r in after if latest is None or r["frame"] > latest), None)
    if not after_reported:
        sample_lag = 0.0
    elif sustained_clear is None:
        sample_lag = None
    else:
        sample_lag = (sustained_clear - after[0]["frame"]) / fps
    geometry = [r for r in before if r["geometry_reference"] is not None]
    return {
        "present_frames": len(before),
        "present_frame_reported": sum(r["box"] is not None for r in before),
        "visible_geometry_labels": len(geometry),
        "geometry_iou50_hits": sum((r["joint_iou"] or 0) >= .5 for r in geometry),
        "absent_frames": len(after),
        "absent_reported_frames": after_reported,
        "first_scored_absent_frame": after[0]["frame"],
        "first_permanently_clear_sample_in_window": sustained_clear,
        "delay_from_first_scored_absent_s": sample_lag,
        "after_last_false_box_delay_from_event_original_timestamp_s": (
            (sustained_clear - truth["first_confirmed_exit_original_frame"]) / fps if sustained_clear is not None else None
        ),
    }


def serial_latency(schedule, rows, outputs):
    """Keep original frame times. One worker takes a new keyframe only when idle."""
    times = {r["frame"]: (r["frame"] - rows[0]["frame"]) / r["fps"] for r in rows}
    busy_until = -float("inf")
    jobs = []
    skipped = []
    for frame in schedule:
        t = times[frame]
        if t < busy_until:
            skipped.append(frame)
            continue
        step = outputs[frame]["elapsed_s"]
        busy_until = t + step
        jobs.append({"frame": frame, "available_at_s": busy_until, "age_on_delivery_s": step,
                     "arrives_within_clip": busy_until <= max(times.values())})
    return {"jobs": jobs, "busy_skipped": skipped,
            "jobs_within_one_second": sum(job["age_on_delivery_s"] <= 1 for job in jobs)}


def main():
    protocol_path, manifest_path = OUT / "exit_protocol.json", OUT / "frame_manifest.json"
    evidence_path, native_path = OUT / "scene_evidence.json", OUT / "native_cut_evidence.json"
    qwen_path, schedule_path = OUT / "qwen_exit_predictions.json", OUT / "qwen_exit_keyframes.json"
    old_labels_path = OUT.parent / "occlusion_rules_20261206/labels/first_person_board_labels.json"
    protocol, manifest = read(protocol_path), read(manifest_path)
    evidence, native, qwen, plan = map(read, (evidence_path, native_path, qwen_path, schedule_path))
    assert qwen["stage"] == "complete"
    assert evidence["frame_manifest_sha256"] == plan["frame_manifest_sha256"] == native["manifest_sha256"] == digest(manifest_path)
    assert evidence["exit_protocol_sha256"] == digest(protocol_path)
    assert qwen["manifest_sha256"] == digest(schedule_path)
    wood_labels = {row["frame"]: row["visible_bounding_box_xyxy"] for row in read(old_labels_path)["labels"]}
    final = {}
    for case, source in manifest["cases"].items():
        rows = []
        fps = source["fps"]
        features = evidence["cases"][case]
        wanted = [r["frame"] for r in source["rows"]]
        actual = [r["frame"] for r in features]
        assert wanted == actual
        from PIL import Image
        start_image = OUT / source["rows"][0]["file"]
        with Image.open(start_image) as im:
            image_area = im.width * im.height
        for r in features:
            rows.append({**r, "fps": fps, "image_area": image_area,
                         "ref": wood_labels.get(r["frame"]) if case == "wood_hold_cut" else None})
        cut_frames = [r["frame"] for r in native["cases"][case] if r["cut_candidate"]]
        native_flags = {f: any(f - protocol["decision_sample_step"] < c <= f for c in cut_frames) for f in wanted}
        coarse_flags = {r["frame"]: r["hard_cut"] for r in rows}
        outputs = {r["frame"]: r for r in qwen["rows"] if r["case"] == case}
        truth = protocol["visual_review"][case]
        final[case] = {"event_truth": truth, "schedules": {}, "native_cut_flags": cut_frames,
                      "coarse_cut_flags": [f for f, flag in coarse_flags.items() if flag]}
        for name, schedule in plan["sets"][case]["schedules"].items():
            per = {}
            for policy in ("current_only", "hold", "explicit_empty", "coarse_cut", "native_cut", "native_cut_empty", "two_motion_rejects"):
                flags = coarse_flags if policy == "coarse_cut" else native_flags
                trace = policy_replay(flags, rows, schedule, outputs, protocol, policy, protocol["motion"]["consecutive_registration_rejections"])
                per[policy] = {"metrics": score(trace, truth, fps), "trace": trace}
            final[case]["schedules"][name] = {"policies": per, "serial_qwen": serial_latency(schedule, rows, outputs)}
    durations = [row["elapsed_s"] for row in qwen["rows"]]
    provenance = {p.name: digest(p) for p in (protocol_path, manifest_path, evidence_path, native_path, qwen_path, schedule_path, old_labels_path)}
    write(OUT / "exit_replay.json", {"inputs_sha256": provenance, "cases": final,
          "model_wall_time": {"queries": len(durations), "min_s": min(durations), "median_s": median(durations),
                              "max_s": max(durations), "within_1s": sum(t <= 1 for t in durations)}})
    for key, case in final.items():
        for name, schedule in case["schedules"].items():
            print(key, name, {k: (v["metrics"]["present_frame_reported"],
                                   len(v["metrics"]["absent_reported_frames"]),
                                   v["metrics"]["delay_from_first_scored_absent_s"])
                              for k, v in schedule["policies"].items()})


if __name__ == "__main__":
    main()
