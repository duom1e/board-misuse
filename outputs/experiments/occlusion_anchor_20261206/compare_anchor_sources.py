"""Evaluate scheduled keyframe anchors, then replay raw and aligned history."""
import argparse
import importlib.util
from pathlib import Path

from prepare_keyframes import EXPERIMENTS, OUT, ROOT, decode, digest, read, write

PREVIOUS = EXPERIMENTS / "occlusion_rules_20261206"
OLD = EXPERIMENTS / "occlusion_events_20261205"


def load_motion():
    module_path = PREVIOUS / "mobile/mobile_registration.py"
    spec = importlib.util.spec_from_file_location("previous_registration", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def primary(row, method, area, reg):
    if method == "qwen4b":
        valid = [b for b in row.get("pixel_boxes", {}).get("boards", []) if reg.area(b) < area * .60]
        return max(valid, key=reg.area, default=None)
    conf = .01 if method == "candidate_cache_low" else .25
    admitted = [box for box in row.get("raw", []) if box["score"] >= conf and reg.area(box["xyxy"]) < area * .60]
    winner = max(admitted, key=lambda b: b["score"], default=None)
    return winner["xyxy"] if winner else None


def summarize(rows, name):
    return {
        "n": len(rows),
        "reports": sum(row[name]["box"] is not None for row in rows),
        "located": sum((row[name]["iou"] or 0) >= .50 for row in rows),
        "no_output_frames": [row["frame"] for row in rows if row[name]["box"] is None],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--white-labels", required=True, type=Path)
    args = parser.parse_args()
    reg = load_motion()
    p = OUT / "keyframes_manifest.json"
    q = OUT / "qwen4b_anchor_replay.json"
    t = OUT / "transfer_yolo_raw.json"
    w = PREVIOUS / "labels/first_person_board_labels.json"
    cache = OLD / "frozen_yolo_replay.json"
    default = PREVIOUS / "two_frozen_weights.json"
    manifest = read(p)
    qwen = read(q)
    assert qwen["stage"] == "complete" and qwen["manifest_sha256"] == digest(p)
    transfer = read(t)
    assert transfer["manifest_sha256"] == digest(p)
    joined_labels = {"wood_board": read(w), "white_board": read(args.white_labels)}
    with_model = {"qwen4b": {}, "candidate": {}, "default": {}}
    for row in qwen["rows"]:
        group = with_model["qwen4b"].setdefault(row["case"], {})
        group[row["frame"]] = row
    for method in ("candidate", "default"):
        original = read(cache)["cases"] if method == "candidate" else read(default)["default_predictions"]
        for key, rows in {"wood_board": original["mobile_partial"], "potato_out_of_view": original["mobile_pan"],
                          **transfer["models"][method]["cases"]}.items():
            with_model[method][key] = {r["frame"]: r for r in rows}
    with_model["candidate_cache_low"] = with_model["candidate"]
    result = {}
    for case, case_info in manifest["sets"].items():
        absent = set(case_info["confirmed_no_board_at"])
        references = {}
        if case in joined_labels:
            labels = joined_labels[case]
            assert labels["source_sha256"] == case_info["source_sha256"]
            references = {row["frame"]: row["visible_bounding_box_xyxy"] for row in labels["labels"]
                          if row["state"] == "present" and row["visible_bounding_box_xyxy"]}
        scheduled = [row["frame"] for row in case_info["keyframes"]]
        key_rows = []
        methods = ("default", "candidate", "candidate_cache_low", "qwen4b", "qwen_then_low")
        area = case_info["width"] * case_info["height"]
        def anchor_at(method, frame):
            if method == "qwen_then_low":
                return anchor_at("qwen4b", frame) or anchor_at("candidate_cache_low", frame)
            return primary(with_model[method][case][frame], method, area, reg)
        for frame in scheduled:
            if frame not in references and frame not in absent:
                continue
            row = {"frame": frame, "board_present": frame in references, "reference": references.get(frame), "methods": {}}
            for m in methods:
                anchor = anchor_at(m, frame)
                row["methods"][m] = {"box": anchor,
                    "iou": reg.iou(anchor, references[frame]) if anchor is not None and frame in references else None}
            key_rows.append(row)
        key_summary = {}
        for method in methods:
            key_summary[method] = {
                "positive_n": sum(r["board_present"] for r in key_rows),
                "positive_located": sum((r["methods"][method]["iou"] or 0) >= .50 for r in key_rows),
                "negative_n": sum(not r["board_present"] for r in key_rows),
                "negative_reports": [r["frame"] for r in key_rows if not r["board_present"] and r["methods"][method]["box"] is not None],
            }
        result[case] = {"keyframes": key_rows, "keyframe_summary": key_summary}
        if not references:
            continue
        video = ROOT / case_info["source"]
        assert digest(video) == case_info["source_sha256"]
        width, height, fps, images = decode(video, set(references) | set(scheduled))
        gap_rows = {m: [] for m in methods}
        for frame, reference in sorted(references.items()):
            if frame in scheduled:
                continue
            earlier = [f for f in scheduled if 0 < frame - f <= fps]
            if not earlier:
                continue
            at = max(earlier)
            matrix, reg_quality = reg.fit_motion(images[at], images[frame], "mobile_partial", "whole_image", None)
            for method in methods:
                anchor = anchor_at(method, at)
                shifted = None
                if anchor is not None and reg_quality["accepted"]:
                    shifted = reg.project(anchor, matrix, width, height)
                    if reg.area(shifted) >= .60 * area or reg.area(shifted) == 0:
                        shifted = None
                gap_rows[method].append({
                    "frame": frame, "anchor_frame": at, "anchor": anchor,
                    "motion_accepted": reg_quality["accepted"], "motion_rejected_reason": reg_quality["reject"],
                    "same_xy": {"box": anchor, "iou": reg.iou(anchor, reference) if anchor is not None else None},
                    "compensated": {"box": shifted, "iou": reg.iou(shifted, reference) if shifted is not None else None},
                    "compensated_or_same_xy": {"box": shifted if shifted is not None else anchor,
                        "iou": reg.iou(shifted if shifted is not None else anchor, reference) if anchor is not None else None},
                    "same_xy_if_motion_accepted": {"box": anchor if shifted else None,
                                                  "iou": reg.iou(anchor, reference) if shifted is not None else None},
                })
        result[case]["other_frames"] = gap_rows
        result[case]["other_frames_summary"] = {m: {name: summarize(rows, name) for name in (
            "same_xy", "compensated", "same_xy_if_motion_accepted", "compensated_or_same_xy")} for m, rows in gap_rows.items()}
    write(OUT / "anchor_source_comparison.json", {
        "provenance_sha256": {f.name: digest(f) for f in (p, q, t, w, args.white_labels, cache, default)},
        "rules": {"primary": "Largest admitted Qwen box; highest-score admitted YOLO box. Only most recent scheduled keyframe carries forward.",
                  "single_frame": "Area <60% used by every strategy. IoU >= .50. No camera motion in keyframe scoring.",
                  "movement": "Same prior SIFT whole-image quality thresholds. Rejection-only and identity fallback are separate variants.",
                  "exploratory": "Qwen then low-threshold YOLO and identity fallback were added after standalone results. They are post-hoc, not new operating points.",
                  "anchor_interval": "One second, fixed before inference; score intermediate labeled frames independently."},
        "formats_with_parse_error": [row for row in qwen["rows"] if "parse_error" in row],
        "cases": result,
    })
    for key, values in result.items():
        print(key, values["keyframe_summary"])
        for method, stats in values.get("other_frames_summary", {}).items():
            print(method, {name: (r["located"], r["n"]) for name, r in stats.items()})


if __name__ == "__main__":
    main()
