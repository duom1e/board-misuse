"""Run causal 5-Hz low-confidence association ablations on frozen detections."""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2


def load_registration_module(path):
    spec = importlib.util.spec_from_file_location("prior_mobile_registration", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def association(reg, rows, width, height, pred_threshold, area_limit, association_iou,
                observations, step_limit, motion, method):
    """Link through earlier observations, with no carry-forward output."""
    history = []
    out = {}
    for row in rows:
        frame = row["frame"]
        previous = history[-step_limit:]
        admitted = [
            c for c in row["raw"]
            if c["score"] + 1e-8 >= pred_threshold and
            0 < reg.area(c["xyxy"]) < width * height * area_limit
        ]
        references = []
        for prev_frame, prev in previous:
            if observations == 1:
                break
            matrix = motion[(prev_frame, frame)]
            if method == "sift_strict" and matrix is None:
                continue
            for candidate in prev:
                xyxy = candidate["xyxy"]
                if method != "image_coordinates" and matrix is not None:
                    xyxy = reg.project(xyxy, matrix, width, height)
                if reg.area(xyxy) > 0:
                    references.append((prev_frame, candidate, xyxy))

        tracked = []
        for candidate in admitted:
            matches = []
            for prev_frame, prev, ref_box in references:
                overlap = reg.iou(candidate["xyxy"], ref_box)
                if overlap >= association_iou:
                    matches.append((prev["observations"], overlap, prev_frame, prev["xyxy"]))
            if matches:
                length, overlap, prev_frame, prev_box = max(matches)
                tracked.append({**candidate, "observations": length + 1, "assoc_iou": overlap,
                                "preceding_frame": prev_frame, "preceding_xyxy": prev_box})
            else:
                tracked.append({**candidate, "observations": 1})
        out[frame] = [c for c in tracked if c["observations"] >= observations]
        history.append((frame, tracked))
    return out


def evaluate(reg, outputs, labels, exit_frames, threshold):
    scored = {}
    if labels:
        groups = {
            "all": labels,
            "edge_truncated": [row for row in labels if row["edge_truncation"]],
            "untruncated": [row for row in labels if not row["edge_truncation"]],
        }
        for group, references in groups.items():
            overlaps, reports = {}, []
            for row in references:
                frame = row["frame"]
                boxes = outputs[frame]
                if boxes:
                    reports.append(frame)
                overlaps[frame] = max(
                    (reg.iou(c["xyxy"], row["visible_bounding_box_xyxy"]) for c in boxes), default=0)
            scored[group] = {
                "n": len(references), "reports": reports,
                "iou_hits": [frame for frame, score in overlaps.items() if score >= threshold],
                "iou_by_frame": overlaps
            }
    else:
        scored["confirmed_out_of_view"] = {
            "n": len(exit_frames),
            "reported_frames": [frame for frame in exit_frames if outputs[frame]]
        }
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/CodexProjects/board-misuse"))
    parser.add_argument('--whole-image', action='store_true', help='Run the same gates without scene-specific masks.')
    args = parser.parse_args()
    registration_mode = 'whole_image' if args.whole_image else 'static_regions'
    root = args.root.resolve()
    folder = Path(__file__).resolve().parent
    experiments = folder.parents[1]
    source_dir = experiments / "occlusion_events_20261205"
    prev = experiments / "occlusion_rules_20261206"
    files = {
        "prior_registration": prev / "mobile/mobile_registration.py",
        "source_anchors": source_dir / "source_anchors.json",
        "frozen_replay": source_dir / "frozen_yolo_replay.json",
        "default_replay": prev / "two_frozen_weights.json",
        "mobile_labels": prev / "labels/first_person_board_labels.json",
        "exit_labels": source_dir / "replay_labels.json",
        "protocol": folder / "association_protocol.json",
    }
    reg = load_registration_module(files["prior_registration"])
    inputs = {name: reg.read_json(file) for name, file in files.items()
              if name != "prior_registration"}
    plan = inputs["protocol"]
    cases = {row["id"]: row for row in inputs["source_anchors"]}
    input_rows = {
        "candidate": inputs["frozen_replay"]["cases"],
        "default": inputs["default_replay"]["default_predictions"]
    }
    positive = [item for item in inputs["mobile_labels"]["labels"] if item["state"] == "present"]
    negative = inputs["exit_labels"]["mobile_pan"]["no_board_frames"]
    cv2.setRNGSeed(867)
    cv2.setNumThreads(1)

    quality_checks = {}
    paired_matrices = {}
    for case in plan["clips"]:
        src = cases[case]
        keys = [r["frame"] for r in input_rows["candidate"][case]]
        if keys != [r["frame"] for r in input_rows["default"][case]]:
            raise ValueError(f"Mismatched sample timeline for {case}")
        source = root / src["source"]
        if reg.hash_file(source) != src["sha256"]:
            raise ValueError(f"Source SHA-256 mismatch for {source}")
        frames = reg.decode_frames(source, keys)
        candidate_matrices = {}
        stats = []
        for i, end in enumerate(keys):
            for start in keys[max(0, i-2):i]:
                shift, quality = reg.fit_motion(frames[start], frames[end], case, registration_mode, None)
                candidate_matrices[(start, end)] = shift
                stats.append({"prior_frame": start, "target_frame": end, "sample_steps": keys.index(end) - keys.index(start),
                              "quality": quality})
        quality_checks[case] = stats
        paired_matrices[case] = candidate_matrices

    combo = [(count, 1) for count in plan["adjacent_required_observations"]] + [(2, 2)]
    decisions = []
    for model, windows in input_rows.items():
        for confidence in plan["candidate_score_thresholds"]:
            settings = [(1, 1, plan["main_association_iou"], "image_coordinates")]
            settings.extend(
                (count, max_steps, overlap, method)
                for count, max_steps in combo
                for overlap in [plan["main_association_iou"], plan["sensitivity_association_iou"]]
                for method in ("image_coordinates", "sift_strict", "sift_identity_fallback")
            )
            for count, max_steps, overlap, method in settings:
                conditions = dict(model=model, confidence=confidence, required_observations=count,
                                  max_lookback_steps=max_steps, association_iou=overlap, mode=method)
                per_case = {}
                for case in plan["clips"]:
                    labels = positive if case == "mobile_partial" else []
                    exits = negative if case == "mobile_pan" else []
                    src = cases[case]
                    out = association(reg, windows[case], src["width"], src["height"], confidence,
                                      plan["max_box_image_fraction_exclusive"], overlap, count, max_steps,
                                      paired_matrices[case], method)
                    per_case[case] = {
                        "metrics": evaluate(reg, out, labels, exits, plan["evaluation_iou"]),
                        "emissions": {frame: boxes for frame, boxes in out.items() if boxes}
                    }
                decisions.append({"setting": conditions, "results": per_case})
    result = {
        "format": plan["schema"],
        "opencv": cv2.__version__,
        "sha256": {name: reg.hash_file(file) for name, file in files.items()},
        "video_sha256": {case: cases[case]["sha256"] for case in plan["clips"]},
        "plan": plan, "registration_frame_mask_mode": registration_mode, "registration_quality": quality_checks, "decisions": decisions,
    }
    result_name = 'mobile_association_whole_image.json' if args.whole_image else 'mobile_association.json'
    (folder / result_name).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for row in decisions:
        p = row["setting"]
        if p["confidence"] == 0.25 or p["association_iou"] != 0.50:
            continue
        plus = row["results"]["mobile_partial"]["metrics"]["all"]
        minus = row["results"]["mobile_pan"]["metrics"]["confirmed_out_of_view"]
        print(p["model"], p["confidence"], p["required_observations"], p["max_lookback_steps"], p["mode"],
              f"{len(plus['iou_hits'])}/{plus['n']} localizations, {len(minus['reported_frames'])}/{minus['n']} false reports")


if __name__ == "__main__":
    main()
