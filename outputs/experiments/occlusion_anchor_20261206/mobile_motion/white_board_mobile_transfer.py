"""Apply the existing low-confidence association protocol to labeled primary white-board frames."""
import argparse
import json
from pathlib import Path

import cv2

from mobile_association import association, evaluate, load_registration_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/CodexProjects/board-misuse"))
    parser.add_argument("--labels", type=Path, required=True,
                        help="Normalized JSON with source_sha256 and visible-box labels")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    experiment = folder.parent
    registration_path = experiment.parent / "occlusion_rules_20261206/mobile/mobile_registration.py"
    reg = load_registration_module(registration_path)
    paths = {
        "prior_registration": registration_path,
        "association_script": folder / "mobile_association.py",
        "protocol": folder / "association_protocol.json",
        "keyframes_manifest": experiment / "keyframes_manifest.json",
        "transfer_yolo_cache": experiment / "transfer_yolo_raw.json",
        "primary_labels": args.labels,
    }
    plan = reg.read_json(paths["protocol"])
    manifest = reg.read_json(paths["keyframes_manifest"])
    cache = reg.read_json(paths["transfer_yolo_cache"])
    labels = reg.read_json(paths["primary_labels"])
    src = manifest["sets"]["white_board"]
    if labels["source_sha256"] != src["source_sha256"]:
        raise ValueError("White-board reference labels and video sources have different SHA-256")
    if cache["manifest_sha256"] != reg.hash_file(paths["keyframes_manifest"]):
        raise ValueError("Frozen transfer cache manifest SHA-256 mismatch")
    source = args.root / src["source"]
    if reg.hash_file(source) != src["source_sha256"]:
        raise ValueError("White-board video SHA-256 mismatch")

    normalized = [r for r in labels["labels"] if r["state"] == "present"]
    keys = src["detector_frame_numbers"]
    if not normalized or any(row["frame"] not in keys for row in normalized):
        raise ValueError("No white-board label anchors or label frame is not covered by transfer cache")
    frames = reg.decode_frames(source, keys)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(867)
    matrices, registration_quality = {}, []
    for i, end in enumerate(keys):
        for j in range(max(0, i-2), i):
            start = keys[j]
            # The development masks were scene-specific. Use the previous whole-image policy.
            matrix, quality = reg.fit_motion(frames[start], frames[end], "white_board", "whole_image", None)
            matrices[start, end] = matrix
            registration_quality.append({"prior_frame": start, "target_frame": end,
                                         "sample_steps": i-j, "quality": quality})

    decisions = []
    for model, stats in cache["models"].items():
        rows = stats["cases"]["white_board"]
        if [r["frame"] for r in rows] != keys:
            raise ValueError(f"Sample timeline mismatch for {model}")
        for confidence in plan["candidate_score_thresholds"]:
            settings = [(1, 1, plan["main_association_iou"], "image_coordinates")]
            settings.extend(
                (n, steps, overlap, mode)
                for n, steps in ((2, 1), (3, 1), (2, 2))
                for overlap in [plan["main_association_iou"], plan["sensitivity_association_iou"]]
                for mode in ("image_coordinates", "sift_strict", "sift_identity_fallback")
            )
            for count, max_steps, overlap, method in settings:
                conditions = dict(model=model, confidence=confidence, required_observations=count,
                                  max_lookback_steps=max_steps, association_iou=overlap, mode=method)
                outputs = association(reg, rows, src["width"], src["height"], confidence,
                                      plan["max_box_image_fraction_exclusive"], overlap, count, max_steps,
                                      matrices, method)
                scored = evaluate(reg, outputs, normalized, [], plan["evaluation_iou"])
                decisions.append({"setting": conditions, "metrics": scored,
                                  "emissions": {r: boxes for r, boxes in outputs.items() if boxes}})
                if confidence == .01 and overlap == .5:
                    info = scored["all"]
                    print(model, count, max_steps, method, f"{len(info['iou_hits'])}/{info['n']} correct; "
                          f"{len(info['reports'])}/{info['n']} reported")
    report = {
        "source_sha256": src["source_sha256"],
        "video_id": src["video_id"],
        "label_scope": "Primary board visible geometry only. Other objects are not scored as per-box false positives.",
        "adaptation": "Reuse development thresholds with whole-image SIFT here. The development clip's static regions are source-specific.",
        "inputs_sha256": {name: reg.hash_file(path) for name, path in paths.items()},
        "registration_quality": registration_quality,
        "decisions": decisions
    }
    (folder / "white_board_mobile_transfer.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
