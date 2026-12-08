"""Replay pre-calibrated counter evidence using one or several disjoint image regions."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parents[1] / "occlusion_rules_20261206" / "fixed"
sys.path.insert(0, str(LEGACY))

from fixed_replay import assess_sample, cohorts, count_replay, load_json, patch_features, probe_coverage, rgb_image, sha256


def estimate_reference(frames, calibrations, patch):
    samples = [patch_features(frames[f], patch) for f in calibrations]
    return np.median(np.vstack([data for data, _ in samples]), axis=0), float(np.median([q for _, q in samples]))


def observe_regions(frames, frame_numbers, probes, reference, thresholds, ready_from):
    samples = []
    for frame in frame_numbers:
        details = [assess_sample(frames[frame], reference, p, thresholds) for p in probes]
        samples.append({
            "frame": frame,
            "calibration_available": frame >= ready_from,
            "patches": details,
        })
    return samples


def replay(samples, predictions, fps, probes, thresholds, indices, votes):
    remembered = []
    last_seen = None
    runs = [0] * len(probes)
    rows = []
    for sample in samples:
        frame = sample["frame"]
        current = predictions.get(frame, [])
        for i, detail in enumerate(sample["patches"]):
            eligible = sample["calibration_available"] and detail["instant_clear"]
            runs[i] = runs[i] + 1 if eligible else 0
        confirmed = [i for i in indices if runs[i] >= thresholds["confirm_consecutive_samples"]]
        if current:
            last_seen = frame
            remembered = current
        holding = not current and last_seen is not None and frame - last_seen <= fps * thresholds["hold_seconds"]
        cleared = []
        if holding and len(confirmed) >= votes:
            for box in remembered:
                overlap_votes = sum(
                    probe_coverage(box["xyxy"], probes[i]) >= thresholds["min_probe_covered_by_history_box"]
                    for i in confirmed
                )
                if overlap_votes >= votes:
                    cleared.append(box)
            remembered = [box for box in remembered if box not in cleared]
        rows.append({
            "frame": frame,
            "time_s": frame / fps,
            "confirmed_patches": confirmed,
            "confirmed_empty": len(confirmed) >= votes,
            "from_frame": last_seen if current or (holding and remembered) else None,
            "cleared_by_visual_rule": cleared,
            "emitted": current if current else remembered if holding else [],
        })
    return rows


def test_policies(samples, predictions, fps, probes, thresholds, configs, camera, old_x, with_rows=False):
    results = {}
    for name, votes in configs.items():
        region_ids = (0,) if name == "one_region" else range(len(probes))
        if name == "one_second":
            region_ids = ()
        rows = replay(samples, predictions, fps, probes, thresholds, region_ids, votes)
        data = {"metrics": count_replay(rows, camera, probes[0], thresholds, old_x)}
        if with_rows:
            data["rows"] = rows
        results[name] = data
    return results


def tile_steel(image, boxes, reference_patch):
    a, b, x, y = reference_patch
    texture = image[b:y, a:x].copy()
    out = image.copy()
    for a, b, x, y in boxes:
        out[b:y, a:x] = cv2.resize(texture, (x-a, y-b), interpolation=cv2.INTER_LINEAR)
    return out


def synthetic_checks(frames, numbers, probes, same_camera, thresholds, protocol, config, preds, fps, old_x):
    input_reference = estimate_reference(frames, [config["calibration_frame"]], same_camera["reference_patch_xyxy"])
    masked = {f: boxes for f, boxes in preds.items() if f <= config["mask_predictions_after_frame"]}
    challenges = {
        "same_pixels_in_legacy_probe": [probes[0]],
        "same_pixels_in_first_two_probes": probes[:2],
        "same_pixels_in_all_three_probes": probes[:3],
        "one_contiguous_steel_like_overlay": [config["contiguous_overlay_xyxy"]],
    }
    for count in config["tile_counts"]:
        for indices in itertools.combinations(range(len(probes)), count):
            if indices in {(0,), (0, 1), (0, 1, 2)}:
                continue
            name = "same_pixels_in_probes_" + "_".join(str(i + 1) for i in indices)
            challenges[name] = [probes[i] for i in indices]
    outcomes = {}
    example = None
    for name, boxes in challenges.items():
        modified = frames.copy()
        for frame in config["altered_frames"]:
            modified[frame] = tile_steel(frames[frame], boxes, same_camera["reference_patch_xyxy"])
        if name == "same_pixels_in_legacy_probe":
            example = modified[max(config["altered_frames"])]
        samples = observe_regions(modified, numbers, probes, input_reference, thresholds, config["calibration_frame"])
        evaluated = test_policies(samples, masked, fps, probes, thresholds, protocol, same_camera, old_x)
        metrics = {p: r["metrics"]["old_board_present"] for p, r in evaluated.items()}
        outcomes[name] = {
            "injected_regions": boxes,
            "patch_score_on_altered_frames": [row for row in samples if row["frame"] in config["altered_frames"]],
            "false_clear_frames": {p: r["visual_clear_events"] for p, r in metrics.items()},
        }
    return outcomes, example


def make_figure(assets, target, probes):
    entries = [
        ("案板原位", assets["old"], None),
        ("真实露出空台", assets["moved"], None),
        ("仅第 1 区注入钢台纹理", assets["sim"], "合成压力测试"),
    ]
    colors = ("#ffad36", "#5bf495", "#55b8ff")
    sheet = Image.new("RGB", (1296, 315), "#eef3f7")
    canvas = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    for i, (title, bgr, note) in enumerate(entries):
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        annotator = ImageDraw.Draw(im)
        for j, (box, color) in enumerate(zip(probes, colors), 1):
            annotator.rectangle(box, outline=color, width=5)
            annotator.text((box[0]+5, box[1]+5), str(j), font=font, fill=color, stroke_fill="#203747", stroke_width=1)
        im.thumbnail((414,245))
        x = 12+i*430
        canvas.text((x,9), title, font=font, fill="#163245")
        sheet.paste(im, (x, 37))
        if note:
            canvas.text((x, 277), note, font=font, fill="#425568")
    sheet.save(target, quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/CodexProjects/board-misuse"))
    root = parser.parse_args().root
    protocol_path = HERE / "multi_protocol.json"
    old_protocol_path = LEGACY / "protocol.json"
    protocol = load_json(protocol_path)
    old_protocol = load_json(old_protocol_path)
    thresholds = old_protocol["thresholds"]
    policies = protocol["required_votes"] | {"one_second": 1}
    prior = root / "outputs" / "experiments" / "occlusion_events_20261205"
    cached_path = prior / "frozen_yolo_replay.json"
    supp_path = prior / "supplemental_replay.json"
    label_path = prior / "replay_labels.json"
    cached = load_json(cached_path)
    supplement = load_json(supp_path)
    assert cached["labels_sha256"] == sha256(label_path)
    assert supplement["primary_replay_sha256"] == sha256(cached_path)
    sources = {source["id"]: source for source in load_json(prior / "source_anchors.json")}
    sources["fixed_partial"] = load_json(prior / "fixed_partial_source.json")
    observations = {"fixed_shift": cached["cases"]["fixed_shift"],
                    "fixed_partial": supplement["fixed_partial"]["predictions"]}
    old_x = load_json(label_path)["fixed_shift"]["old_only_center_x_min"]
    result = {
        "opencv": cv2.__version__,
        "input_hashes": {p.name: sha256(p) for p in (protocol_path, old_protocol_path, cached_path, supp_path, label_path)},
        "model_sha256": cached["model_sha256"],
        "cases": {},
    }
    for case, rows in observations.items():
        cfg = old_protocol[case]
        source = sources[case]
        numbers = [r["frame"] for r in rows]
        frame_ids = set(numbers) | set(cfg["calibration_frames"])
        fps, frames = rgb_image(root / source["source"], frame_ids, source["sha256"])
        assert fps == source["fps"]
        probes = [cfg["probe_patch_xyxy"], *protocol["additional_probes_xyxy"][case]]
        reference = estimate_reference(frames, cfg["calibration_frames"], cfg["reference_patch_xyxy"])
        ready = max(cfg["calibration_frames"])
        samples = observe_regions(frames, numbers, probes, reference, thresholds, ready)
        predictions = cohorts(case, cfg, rows)
        summary = {name: test_policies(samples, detections, fps, probes, thresholds, policies, cfg, old_x, True)
                   for name, detections in predictions.items()}
        variants = []
        for radius, run in itertools.product(protocol["sensitivity"]["chroma_radius_lab8"],
                                             protocol["sensitivity"]["confirm_consecutive_samples"]):
            changed = thresholds | {"chroma_radius_lab8": radius, "confirm_consecutive_samples": run}
            scores = observe_regions(frames, numbers, probes, reference, changed, ready)
            variants.append({
                "radius": radius, "run": run,
                "policies": test_policies(scores, predictions["controlled_dropout"], fps, probes, changed, policies, cfg, old_x),
            })
        branch = {
            "source_id": source["video_id"], "video_sha256": source["sha256"], "reference": {"xyxy": cfg["reference_patch_xyxy"],
            "frames": cfg["calibration_frames"], "lab": reference[0].tolist(), "texture": reference[1]},
            "probes": probes, "samples": samples, "natural_and_controlled": summary, "sensitivity": variants,
        }
        if case == "fixed_shift":
            branch["synthetic"], simulated = synthetic_checks(
                frames, numbers, probes, cfg, thresholds, policies, protocol["synthetic"], predictions["natural"], fps, old_x
            )
            make_figure({"old": frames[750], "moved": frames[775], "sim": simulated},
                        HERE / "固定机位多区域压力对照.jpg", probes)
        result["cases"][case] = branch
    (HERE / "fixed_multi_region_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for case, branch in result["cases"].items():
        for condition, group in branch["natural_and_controlled"].items():
            print(case, condition, {p: q["metrics"] for p, q in group.items()})
        if "synthetic" in branch:
            print(case, "synthetic", {p: q["false_clear_frames"] for p, q in branch["synthetic"].items()})


if __name__ == "__main__":
    main()
