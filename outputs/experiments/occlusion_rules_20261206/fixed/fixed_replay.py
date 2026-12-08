"""Replay the fixed-camera counter-evidence diagnostic using cached YOLO predictions."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def probe_coverage(box, probe):
    x1, y1, x2, y2 = box
    intersection = (max(x1, probe[0]), max(y1, probe[1]), min(x2, probe[2]), min(y2, probe[3]))
    return box_area(intersection) / box_area(probe)


def patch_features(image, box):
    x1, y1, x2, y2 = box
    patch = image[y1:y2, x1:x2]
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    smooth = cv2.GaussianBlur(lab, (5, 5), 0)
    texturedness = np.abs(cv2.Laplacian(smooth[:, :, 0], cv2.CV_32F))
    return smooth.reshape(-1, 3), float(np.percentile(texturedness, 85))


def rgb_image(path, frames, expected_hash):
    assert sha256(path) == expected_hash, path
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), path
    fps = cap.get(cv2.CAP_PROP_FPS)
    output = {}
    for frame in sorted(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        valid, image = cap.read()
        assert valid and cap.get(cv2.CAP_PROP_POS_FRAMES) == frame + 1, (path, frame)
        output[frame] = image
    cap.release()
    return fps, output


def assess_sample(img, reference, probe, thresholds):
    pixels, texture = patch_features(img, probe)
    base_lab, base_texture = reference
    color_distance = np.linalg.norm(pixels[:, 1:] - base_lab[1:], axis=1)
    compatible = (
        (color_distance <= thresholds["chroma_radius_lab8"])
        & (pixels[:, 0] >= base_lab[0] - thresholds["luma_max_below_reference_lab8"])
    )
    compatible_fraction = float(compatible.mean())
    texture_cutoff = max(
        thresholds["max_laplacian_q85_floor"],
        base_texture * thresholds["max_laplacian_q85_reference_multiplier"],
    )
    return {
        "compatible_fraction": compatible_fraction,
        "texture_q85": texture,
        "texture_cutoff": texture_cutoff,
        "instant_clear": bool(
            compatible_fraction >= thresholds["min_compatible_fraction"]
            and texture <= texture_cutoff
        ),
    }


def state_replay(samples, predictions, fps, policy, probe, thresholds):
    last_seen = None
    remembered = []
    clear_run = 0
    rows = []
    for sample in samples:
        frame = sample["frame"]
        current = predictions.get(frame, [])
        eligible = sample["calibration_available"] and sample["instant_clear"]
        clear_run = clear_run + 1 if eligible else 0
        confirmed_clear = clear_run >= thresholds["confirm_consecutive_samples"]
        if current:
            last_seen = frame
            remembered = current
        holding = (
            not current
            and last_seen is not None
            and frame - last_seen <= fps * thresholds["hold_seconds"]
        )
        shut_off = []
        if holding and policy == "visual_exit" and confirmed_clear:
            shut_off = [
                box for box in remembered
                if probe_coverage(box["xyxy"], probe) >= thresholds["min_probe_covered_by_history_box"]
            ]
            remembered = [box for box in remembered if box not in shut_off]
        emitted = current if current or policy == "single" else remembered if holding else []
        rows.append(
            {
                "frame": frame,
                "time_s": frame / fps,
                "clear_run": clear_run,
                "confirmed_empty": confirmed_clear,
                "from_frame": last_seen if emitted else None,
                "cleared_by_visual_rule": shut_off,
                "emitted": emitted,
            }
        )
    return rows


def count_replay(rows, config, probe, thresholds, old_x):
    ranges = config["score_ranges"]
    score = {}
    for state, (start, finish) in ranges.items():
        region = [r for r in rows if start <= r["frame"] <= finish]
        visual_stops = [r["frame"] for r in region if r["cleared_by_visual_rule"]]
        if state == "old_roi_exposed":
            hits = [
                r["frame"] for r in region
                if any((b["xyxy"][0] + b["xyxy"][2]) / 2 >= old_x for b in r["emitted"])
            ]
            first_clear = next((r for r in region if r["frame"] not in hits), None)
            score[state] = {
                "samples": len(region),
                "stale_frames": hits,
                "first_silent_frame": first_clear["frame"] if first_clear else None,
                "first_silent_offset_s": round(first_clear["time_s"] - region[0]["time_s"], 6) if first_clear else None,
                "visual_clear_events": visual_stops,
            }
        else:
            hits = [
                r["frame"] for r in region
                if any(
                    probe_coverage(b["xyxy"], probe) >= thresholds["min_probe_covered_by_history_box"]
                    for b in r["emitted"]
                )
            ]
            score[state] = {
                "samples": len(region),
                "retained_box_covers_probe": hits,
                "visual_clear_events": visual_stops,
            }
        score[state]["confirmed_visual_empty_frames"] = [r["frame"] for r in region if r["confirmed_empty"]]
    return score


def cohorts(case, config, observations):
    natural = {row["frame"]: row["own"] for row in observations}
    if case == "fixed_shift":
        controlled = {f: b for f, b in natural.items() if f <= config["drop_after_last_detection"]}
    else:
        controlled = {
            config["manual_seed_frame_for_dropout"]: [
                {"xyxy": config["manual_seed_history_box_xyxy"], "source": "manual visible-board prior"}
            ]
        }
    return {"natural": natural, "controlled_dropout": controlled}


def simulate_steel_like_occluder(frames, config, thresholds, samples, natural, fps):
    """Replace the probe with steel-like pixels while the physical board remains at the old site."""
    x1, y1, x2, y2 = config["probe_patch_xyxy"]
    a1, b1, a2, b2 = config["reference_patch_xyxy"]
    calibration_frame = min(config["calibration_frames"])
    reference_pixels, reference_texture = patch_features(frames[calibration_frame], config["reference_patch_xyxy"])
    early_reference = (np.median(reference_pixels, axis=0), reference_texture)
    inject = [745, 750]
    modified = []
    for sample in samples:
        frame = sample["frame"]
        image = frames[frame]
        if frame in inject:
            image = image.copy()
            reference_crop = image[b1:b2, a1:a2].copy()
            image[y1:y2, x1:x2] = cv2.resize(reference_crop, (x2 - x1, y2 - y1))
        update = assess_sample(image, early_reference, config["probe_patch_xyxy"], thresholds)
        modified.append(sample | update | {"calibration_available": frame >= calibration_frame})
    controlled = {frame: boxes for frame, boxes in natural.items() if frame <= 740}
    replay = state_replay(modified, controlled, fps, "visual_exit", config["probe_patch_xyxy"], thresholds)
    return {
        "scope": "Synthetic same-material pixels. The physical scene labels and cached detections are unchanged. This is a failure-mode demonstration, not a measured real false-clear rate.",
        "reference_texture_same_time_in_each_injected_frame": True,
        "early_calibration_frame": calibration_frame,
        "modified_frames": inject,
        "mask_current_detections_after": 740,
        "synthetic_clear_checks": [r for r in modified if r["frame"] in inject],
        "false_clear_events_while_board_stands_at_old_location": [
            r["frame"] for r in replay
            if r["frame"] <= config["score_ranges"]["old_board_present"][1] and r["cleared_by_visual_rule"]
        ],
    }


def make_figure(results, loaded_frames, protocol, path):
    cases = {"fixed_shift":[760, 770, 775, 780], "fixed_partial":[1680, 1692, 1722, 1770]}
    canvas = Image.new("RGB", (1280, 446), "#edf2f6")
    draw = ImageDraw.Draw(canvas)
    font = lambda s: ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", s)
    titles = {"fixed_shift": "固定机位搬板 | 蓝框是空台参考区域，黄框是旧位置验证区域",
              "fixed_partial": "固定机位在位遮挡 | 红筐盖住圆板，未通过空台判断"}
    for y, (key, anchors) in enumerate(cases.items()):
        cfg = protocol[key]
        source = results[key]["frames"]
        y0 = y * 223
        draw.text((12, y0 + 4), titles[key], font=font(18), fill="#173043")
        for x_col, f in enumerate(anchors):
            im = Image.fromarray(cv2.cvtColor(loaded_frames[key][f], cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(im)
            d.rectangle(tuple(cfg["probe_patch_xyxy"]), outline="#ffc938", width=7)
            d.rectangle(tuple(cfg["reference_patch_xyxy"]), outline="#54ccff", width=7)
            im.thumbnail((300, 164))
            x = 12 + x_col * 318
            canvas.paste(im, (x, y0 + 32))
            state = next(r for r in source if r["frame"] == f)
            d = "通过" if state["instant_clear"] else "未通过"
            draw.text((x, y0 + 197), f'F{f}  |  单次空台判据{d}  |  {state["compatible_fraction"]:.0%}', font=font(15), fill="#28485b")
    canvas.save(path, quality=94)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    folder = Path(__file__).resolve().parent
    prior = root / "outputs/experiments/occlusion_events_20261205"
    protocol_path = folder / "protocol.json"
    protocol = load_json(protocol_path)
    thresholds = protocol["thresholds"]
    sources = {r["id"]: r for r in load_json(prior / "source_anchors.json")}
    sources["fixed_partial"] = load_json(prior / "fixed_partial_source.json")
    baseline_path = prior / "frozen_yolo_replay.json"
    supplemental_path = prior / "supplemental_replay.json"
    base = load_json(baseline_path)
    supp = load_json(supplemental_path)
    assert supp["primary_replay_sha256"] == sha256(baseline_path)
    labels_path = prior / "replay_labels.json"
    assert base["labels_sha256"] == sha256(labels_path)
    old_x = load_json(labels_path)["fixed_shift"]["old_only_center_x_min"]
    observations = {
        "fixed_shift": base["cases"]["fixed_shift"],
        "fixed_partial": supp["fixed_partial"]["predictions"],
    }
    results = {}
    loaded_frames = {}
    for key, rows in observations.items():
        config = protocol[key]
        source = sources[key]
        assert source["video_id"] == config["source"]
        indices = set(config["calibration_frames"]) | {r["frame"] for r in rows}
        fps, imgs = rgb_image(root / source["source"], indices, source["sha256"])
        assert fps == source["fps"]
        loaded_frames[key] = imgs
        cal = [
            patch_features(imgs[f], config["reference_patch_xyxy"])
            for f in config["calibration_frames"]
        ]
        representative = np.median(np.vstack([p for p, _ in cal]), axis=0)
        typical_texture = float(np.median([q for _, q in cal]))
        reference = (representative, typical_texture)
        probe = config["probe_patch_xyxy"]
        ready_from = max(config["calibration_frames"])
        samples = [
            {"frame": r["frame"], "calibration_available": r["frame"] >= ready_from, **assess_sample(imgs[r["frame"]], reference, probe, thresholds)}
            for r in rows
        ]
        scenarios = cohorts(key, config, rows)
        summaries = {}
        for name, observed in scenarios.items():
            summaries[name] = {}
            for policy in ("single", "hold", "visual_exit"):
                replay = state_replay(samples, observed, fps, policy, probe, thresholds)
                summaries[name][policy] = {
                    "metrics": count_replay(replay, config, probe, thresholds, old_x),
                    "rows": replay,
                }
        sensitivity = []
        variants = itertools.product((8.0, 10.0, 12.0), (0.80, 0.85, 0.90), (1, 2, 3))
        controlled = scenarios["controlled_dropout"]
        for radius, compatible, consecutive in variants:
            t = thresholds | {"chroma_radius_lab8": radius, "min_compatible_fraction": compatible,
                              "confirm_consecutive_samples": consecutive}
            checks = [{"frame": r["frame"], "calibration_available": r["frame"] >= ready_from, **assess_sample(imgs[r["frame"]], reference, probe, t)} for r in rows]
            replay = state_replay(checks, controlled, fps, "visual_exit", probe, t)
            summary = count_replay(replay, config, probe, t, old_x)
            sensitivity.append({"chroma_radius_lab8": radius, "min_compatible_fraction": compatible,
                                "confirm_consecutive_samples": consecutive, "metrics": summary})
        results[key] = {
            "source": source["source"],
            "source_sha256": source["sha256"],
            "fps": fps,
            "reference": {"median_lab8": representative.tolist(), "texture_q85": typical_texture},
            "frames": samples,
            "scenarios": summaries,
            "sensitivity": sensitivity,
        }

        if key == "fixed_shift":
            results[key]["synthetic_steel_appearance_stress"] = simulate_steel_like_occluder(
                imgs, config, thresholds, samples, scenarios["natural"], fps
            )

    provenance = {
        "opencv": cv2.__version__,
        "protocol_sha256": sha256(protocol_path),
        "cached_predictions_sha256": sha256(baseline_path),
        "cached_supplemental_predictions_sha256": sha256(supplemental_path),
        "cache_model_sha256": base["model_sha256"],
        "baseline_label_sha256": sha256(labels_path),
    }
    out = folder / "fixed_results.json"
    out.write_text(json.dumps({"provenance": provenance, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figure(results, loaded_frames, protocol, folder / "空台判据与红筐对照.jpg")
    for key, data in results.items():
        for cohort, policies in data["scenarios"].items():
            for policy, policy_result in policies.items():
                print(key, cohort, policy, policy_result["metrics"])


if __name__ == "__main__":
    main()
