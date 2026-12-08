"""Replay the fixed-camera appearance rule with a calibrated geometric witness."""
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
EXPERIMENTS = HERE.parents[1]
MULTI = EXPERIMENTS / "occlusion_anchor_20261206" / "fixed"
sys.path.insert(0, str(MULTI))
from fixed_multi_region import (
    LEGACY, cohorts, estimate_reference, load_json, observe_regions, rgb_image,
    sha256, test_policies, tile_steel,
)


def smooth_luma(image):
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)


def edge_response(luma, x, y, offset):
    return luma[y+offset, x] - luma[y-offset, x]


def samples_x(span, step):
    return np.arange(span[0], span[1]+1, step)


def calibrate_edge(frames, calibrations, protocol):
    x = samples_x(protocol["calibration_segment_x"], protocol["x_sample_step"])
    ys = samples_x(protocol["calibration_y_search_band"], 1)
    offset = protocol["upper_lower_offset_px"]
    records = []
    for frame in calibrations:
        luma = smooth_luma(frames[frame])
        responses = edge_response(luma, x[None, :], ys[:, None], offset)
        best_rows = np.argmax(np.abs(responses), axis=0)
        strongest = responses[best_rows, np.arange(len(x))]
        records.append((ys[best_rows], strongest))
    coords = np.tile(x, len(records))
    heights = np.concatenate([r[0] for r in records])
    responses = np.concatenate([r[1] for r in records])
    floor = protocol["minimum_absolute_signed_luma_step"]
    near = protocol["calibration_max_fit_residual_px"]
    strong = np.abs(responses) >= floor
    if np.count_nonzero(strong) < 2:
        return {"ready": False, "failure": "weak_reference"}
    polarity = 1 if np.median(responses[strong]) >= 0 else -1
    usable = responses * polarity >= floor
    if np.count_nonzero(usable) < 2:
        return {"ready": False, "failure": "inconsistent_polarity"}
    slope, intercept = np.polyfit(coords[usable], heights[usable], 1)
    inliers = usable & (np.abs(heights - (slope*coords + intercept)) <= near)
    fraction = float(inliers.mean())
    if fraction < protocol["calibration_minimum_inlier_fraction"]:
        return {"ready": False, "failure": "low_reference_fit_support", "inlier_fraction": fraction}
    slope, intercept = np.polyfit(coords[inliers], heights[inliers], 1)
    step = float(np.median(responses[inliers]) * polarity)
    return {
        "ready": True, "slope": float(slope), "intercept": float(intercept),
        "inlier_fraction": fraction, "polarity": polarity, "median_calibrated_luma_step": step,
        "calibrated_from_frames": calibrations,
    }


def edge_status(img, calibration, protocol, frames_available):
    if not calibration["ready"] or not frames_available:
        return {"evidence": False, "unknown": True}
    luma = smooth_luma(img)
    x = samples_x(protocol["target_segment_x"], protocol["x_sample_step"])
    expected = np.rint(calibration["slope"]*x + calibration["intercept"]).astype(int)
    tolerance = protocol["edge_search_tolerance_px"]
    dy = np.arange(-tolerance, tolerance+1)
    differences = edge_response(luma, x[None, :], expected[None, :] + dy[:, None],
                                protocol["upper_lower_offset_px"])
    strongest_signed = (differences * calibration["polarity"]).max(axis=0)
    limit = max(protocol["minimum_absolute_signed_luma_step"],
                protocol["minimum_relative_luma_step"] * calibration["median_calibrated_luma_step"])
    fraction = float((strongest_signed >= limit).mean())
    return {
        "evidence": fraction >= protocol["minimum_target_edge_column_fraction"], "unknown": False,
        "compatible_column_fraction": fraction, "minimum_signed_luma_step": limit,
        "median_observed_luma_step": float(np.median(strongest_signed)),
        "above_limit_columns": int((strongest_signed >= limit).sum()), "column_count": len(x),
    }


def forge_edge(img, calibration, protocol):
    """For stress only, copy a real table boundary from the same image at the expected location."""
    if not calibration["ready"]:
        return img.copy()
    output = img.copy()
    lo, hi = protocol["synthetic_edge_forgery_target_x"]
    x = np.arange(lo, hi)
    source_left, source_right = protocol["synthetic_edge_forgery_source_x"]
    src_x = np.rint(np.linspace(source_left, source_right-1, hi-lo)).astype(int)
    y = np.rint(calibration["slope"]*x + calibration["intercept"]).astype(int)
    src_y = np.rint(calibration["slope"]*src_x + calibration["intercept"]).astype(int)
    height = protocol["synthetic_edge_forgery_half_height_px"]
    dy = np.arange(-height, height+1)[:, None]
    output[y[None, :]+dy, x[None, :]] = img[src_y[None, :]+dy, src_x[None, :]]
    return output


def compare(frames, numbers, probes, reference, ready, calibrations, cfg, edge_cfg, thresholds, detections, fps, old_x):
    threshold = thresholds | {"confirm_consecutive_samples": edge_cfg["guard_confirmation_samples"]}
    raw = observe_regions(frames, numbers, probes, reference, threshold, ready)
    evidence = {f: edge_status(frames[f], calibrations, edge_cfg, f >= ready) for f in numbers}
    gated = []
    for entry in raw:
        witnessed = evidence[entry["frame"]]["evidence"]
        gated.append(entry | {"patches": [
            patch | {"instant_clear": patch["instant_clear"] and witnessed} for patch in entry["patches"]
        ]})
    result = test_policies(raw, detections, fps, probes, threshold, {"one_second": 1, "two_of_three": 2}, cfg, old_x, True)
    selected = test_policies(gated, detections, fps, probes, threshold, {"two_of_three": 2}, cfg, old_x, True)
    result["two_regions_plus_edge"] = selected["two_of_three"]
    return result, evidence


def make_figure(assets, protocol):
    colors = ["#fee76d", "#6ce6ff"]
    sheet = Image.new("RGB", (1234, 331), "#eef3f7")
    label = ImageDraw.Draw(sheet)
    title_font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    source_x = protocol["calibration_segment_x"]
    target_x = protocol["target_segment_x"]
    for index, (image, title, fraction, reference_text, calibration) in enumerate(assets):
        panel = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        overlay = ImageDraw.Draw(panel)
        for coords, color in zip((source_x, target_x), colors[:2]):
            points = [(x, calibration["slope"]*x + calibration["intercept"]) for x in coords]
            overlay.line(points, fill=color, width=4)
        panel.thumbnail((398, 224))
        x = 7 + 411*index
        label.text((x, 12), title, font=title_font, fill="#162e42")
        sheet.paste(panel, (x, 49))
        label.text((x, 280), f"单帧蓝线目标区合格列占比 {fraction:.0%}", font=title_font, fill="#162e42")
        label.text((x, 306), reference_text, font=title_font, fill="#162e42")
    sheet.save(HERE / "台面边缘与合成伪造复核.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/CodexProjects/board-misuse"))
    root = parser.parse_args().root
    old = root / "outputs" / "experiments" / "occlusion_events_20261205"
    protocol_path = HERE / "edge_protocol.json"
    multi_path = MULTI / "multi_protocol.json"
    original_path = LEGACY / "protocol.json"
    cache_path = old / "frozen_yolo_replay.json"
    extra_path = old / "supplemental_replay.json"
    label_path = old / "replay_labels.json"
    primary_ref_path = old / "source_anchors.json"
    second_ref_path = old / "fixed_partial_source.json"
    edge_cfg = load_json(protocol_path)
    multi = load_json(multi_path)
    original = load_json(original_path)
    cache = load_json(cache_path)
    extra = load_json(extra_path)
    assert cache["labels_sha256"] == sha256(label_path)
    assert extra["primary_replay_sha256"] == sha256(cache_path)
    source = {r["id"]: r for r in load_json(primary_ref_path)}
    source["fixed_partial"] = load_json(second_ref_path)
    observations = {"fixed_shift": cache["cases"]["fixed_shift"],
                    "fixed_partial": extra["fixed_partial"]["predictions"]}
    old_x = load_json(label_path)["fixed_shift"]["old_only_center_x_min"]
    result = {
        "model_sha256": cache["model_sha256"], "opencv": cv2.__version__,
        "input_sha256": {p.name: sha256(p) for p in (protocol_path, multi_path, original_path, cache_path, extra_path,
                                                    label_path, primary_ref_path, second_ref_path,
                                                    MULTI/"fixed_multi_region.py", LEGACY/"fixed_replay.py")},
        "cases": {},
    }
    for case, rows in observations.items():
        cfg = original[case]
        case_source = source[case]
        numbers = [r["frame"] for r in rows]
        refs = cfg["calibration_frames"]
        fps, frames = rgb_image(root / case_source["source"], set(numbers) | set(refs), case_source["sha256"])
        probes = [cfg["probe_patch_xyxy"], *multi["additional_probes_xyxy"][case]]
        threshold = original["thresholds"]
        ref = estimate_reference(frames, refs, cfg["reference_patch_xyxy"])
        ready = max(refs)
        calibration = calibrate_edge(frames, refs, edge_cfg) if case == edge_cfg["case"] else {
            "ready": False, "failure": "no geometric reference configured",
        }
        pred = cohorts(case, cfg, rows)
        outcomes = {}
        for name, detections in pred.items():
            policy, edge_samples = compare(frames, numbers, probes, ref, ready, calibration, cfg, edge_cfg,
                                           threshold, detections, fps, old_x)
            outcomes[name] = policy
        result["cases"][case] = {
            "source": case_source["video_id"], "video_sha256": case_source["sha256"],
            "calibration": calibration, "probes": probes, "scenarios": outcomes, "edge_evidence": edge_samples,
        }
        if case != edge_cfg["case"]:
            continue
        challenge_config = multi["synthetic"]
        reference_frame = challenge_config["calibration_frame"]
        syn_ref = estimate_reference(frames, [reference_frame], cfg["reference_patch_xyxy"])
        syn_edge_calibration = calibrate_edge(frames, [reference_frame], edge_cfg)
        masked = {f: boxes for f, boxes in pred["natural"].items() if f <= challenge_config["mask_predictions_after_frame"]}
        altered = challenge_config["altered_frames"]
        outlines = {f"tiles_{''.join(str(i+1) for i in indices)}": [probes[i] for i in indices]
                    for n in challenge_config["tile_counts"] for indices in itertools.combinations(range(len(probes)), n)}
        outlines["contiguous"] = [challenge_config["contiguous_overlay_xyxy"]]
        outlines["contiguous_with_forged_edge"] = outlines["contiguous"]
        challenges = {}
        for name, areas in outlines.items():
            modified = frames.copy()
            for frame in altered:
                modified[frame] = tile_steel(frames[frame], areas, cfg["reference_patch_xyxy"])
                if name.endswith("forged_edge"):
                    modified[frame] = forge_edge(modified[frame], syn_edge_calibration, edge_cfg)
            by_policy, edge = compare(modified, numbers, probes, syn_ref, reference_frame, syn_edge_calibration, cfg,
                                      edge_cfg, threshold, masked, fps, old_x)
            challenges[name] = {
                "regions_xyxy": areas,
                "altered_frames": altered,
                "edge_evidence": {f: edge[f] for f in altered},
                "false_clear_frames": {
                    p: value["metrics"]["old_board_present"]["visual_clear_events"] for p, value in by_policy.items()
                },
            }
            if name.endswith("forged_edge") and calibration["ready"] and syn_edge_calibration["ready"]:
                make_figure([
                    (frames[750], "F750 案板仍在原位",
                     edge_status(frames[750], syn_edge_calibration, edge_cfg, True)["compatible_column_fraction"],
                     "F710 单帧标定", syn_edge_calibration),
                    (frames[775], "F775 案板移开露出真实台面后沿",
                     edge_samples[775]["compatible_column_fraction"], "三帧标定 · 仍未通过", calibration),
                    (modified[750], "F750 合成钢台纹理与后沿", edge[750]["compatible_column_fraction"],
                     "F710 单帧标定 · 两次过线后误清", syn_edge_calibration),
                ], edge_cfg)
        result["cases"][case]["altered_calibration"] = syn_edge_calibration
        result["cases"][case]["synthetic"] = challenges
        print("edge calibration", calibration, syn_edge_calibration)
        print("transition", {f: edge_samples[f] for f in (740,750,760,765,770,775,780,785,790)})
    (HERE/"fixed_edge_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for case, section in result["cases"].items():
        for scenario, policies in section["scenarios"].items():
            print(case, scenario, {p: row["metrics"] for p, row in policies.items()})
        if "synthetic" in section:
            print("synthetic false clear", {ch: value["false_clear_frames"] for ch, value in section["synthetic"].items()})


if __name__ == "__main__":
    main()


