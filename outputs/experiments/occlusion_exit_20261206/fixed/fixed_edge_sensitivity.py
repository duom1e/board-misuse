"""Post-hoc corridor sensitivity for the fixed-camera geometric-witness experiment."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from fixed_edge_replay import (
    HERE, LEGACY, MULTI, calibrate_edge, cohorts, compare, estimate_reference, forge_edge,
    load_json, rgb_image, sha256, tile_steel,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/CodexProjects/board-misuse"))
    root = parser.parse_args().root
    base = root / "outputs" / "experiments" / "occlusion_events_20261205"
    edge_path = HERE / "edge_protocol.json"
    sensitivity_path = HERE / "edge_sensitivity_protocol.json"
    original_path = LEGACY / "protocol.json"
    multi_path = MULTI / "multi_protocol.json"
    cached_path = base / "frozen_yolo_replay.json"
    labels_path = base / "replay_labels.json"
    source_path = base / "source_anchors.json"
    case = "fixed_shift"
    edge = load_json(edge_path)
    old = load_json(original_path)
    multi = load_json(multi_path)
    synthetic = multi["synthetic"]
    score_settings = load_json(sensitivity_path)
    sources = {r["id"]: r for r in load_json(source_path)}
    source = sources[case]
    cfg = old[case]
    cache = load_json(cached_path)
    assert cache["labels_sha256"] == sha256(labels_path)
    numbers = [row["frame"] for row in cache["cases"][case]]
    old_x = load_json(labels_path)[case]["old_only_center_x_min"]
    fps, frames = rgb_image(root / source["source"], set(numbers) | set(cfg["calibration_frames"]), source["sha256"])
    ref = estimate_reference(frames, cfg["calibration_frames"], cfg["reference_patch_xyxy"])
    probes = [cfg["probe_patch_xyxy"], *multi["additional_probes_xyxy"][case]]
    truth_model = calibrate_edge(frames, cfg["calibration_frames"], edge)
    syn_frame = synthetic["calibration_frame"]
    syn_ref = estimate_reference(frames, [syn_frame], cfg["reference_patch_xyxy"])
    syn_model = calibrate_edge(frames, [syn_frame], edge)
    preds = cohorts(case, cfg, cache["cases"][case])
    allow_synth_until = synthetic["mask_predictions_after_frame"]
    synth_preds = {f: boxes for f, boxes in preds["natural"].items() if f <= allow_synth_until}
    challenge_outlines = {"tiles_" + "".join(str(i+1) for i in ix): [probes[i] for i in ix]
                          for n in synthetic["tile_counts"] for ix in itertools.combinations(range(len(probes)), n)}
    challenge_outlines["contiguous"] = [synthetic["contiguous_overlay_xyxy"]]
    challenge_outlines["contiguous_with_forged_edge"] = challenge_outlines["contiguous"]
    image_cases = {}
    for k, areas in challenge_outlines.items():
        modified = frames.copy()
        for f in synthetic["altered_frames"]:
            modified[f] = tile_steel(frames[f], areas, cfg["reference_patch_xyxy"])
            if k.endswith("forged_edge"):
                modified[f] = forge_edge(modified[f], syn_model, edge)
        image_cases[k] = modified
    result = {"inputs_sha256": {p.name: sha256(p) for p in
              (edge_path, sensitivity_path, original_path, multi_path, cached_path, labels_path, source_path)}, "widths": {}}
    for tolerance in score_settings["edge_search_tolerances_px"]:
        edge_variant = edge | {"edge_search_tolerance_px": tolerance}
        real, responses = compare(frames, numbers, probes, ref, max(cfg["calibration_frames"]), truth_model, cfg,
                                  edge_variant, old["thresholds"], preds["controlled_dropout"], fps, old_x)
        raw = {name: row["metrics"] for name, row in real.items()}
        matched_cal, matched_responses = compare(frames, numbers, probes, syn_ref, syn_frame, syn_model, cfg,
                                                 edge_variant, old["thresholds"], preds["controlled_dropout"], fps, old_x)
        matched_metrics = {name: row["metrics"] for name, row in matched_cal.items()}
        syn = {}
        for k, modified in image_cases.items():
            policies, _ = compare(modified, numbers, probes, syn_ref, syn_frame, syn_model, cfg, edge_variant,
                                  old["thresholds"], synth_preds, fps, old_x)
            syn[k] = {name: row["metrics"]["old_board_present"]["visual_clear_events"]
                      for name, row in policies.items()}
        result["widths"][tolerance] = {"real_simulated_detection_dropout": raw, "edge_responses": responses,
                                       "natural_with_same_f710_reference_as_synthetic": matched_metrics,
                                       "edge_responses_with_f710_reference": matched_responses,
                                       "synthetic_false_clear_frames": syn}
        held = raw["two_regions_plus_edge"]["old_roi_exposed"]
        print(tolerance, held["stale_frames"], held["first_silent_offset_s"], [name for name, values in syn.items()
              if values["two_regions_plus_edge"]], (responses[770]["compatible_column_fraction"],
                                               responses[775]["compatible_column_fraction"]),
              "matched", matched_metrics["two_regions_plus_edge"]["old_roi_exposed"]["first_silent_offset_s"],
              (matched_responses[770]["compatible_column_fraction"], matched_responses[775]["compatible_column_fraction"]))
    (HERE/"fixed_edge_sensitivity.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

