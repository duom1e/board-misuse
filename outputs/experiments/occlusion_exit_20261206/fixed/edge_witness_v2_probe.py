"""探针：把"边缘见证"升级为多区域一致 + 直线连续性后，能否挡住伪造边缘？

背景：`fixed_edge_replay.py` 的伪造压力测试里，`forge_edge` 是把**同一张图里真实的台面后沿像素**
按标定直线**搬到**目标位置。若如此，它在几何/亮度上与真边缘**同源**，任何"看这一条线像不像边缘"的判据都可能通过。

本脚本不复用 v1 的结论，直接算三组判据在三种帧上的取值：
  · 原始 F750（板仍在，无伪造）→ 应判"无证据"
  · 真实 F775（板移开、露出真后沿）→ 应判"有证据"
  · 伪造 F750（板仍在 + 搬来的边缘）→ 看是否被误判"有证据"

判据（逐帧）：
  A 单条线（v1）：目标区合格列占比 ≥ 0.6
  B 多区域一致：目标区三等分，每段合格占比 ≥ 0.6，且至少 2 段通过
  C 直线连续性：逐列最强响应行的拟合残差中位数 ≤ 2.5 px，且斜率与标定斜率差 ≤ 0.05
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
EXPERIMENTS = HERE.parents[1]
MULTI = EXPERIMENTS / "occlusion_anchor_20261206" / "fixed"
sys.path.insert(0, str(MULTI))
from fixed_multi_region import LEGACY, load_json, rgb_image, sha256  # noqa: E402

sys.path.insert(0, str(HERE))
from fixed_edge_replay import calibrate_edge, forge_edge, smooth_luma  # noqa: E402


def band_stats(luma, x, expected, tolerance, offset, polarity, limit):
    dy = np.arange(-tolerance, tolerance + 1)
    differences = luma[expected[None, :] + dy[:, None], x[None, :]]
    # 与 v1 相同的上下偏移取样
    step = luma[expected[None, :] + dy[:, None] + offset, x[None, :]] - luma[expected[None, :] + dy[:, None] - offset, x[None, :]]
    signed = (step * polarity)
    best_index = np.argmax(signed, axis=0)
    best_value = signed[best_index, np.arange(len(x))]
    best_y = expected[best_index] + dy[best_index]
    return best_value >= limit, best_value, best_y


def evaluate(luma, calibration, protocol, bands):
    x = np.arange(protocol["target_segment_x"][0], protocol["target_segment_x"][1] + 1, protocol["x_sample_step"])
    expected = np.rint(calibration["slope"] * x + calibration["intercept"]).astype(int)
    tolerance = 4
    limit = max(protocol["minimum_absolute_signed_luma_step"],
                protocol["minimum_relative_luma_step"] * calibration["median_calibrated_luma_step"])
    ok, values, ys = band_stats(luma, x, expected, tolerance, protocol["upper_lower_offset_px"],
                               calibration["polarity"], limit)
    fraction = float(ok.mean())
    band_fractions = []
    for lo, hi in bands:
        mask = (x >= lo) & (x <= hi)
        band_fractions.append(float(ok[mask].mean()) if mask.any() else 0.0)
    residual = float(np.median(np.abs(ys - (calibration["slope"] * x + calibration["intercept"]))))
    slope_fit = float(np.polyfit(x, ys, 1)[0])
    return {
        "A_single_line_evidence": fraction >= protocol["minimum_target_edge_column_fraction"],
        "B_band_fractions": [round(v, 3) for v in band_fractions],
        "B_multi_region_pass": sum(1 for v in band_fractions if v >= 0.6) >= 2,
        "C_median_residual_px": round(residual, 2),
        "C_slope": round(slope_fit, 4),
        "C_slope_gap": round(abs(slope_fit - calibration["slope"]), 4),
        "C_continuity_pass": residual <= 2.5 and abs(slope_fit - calibration["slope"]) <= 0.05,
        "column_fraction": round(fraction, 3),
        "median_step": round(float(np.median(values)), 2),
    }


def main():
    root = Path("D:/CodexProjects/board-misuse")
    protocol = load_json(HERE / "edge_protocol.json")
    multi = load_json(MULTI / "multi_protocol.json")
    original = load_json(LEGACY / "protocol.json")
    cache = load_json(EXPERIMENTS / "occlusion_events_20261205" / "frozen_yolo_replay.json")
    source = {r["id"]: r for r in load_json(EXPERIMENTS / "occlusion_events_20261205" / "source_anchors.json")}
    case = "fixed_shift"
    cfg = original[case]
    numbers = {740, 750, 760, 765, 770, 775, 780}
    refs = cfg["calibration_frames"]
    fps, frames = rgb_image(root / source[case]["source"], numbers | set(refs), source[case]["sha256"])

    three_frame = calibrate_edge(frames, refs, protocol)
    single_frame = calibrate_edge(frames, [740], protocol)

    lo, hi = protocol["target_segment_x"]
    third = (hi - lo) // 3
    bands = [(lo, lo + third), (lo + third + 1, lo + 2 * third), (lo + 2 * third + 1, hi)]

    forged = {f: forge_edge(frames[f], single_frame, protocol) for f in (750,)}
    for frame in (740, 750, 760, 765, 770, 775, 780):
        if frame in forged:
            continue
        forged[frame] = forge_edge(frames[frame], single_frame, protocol)

    report = {
        "calibration_three_frame": three_frame,
        "calibration_single_frame": single_frame,
        "target_bands": bands,
        "cases": {},
    }
    for name, calibration, label in (("original_f750", three_frame, "板仍在（无伪造）"),
                                     ("real_f775", three_frame, "板移开、露出真后沿"),
                                     ("forged_f750", single_frame, "板仍在 + 搬来的边缘")):
        frame = 775 if name == "real_f775" else 750
        image = frames[frame] if name != "forged_f750" else forged[frame]
        report["cases"][name] = {
            "label": label, "frame": frame,
            "result": evaluate(smooth_luma(image), calibration, protocol, bands),
        }
    (OUT / "edge_witness_v2_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, payload in report["cases"].items():
        print(name, payload["label"], json.dumps(payload["result"], ensure_ascii=False))


if __name__ == "__main__":
    main()
