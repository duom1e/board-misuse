"""探针：换信息源——用"板块区域的纹理/颜色"判断板是否还在，而不是找一条边。

动机：亮度阶跃 + 直线几何这族判据没有可用工作点（见报告 §12.7）。
锻造帧只画了**边缘一条带**，并没有替换整块板区域；因此若判据看的是**整块 ROI 的纹理**，
它应当仍判"板在"，从而拒绝误清。

特征（都取自 probe ROI = 板原来的位置）：
  sat_mean    HSV 饱和度均值（木板通常高于不锈钢）
  luma_std    亮度标准差
  grad_ratio  近水平梯度能量占比（拉丝不锈钢更"横"）
  hf_energy   高频（拉普拉斯）能量

只用真实帧 + 一个锻造帧，不做阈值搜索：先看**分离度**（分布是否重叠），再谈阈值。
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
from fixed_multi_region import LEGACY, load_json, rgb_image  # noqa: E402

sys.path.insert(0, str(HERE))
from fixed_edge_replay import calibrate_edge, forge_edge  # noqa: E402

CASE = "fixed_shift"
PRESENT = list(range(710, 765, 5))          # 板仍在（检测器观测到的区间）
ABSENT = list(range(775, 845, 5))           # 板已移开、露出钢台
FORGED_FRAME = 750


def features(image, box):
    x1, y1, x2, y2 = box
    roi = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    luma = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    horizontal = (np.minimum(angle, 180.0 - angle) <= 15.0)
    total = float(np.sum(magnitude)) or 1.0
    lap = cv2.Laplacian(luma, cv2.CV_32F, ksize=3)
    return {
        "sat_mean": round(float(hsv[..., 1].mean()), 2),
        "luma_mean": round(float(luma.mean()), 2),
        "luma_std": round(float(luma.std()), 2),
        "grad_ratio": round(float(np.sum(magnitude[horizontal]) / total), 3),
        "hf_energy": round(float(np.mean(np.abs(lap))), 2),
    }


def main():
    protocol = load_json(HERE / "edge_protocol.json")
    original = load_json(LEGACY / "protocol.json")
    cfg = original[CASE]
    source = {r["id"]: r for r in load_json(EXPERIMENTS / "occlusion_events_20261205" / "source_anchors.json")}
    numbers = sorted(set(PRESENT) | set(ABSENT) | {FORGED_FRAME})
    fps, frames = rgb_image(Path("D:/CodexProjects/board-misuse") / source[CASE]["source"],
                            set(numbers) | set(cfg["calibration_frames"]), source[CASE]["sha256"])
    roi = cfg["probe_patch_xyxy"]

    single = calibrate_edge(frames, [710], protocol)
    forged = forge_edge(frames[FORGED_FRAME], single, protocol)

    rows = []
    for frame in numbers:
        rows.append({"frame": frame, "state": "present" if frame <= 760 else "absent",
                     "variant": "real", **features(frames[frame], roi)})
    rows.append({"frame": FORGED_FRAME, "state": "present", "variant": "forged_edge",
                 **features(forged, roi)})

    report = {"roi": roi, "definition": "纹理/颜色判据取自板原位置 ROI",
              "feature_note": "不对阈值做搜索；先看 present 与 absent 的分布是否重叠",
              "rows": rows}
    (OUT / "texture_witness_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("%-6s %-8s %-12s %8s %8s %8s %10s %9s" % ("frame", "state", "variant", "sat", "luma", "std", "grad_ratio", "hf"))
    for row in rows:
        print("%-6d %-8s %-12s %8.2f %8.2f %8.2f %10.3f %9.2f" % (
            row["frame"], row["state"], row["variant"], row["sat_mean"], row["luma_mean"],
            row["luma_std"], row["grad_ratio"], row["hf_energy"]))

    for key in ("sat_mean", "luma_mean", "luma_std", "grad_ratio", "hf_energy"):
        present = [r[key] for r in rows if r["state"] == "present" and r["variant"] == "real"]
        absent = [r[key] for r in rows if r["state"] == "absent"]
        forged_value = next(r[key] for r in rows if r["variant"] == "forged_edge")
        lo, hi = min(present), max(present)
        print("%-11s present[%.2f, %.2f]  absent[%.2f, %.2f]  overlap=%s  forged=%.2f"
              % (key, lo, hi, min(absent), max(absent),
                 "YES" if max(absent) >= lo and min(absent) <= hi else "no", forged_value))


if __name__ == "__main__":
    main()
