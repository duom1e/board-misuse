"""探针：把纹理判据改成"与这块板自己的历史比"（逐机位自参照），看是否够用。

做法：同一机位内，取"板被高置信看见"的若干帧建立基线（各特征均值/标准差），
再用 z 分数度量后续帧偏离基线的程度。

评估：
  · 机位 1（BV1T5411K76L）：基线=710–760；要区分 775–840（板走了）与锻造帧 F750（板还在）
  · 机位 2（BV14W4y1T7LC）：基线=1530/1554/1614（板可见）；
      1680–1734 是"板在但被菜筐遮挡"，1770–1782 是"板在、筐移开后露出"——
      两者**都不是板走了**，所以正确的判据必须对它们"不触发清历史"。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
EXPERIMENTS = HERE.parents[1]
MULTI = EXPERIMENTS / "occlusion_anchor_20261206" / "fixed"
sys.path.insert(0, str(MULTI))
from fixed_multi_region import LEGACY, load_json, rgb_image  # noqa: E402

sys.path.insert(0, str(HERE))
from fixed_edge_replay import calibrate_edge, forge_edge  # noqa: E402
from texture_witness_probe import features  # noqa: E402

KEYS = ("sat_mean", "luma_mean", "luma_std", "grad_ratio", "hf_energy")


def baseline(rows):
    stats = {}
    for key in KEYS:
        values = np.array([row[key] for row in rows], dtype=float)
        stats[key] = {"mean": float(values.mean()), "std": float(values.std() + 1e-6)}
    return stats


def distance(row, stats):
    z = {key: (row[key] - stats[key]["mean"]) / stats[key]["std"] for key in KEYS}
    return {"max_abs_z": round(float(max(abs(v) for v in z.values())), 2),
            "mean_abs_z": round(float(np.mean([abs(v) for v in z.values()])), 2),
            "z": {k: round(v, 2) for k, v in z.items()}}


def main():
    root = Path("D:/CodexProjects/board-misuse")
    protocol = load_json(HERE / "edge_protocol.json")
    original = load_json(LEGACY / "protocol.json")
    anchors = {r["id"]: r for r in load_json(EXPERIMENTS / "occlusion_events_20261205" / "source_anchors.json")}
    partial = load_json(EXPERIMENTS / "occlusion_events_20261205" / "fixed_partial_source.json")

    report = {"note": "z 分数 =（当前特征 - 该机位基线均值）/ 基线标准差；基线取自板被看见的帧",
              "cases": {}}

    # 机位 1
    cfg = original["fixed_shift"]
    numbers = sorted(set(range(710, 765, 5)) | set(range(775, 845, 5)) | {750})
    fps, frames = rgb_image(root / anchors["fixed_shift"]["source"],
                            set(numbers) | set(cfg["calibration_frames"]), anchors["fixed_shift"]["sha256"])
    rows = [{"frame": f, "state": "present" if f <= 760 else "absent",
             **features(frames[f], cfg["probe_patch_xyxy"])} for f in numbers]
    single = calibrate_edge(frames, [710], protocol)
    forged = forge_edge(frames[750], single, protocol)
    rows.append({"frame": 750, "state": "present", "variant": "forged",
                 **features(forged, cfg["probe_patch_xyxy"])})
    stats1 = baseline([r for r in rows if r["state"] == "present" and r.get("variant") != "forged"])
    measured = []
    for row in rows:
        entry = {"frame": row["frame"], "state": row["state"], "variant": row.get("variant", "real")}
        entry.update(distance(row, stats1))
        measured.append(entry)
    report["cases"]["cam1_BV1T5411K76L"] = {"baseline_frames": "710–760（板在）", "rows": measured}

    # 机位 2
    cfg2 = original["fixed_partial"]
    numbers2 = sorted(set(cfg2["calibration_frames"]) | set(range(1680, 1735, 5)) | set(range(1770, 1785, 3)))
    fps2, frames2 = rgb_image(root / partial["source"], set(numbers2), partial["sha256"])
    rows2 = []
    for f in numbers2:
        if f in cfg2["calibration_frames"]:
            state = "board_visible_calib"
        elif 1680 <= f <= 1734:
            state = "board_behind_basket"
        else:
            state = "board_reexposed"
        rows2.append({"frame": f, "state": state, **features(frames2[f], cfg2["probe_patch_xyxy"])})
    stats2 = baseline([r for r in rows2 if r["state"] == "board_visible_calib"])
    measured2 = []
    for row in rows2:
        entry = {"frame": row["frame"], "state": row["state"]}
        entry.update(distance(row, stats2))
        measured2.append(entry)
    report["cases"]["cam2_BV14W4y1T7LC"] = {"baseline_frames": "1530/1554/1614（板可见）", "rows": measured2}

    (OUT / "texture_selfref_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for name, case in report["cases"].items():
        print("==", name, case["baseline_frames"])
        for row in case["rows"]:
            print("  %-6d %-22s %-7s maxz=%-7.2f meanz=%-6.2f" % (
                row["frame"], row["state"], row.get("variant", "real"), row["max_abs_z"], row["mean_abs_z"]))


if __name__ == "__main__":
    main()
