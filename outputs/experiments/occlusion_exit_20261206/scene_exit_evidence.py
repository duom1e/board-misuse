"""Build image-only cut and continuity features for five-Hz replay."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np

from prepare_exit_frames import EXPERIMENTS, OUT, ROOT, decode, digest, write

import json


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_registration():
    path = EXPERIMENTS / "occlusion_rules_20261206/mobile/mobile_registration.py"
    spec = importlib.util.spec_from_file_location("used_registration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def appearance(frame):
    small = cv2.resize(frame, (120, 68), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    return cv2.normalize(hs, None, alpha=1, norm_type=cv2.NORM_L1), cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def main():
    reg, reg_path = load_registration()
    manifest_path = OUT / "frame_manifest.json"
    manifest = read(manifest_path)
    protocol_path = OUT / "exit_protocol.json"
    cut = read(protocol_path)["cut"]
    all_cases = {}
    for case, info in manifest["cases"].items():
        video = ROOT / info["source"]
        assert digest(video) == info["sha256"]
        rows = []
        last = None
        for fps, f, current in decode(video, [r["frame"] for r in info["rows"]]):
            hs, gray = appearance(current)
            row = {"frame": f, "hard_cut": False, "valid_registration": True}
            if last is not None:
                prev_frame, prev_hs, prev_gray = last
                distance = cv2.compareHist(prev_hs, hs, cv2.HISTCMP_BHATTACHARYYA)
                mad = float(np.abs(gray.astype(np.float32) - prev_gray).mean() / 255)
                _, quality = reg.fit_motion(prev_frame, current, "mobile_partial", "whole_image", None)
                row.update(hs_distance=distance, gray_mad=mad, valid_registration=quality["accepted"],
                           registration=quality,
                           hard_cut=(distance >= cut["hs_distance_min"] and mad >= cut["gray_mad_min"]))
            rows.append(row)
            last = current, hs, gray
        all_cases[case] = rows
    write(OUT / "scene_evidence.json", {
        "frame_manifest_sha256": digest(manifest_path), "exit_protocol_sha256": digest(protocol_path),
        "registration_script_sha256": digest(reg_path), "opencv": cv2.__version__, "cases": all_cases})
    for case, rows in all_cases.items():
        print(case, "cuts", [r["frame"] for r in rows if r["hard_cut"]],
              "registration rejects", [r["frame"] for r in rows if not r["valid_registration"]])


if __name__ == "__main__":
    main()
