"""Detect native-rate cuts between sampled decision frames from visual discontinuity."""
from collections import deque
import importlib.util
import json

import cv2
import numpy as np

from prepare_exit_frames import OUT, ROOT, decode, digest, write
from scene_exit_evidence import appearance, read

MIN_MAD = .12
MIN_CHROMA = .30
MIN_RATIO = 2.5
LOOKBACK = 8


def main():
    manifest_path = OUT / "frame_manifest.json"
    manifest = read(manifest_path)
    output = {}
    for key, case in manifest["cases"].items():
        video = ROOT / case["source"]
        assert digest(video) == case["sha256"]
        since = deque(maxlen=LOOKBACK)
        past = None
        rows = []
        for _, frame, image in decode(video, range(case["video_range"][0], 1 + case["video_range"][1])):
            hs, gray = appearance(image)
            if past is not None:
                hs_before, gray_before = past
                delta = float(np.abs(gray.astype(np.float32) - gray_before).mean() / 255)
                hs_diff = float(cv2.compareHist(hs_before, hs, cv2.HISTCMP_BHATTACHARYYA))
                typical = max(.015, float(np.median(since))) if since else .015
                ratio = delta / typical
                flag = len(since) >= LOOKBACK // 2 and delta >= MIN_MAD and hs_diff >= MIN_CHROMA and ratio >= MIN_RATIO
                rows.append(dict(frame=frame, gray_mad=delta, hs_distance=hs_diff, recent_mad=typical,
                                 relative_mad=ratio, cut_candidate=flag))
                since.append(delta)
            past = hs, gray
        output[key] = rows
    write(OUT / "native_cut_evidence.json", {
        "manifest_sha256": digest(manifest_path),
        "status": "Exploratory follow-up after coarse cut threshold failure. Uses no exact cut frame or future images as rule input.",
        "parameters": {"min_mad": MIN_MAD, "min_hs_distance": MIN_CHROMA, "min_relative_mad": MIN_RATIO,
                       "previous_native_frame_count": LOOKBACK, "baseline_mad_floor": .015},
        "cases": output})
    for key, rows in output.items():
        print(key, "cut candidates", [(r["frame"], round(r["gray_mad"],3), round(r["relative_mad"],2))
                                     for r in rows if r["cut_candidate"]])


if __name__ == "__main__":
    main()
