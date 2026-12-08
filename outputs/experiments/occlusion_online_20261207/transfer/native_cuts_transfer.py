"""Apply the archived native-frame cut detector unchanged to the two same-shot reentry windows."""
from collections import deque
import sys

import cv2
import numpy as np

from score_reentry import INPUT, OUTPUT, PROJECT, read, sha

sys.path.insert(0, str(INPUT))
from native_cut_check import LOOKBACK, MIN_MAD, MIN_CHROMA, MIN_RATIO
from prepare_exit_frames import decode, write
from scene_exit_evidence import appearance


def main():
    label_paths = [INPUT / "annotations/white_reentry_labels.json", INPUT / "annotations/exit_windows_labels.json"]
    clips = {case["id"]: case for file in label_paths for case in read(file)["cases"]
             if case["id"] in ("mobile_white_return", "mobile_pan_return")}
    outputs = {}
    for key, case in clips.items():
        reference_low, reference_high = (case["labels"][i]["frame"] for i in (0, -1))
        video = PROJECT / case["source"]
        assert sha(video) == case["source_sha256"]
        since = deque(maxlen=LOOKBACK)
        past = None
        native = []
        for _, frame, image in decode(video, range(reference_low, reference_high + 1)):
            hs, gray = appearance(image)
            if past is not None:
                hs_before, gray_before = past
                delta = float(np.abs(gray.astype(np.float32) - gray_before).mean() / 255)
                chroma = float(cv2.compareHist(hs_before, hs, cv2.HISTCMP_BHATTACHARYYA))
                typical = max(.015, float(np.median(since))) if since else .015
                flag = len(since) >= LOOKBACK // 2 and delta >= MIN_MAD and chroma >= MIN_CHROMA and delta / typical >= MIN_RATIO
                native.append(dict(frame=frame, mad=delta, chroma=chroma, ratio=delta/typical, gate_positive=flag))
                since.append(delta)
            past = hs, gray
        outputs[key] = {
            "frame_range": [reference_low,reference_high],
            "human_review": "same continuous shot within the reviewed range",
            "flags": [r for r in native if r["gate_positive"]], "rows": native}
        print(key, "flags", outputs[key]["flags"])
    write(OUTPUT/"native_cuts_transfer.json", {
        "parameters":{"lookback":LOOKBACK,"minimum_mad":MIN_MAD,"minimum_hs_distance":MIN_CHROMA,
                      "minimum_relative_mad":MIN_RATIO},
        "provenance_sha256":{p.relative_to(INPUT).as_posix():sha(p)
                             for p in (*label_paths, INPUT/"native_cut_check.py", INPUT/"scene_exit_evidence.py")},
        "results":outputs})


if __name__=="__main__":
    main()
