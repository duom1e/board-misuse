"""Re-score activity and scheduling after the exploratory scatter-threshold change."""

from collections import Counter
import math

import cv2

from activity_sensitivity import frame_activity
from recheck import HERE, MANIFEST, PROTOCOL, ROOT, TRACK, read, seek, select_grid, sha, write


def tally(windows):
    methods = {}
    for name in ("frozen", "sensitivity"):
        rows = [row for window in windows for row in window[name]["pairs"]]
        actions = [row for window in windows for row in window[name]["triggered"]]
        methods[name] = {
            "pairs": len(rows),
            "reliable": sum(row["reliable"] for row in rows),
            "possible_cut": sum(row["possible_cut"] for row in rows),
            "score_at_least_threshold": sum(row["at_threshold"] for row in rows),
            "triggered": dict(Counter(row["reason"] for row in actions)),
        }
    methods["changed_capture_slots"] = sum(window["changed_capture_slots"] for window in windows)
    methods["changed_reason_slots"] = sum(window["changed_reason_slots"] for window in windows)
    return methods


def compact(pairs, threshold):
    return [{"frame": row["frame"], "reliable": a["reliable"], "possible_cut": a["possible_cut"],
             "score": a["score"], "reason": a["reason"],
             "at_threshold": a["reliable"] and a["score"] >= threshold}
            for row in pairs[1:] for a in (row["activity"],)]


def main():
    frozen = read(MANIFEST)
    cfg = read(PROTOCOL)
    prior_inputs = TRACK / "tracking_inputs.json"
    assert frozen["protocol_sha256"] == sha(PROTOCOL)
    assert frozen["prior_truth_sha256"] == sha(prior_inputs)
    assert frozen["activity_sha256"] == sha(HERE / "activity.py")
    sources = read(prior_inputs)["sources"]
    threshold = cfg["trigger"]["min_score"]
    verified_video = set()
    windows = []
    for window in frozen["windows"]:
        video = sources[window["video"]]
        path = ROOT / video["project_relative_path"]
        if path not in verified_video:
            assert sha(path) == video["source_sha256"]
            verified_video.add(path)
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened() and abs(video["fps"]-cap.get(cv2.CAP_PROP_FPS)) < .01
        try:
            baseline = window["grid"]
            sensitivity, previous = [baseline[0]], seek(cap, baseline[0]["frame"], video["native_wh"])
            for grid in baseline[1:]:
                frame = grid["frame"]
                current = seek(cap, frame, video["native_wh"])
                computed = frame_activity(previous, current)
                assert math.isfinite(computed["score"])
                sensitivity.append({"frame": frame, "activity": computed})
                previous = current
        finally:
            cap.release()
        original = select_grid(baseline, window["queries"], threshold)
        variant = select_grid(sensitivity, window["queries"], threshold)
        assert original == window["schedules"] and original["periodic"] == variant["periodic"]
        old, new = original["triggered"], variant["triggered"]
        windows.append({
            "id": window["id"], "camera": window["camera"],
            "changed_capture_slots": sum(before["frame"] != after["frame"] for before, after in zip(old,new)),
            "changed_reason_slots": sum(before["reason"] != after["reason"] for before, after in zip(old,new)),
            "frozen": {"triggered": old, "pairs": compact(baseline, threshold)},
            "sensitivity": {"triggered": new, "pairs": compact(sensitivity, threshold)},
        })
    summary = {camera: tally([row for row in windows if camera in ("all", row["camera"])])
               for camera in ("all","fixed","moving")}
    dataset = {
        "scope": "Score-only and schedule-only sensitivity after the locked comparison. No additional inference.",
        "locked_manifest_sha256": sha(MANIFEST), "activity_sha256": sha(HERE / "activity.py"),
        "sensitivity_sha256": sha(HERE / "activity_sensitivity.py"), "summary": summary, "windows": windows,
    }
    write(HERE / "activity_sensitivity_schedule.json", dataset)
    print(summary)
    print([(w["id"],w["changed_capture_slots"]) for w in windows])


if __name__ == "__main__":
    main()
