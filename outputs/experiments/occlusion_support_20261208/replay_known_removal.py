"""Stress history on a previously reviewed real board relocation, separate from new contact data."""
from collections import Counter
import hashlib

import cv2

from run_support import HERE, PROTOCOL, past_context, read, sha, write

ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / "occlusion_events_20261205"
ANCHORS = PREVIOUS / "source_anchors.json"
LABELS = PREVIOUS / "replay_labels.json"
YOLO = PREVIOUS / "frozen_yolo_replay.json"


def main():
    cfg = read(PROTOCOL)
    source = next(r for r in read(ANCHORS) if r["id"] == "fixed_shift")
    labels = read(LABELS)["fixed_shift"]
    yolo = read(YOLO)
    fixed_results = yolo["cases"]["fixed_shift"]
    prior = 760
    old_board = next(r for r in fixed_results if r["frame"] == prior)["own"][0]["xyxy"]
    path = ROOT / source["source"]
    assert sha(path) == source["sha256"]
    horizon = cfg["history"]["max_age_seconds"]
    controls = [n for n in labels["old_position_clear_frames"] if 0 < (n-prior) / source["fps"] <= horizon]
    cap = cv2.VideoCapture(str(path))
    cache = {}
    try:
        for idx in sorted({*controls, prior, 745, 750, 755}):
            assert cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, image = cap.read()
            assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == idx + 1
            cache[idx] = image
    finally:
        cap.release()

    plans = [("board_remains", 745, now) for now in (750, 755, 760)]
    plans.extend(("old_board_position_empty", prior, now) for now in controls)
    out = []
    for status, a, b in plans:
        box_a = next((r["own"][0]["xyxy"] for r in fixed_results
                      if r["frame"] == a and r["own"]), None)
        if box_a is None:
            out.append({"truth": status, "past_frame": a, "current_frame": b, "decision": "no_source_yolo_box"})
            continue
        age = (b-a) / source["fps"]
        past = past_context(cache[a], cache[b], box_a, age, cfg["history"], cfg["current"])
        out.append({"truth": status, "past_frame": a, "current_frame": b, "age_s": age, **past})
    hashes = {str(i): hashlib.sha256(im.tobytes()).hexdigest() for i, im in cache.items()}
    write(HERE / "known_removal_stress.json", {
        "scope": "Previously reviewed real sequence; the old position is vacated and a board is visible at left. Forced history availability and a recorded frozen YOLO board proposal isolate the check. No contact inference.",
        "source_id": source["video_id"], "previous_f760_yolo_board_xyxy": old_board,
        "input_sha256": {p.name: sha(p) for p in (ANCHORS, LABELS, YOLO, PROTOCOL)},
        "frames_sha256": hashes, "rows": out
    })
    for status, _, _ in plans[:1] + plans[-1:]:
        rows = [r for r in out if r["truth"] == status]
        print(status, len(rows), Counter(r["decision"] for r in rows),
              {k: sum(bool(r.get(k)) for r in rows) for k in ("raw_board", "aligned_board", "gated_board")})


if __name__ == "__main__":
    main()
