"""Deterministic motion, cut, removal, and distractor sanity checks for food_flow."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from food_flow import advance, initialize


def scene(seed=107):
    rand = np.random.default_rng(seed)
    shape = (288, 416, 3)
    background = cv2.GaussianBlur(rand.integers(0, 256, shape, dtype=np.uint8), (7,7), 2.)
    w, h = 115, 101
    textured = cv2.GaussianBlur(rand.integers(0, 120, (h, w, 3), dtype=np.uint8), (3,3), .4)
    return background, textured


def composite(background, subject, dx=0, dy=0):
    frame = background.copy()
    w, h = subject.shape[1::-1]
    x, y = 120+dx, 90+dy
    frame[y:y+h, x:x+w] = subject
    return frame, [x, y, x+w, y+h]


def main():
    cv2.setNumThreads(1)
    background, texture = scene()
    original, box = composite(background, texture)
    state = initialize(original, box)
    assert state is not None
    log = {"seed_points": state.initial_points, "translation": []}
    for i in range(1, 7):
        frame, target = composite(background, texture, dx=4*i, dy=-3*i)
        state, info = advance(state, frame)
        assert state is not None
        error = float(np.max(np.abs(np.asarray(state.box) - target)))
        assert error <= .8, (i, error, info)
        log["translation"].append({"frame":i, "max_edge_error_px":error, **info})

    base, _ = scene(865)
    cut, _ = composite(base, np.random.default_rng(43).integers(0, 255, texture.shape, dtype=np.uint8))
    removed = background
    left, top, right, bottom = box
    center_removed = original.copy()
    mid = np.s_[top+16:bottom-16, left+17:right-18]
    center_removed[mid] = background[mid]
    partial = original.copy()
    occluded = np.s_[top:bottom, left:left+52]
    partial[occluded] = background[occluded]
    negatives = (("camera_cut", cut), ("same_background_removal", removed),
                 ("old_food_center_replaced", center_removed), ("partially_replaced", partial))
    for name, frame in negatives:
        seeded = initialize(original, box)
        assert seeded is not None
        after, info = advance(seeded, frame)
        assert after is None, info
        log[name] = info
    assert initialize(np.full_like(original, 35), box) is None
    assert initialize(original, [None, None, None, None]) is None
    assert initialize(original, [0., 0., 16., 24.]) is None
    log["seed_refusals"] = ["textureless", "non_finite", "undersized"]
    runner = Path(__file__).resolve().with_name("food_flow.py")
    log["tracker_sha256"] = hashlib.sha256(runner.read_bytes()).hexdigest()
    runner.with_name("flow_synthetic_checks.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print("passed", len(log["translation"]), "translation frames,", len(negatives),
          "cut or removal negatives, and three untrackable seeds")


if __name__ == "__main__":
    main()
