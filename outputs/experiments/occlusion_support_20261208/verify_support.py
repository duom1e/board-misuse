"""Deterministic rule and synthetic motion checks, separate from the video evaluation."""
from pathlib import Path

import cv2
import numpy as np

from run_support import past_context, read
from support_rules import local_support, locate, visible_warped_board

HERE = Path(__file__).resolve().parent
CFG = read(HERE / "protocol.json")


def test_geometry():
    food = [10, 0, 100, 100]
    board = [[0, 28, 120, 120]]
    local = CFG["local"]
    assert locate(food, board, [])["location"] == "uncertain"
    assert local_support(food, board, [], local)["location"] == "board_candidate"
    assert local_support(food, board, [food], local)["location"] == "container_candidate"
    assert local_support(food, board, [[10, 0, 52, 100]], local)["location"] == "uncertain"
    assert local_support(food, [], [], local)["location"] == "uncertain"
    box, fraction = visible_warped_board([0, 0, 40, 40], [[1, 0, -30], [0, 1, 0]], 100, 100, .85)
    assert box is None and abs(fraction - .25) < 1e-6


def test_temporal():
    rand = np.random.default_rng(44)
    background = rand.integers(0, 256, (410, 590, 3), dtype=np.uint8)
    background = cv2.GaussianBlur(background, (3, 3), 0.5)
    initial = background.copy()
    root = [192, 108, 417, 289]
    x1, y1, x2, y2 = root
    color = rand.integers(0, 180, (y2-y1, x2-x1, 3), dtype=np.uint8)
    initial[y1:y2, x1:x2] = color
    tr = cv2.getRotationMatrix2D((295, 205), 3.0, 1.015)
    tr[:, 2] += [14, -9]
    retained = cv2.warpAffine(initial, tr, (590, 410), borderMode=cv2.BORDER_REFLECT)
    removed = cv2.warpAffine(background, tr, (590, 410), borderMode=cv2.BORDER_REFLECT)
    independent = rand.integers(0, 256, background.shape, dtype=np.uint8)

    def examine(img, age):
        return past_context(initial, img, root, age, CFG["history"], CFG["current"])

    positive = examine(retained, .5)
    moved = examine(removed, .5)
    cut = examine(independent, .5)
    expired = examine(retained, 2.)
    assert positive["aligned_board"] and positive["gated_board"]
    assert moved["aligned_board"] and not moved["gated_board"]
    assert not cut["aligned_board"] and not cut["gated_board"]
    assert expired["decision"] == "past_board_age" and not expired["gated_board"]
    print("Synthetic decisions", {k: d["decision"] for k,d in
                                  (("kept", positive), ("removed", moved), ("cut", cut), ("expired", expired))})


if __name__ == "__main__":
    test_geometry()
    test_temporal()
    print("Support rule synthetic checks passed.")
