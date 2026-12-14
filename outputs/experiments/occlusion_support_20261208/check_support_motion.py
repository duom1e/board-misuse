"""Deterministic synthetic checks for background registration and its limits."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from support_motion import register_board


def make_background(rng, width, height):
    image = np.full((height, width, 3), 150, np.uint8)
    for _ in range(1500):
        x, y = rng.integers([0, 0], [width, height])
        color = tuple(int(channel) for channel in rng.integers(30, 220, 3))
        cv2.circle(image, (x, y), int(rng.integers(1, 9)), color, -1)
    return image


def annotate_board(background, box):
    image = background.copy()
    cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), (40, 88, 195), -1)
    return image


def run():
    rng = np.random.default_rng(45)
    width, height = 872, 552
    board = [310, 170, 600, 425]
    edge_board = [670, 170, 830, 425]
    background = make_background(rng, width, height)
    previous = annotate_board(background, board)
    occluded = previous.copy()
    cv2.ellipse(occluded, (460, 290), (95, 60), 0, 0, 360, (110, 130, 120), -1)
    moving = cv2.getRotationMatrix2D((width / 2, height / 2), 4, 1.03)
    moving[:, 2] += [29, -12]
    edge_previous = annotate_board(background, edge_board)
    edge_move = np.float64([[1, 0, 119], [0, 1, 0]])
    blank = np.full_like(background, 100)
    cases = {
        "fixed_partial_occlusion": (previous, occluded, board, True),
        "moving_partial_occlusion": (previous, cv2.warpAffine(occluded, moving, (width, height)), board, True),
        "cut_to_unrelated_background": (previous, make_background(rng, width, height), board, False),
        "textureless_background": (blank, blank, board, False),
        "board_leaves_frame_during_camera_pan": (
            edge_previous, cv2.warpAffine(edge_previous, edge_move, (width, height)), edge_board, False,
        ),
        "board_removed_while_background_unchanged": (previous, background, board, True),
    }

    results = {}
    for name, (before, after, roi, expected) in cases.items():
        row = register_board(before, after, roi)
        assert row["accepted"] is expected, (name, row)
        results[name] = row
    fit = np.asarray(results["moving_partial_occlusion"]["matrix"])
    corner_points = np.float64([[310, 170], [600, 170], [600, 425], [310, 425]])
    actual = corner_points @ fit[:, :2].T + fit[:, 2]
    expected = corner_points @ moving[:, :2].T + moving[:, 2]
    max_error = float(np.linalg.norm(expected - actual, axis=1).max())
    assert max_error < 1.5, max_error
    return {"scope": "Synthetic backgrounds only. A registered background never certifies a board is present.",
            "opencv_version": cv2.__version__, "seed": 45, "cases": results,
            "known_moving_warp_max_board_corner_error_pixels": max_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    serialized = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
