"""Frozen box rules and image-only checks for the support replay."""
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from food_region_gate import fraction_inside, locate


def area(box):
    return max(0., box[2] - box[0]) * max(0., box[3] - box[1])


def usable(box, width, height, cfg):
    return (0. < area(box) < cfg["board_area_max_exclusive"] * width * height
            and min(box[2] - box[0], box[3] - box[1]) < cfg["board_short_max_exclusive"] * min(width, height))


def subregion(box, x_fraction, y_fraction):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return [x1 + x_fraction[0] * w, y1 + y_fraction[0] * h,
            x1 + x_fraction[1] * w, y1 + y_fraction[1] * h]


def local_support(food, boards, containers, cfg):
    base = locate(food, boards, containers)
    window = subregion(food, cfg["food_box_horizontal_fraction"], cfg["food_box_vertical_fraction"])
    local_board = max((fraction_inside(window, board) for board in boards), default=0.)
    local_container = max((fraction_inside(window, box) for box in containers), default=0.)
    details = {"local_support_roi_xyxy": window, "local_board_fraction": local_board,
               "local_container_fraction": local_container}
    if (base["location_reason"] == "insufficient_board_box_coverage"
        and base["board_fraction"] >= cfg["whole_food_board_coverage_min"]
        and local_board >= cfg["patch_board_coverage_min"]
        and local_container <= cfg["patch_container_coverage_max"]):
        base = {**base, "location": "board_candidate", "location_reason": "local_support_box_on_board"}
    return {**base, **details}


def visible_warped_board(box, matrix, width, height, min_visible):
    points = np.asarray([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
                        dtype=np.float32)
    warped = cv2.transform(points[None], np.asarray(matrix, dtype=float))[0]
    rectangle = np.asarray([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    common, _ = cv2.intersectConvexConvex(warped, rectangle)
    region_area = cv2.contourArea(warped)
    if region_area == 0.:
        return None, 0.
    visible = min(1., max(0., common / region_area))
    lo, hi = warped.min(axis=0), warped.max(axis=0)
    clipped = [float(max(0., lo[0])), float(max(0., lo[1])), float(min(width, hi[0])), float(min(height, hi[1]))]
    return (clipped if visible >= min_visible and area(clipped) > 0 else None), visible


def appearance(previous, current, box, matrix, cfg):
    """Check held-out interior pixels in the initial board proposal after background alignment."""
    transform = np.asarray(matrix, dtype=float)
    angle = abs(float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))))
    if angle > cfg["max_rotation_deg"]:
        return {"accepted": False, "reason": "rotation_exceeds_appearance_limit", "rotation_deg": angle}
    height, width = previous.shape[:2]
    warped_current = cv2.warpAffine(current, transform, (width, height),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    cur_valid = cv2.warpAffine(np.ones(current.shape[:2], dtype=np.uint8), transform, (width, height),
                               flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).astype(bool)
    past_lab = cv2.cvtColor(previous, cv2.COLOR_BGR2LAB)
    current_lab = cv2.cvtColor(warped_current, cv2.COLOR_BGR2LAB)
    old_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    new_gray = cv2.cvtColor(warped_current, cv2.COLOR_BGR2GRAY)
    bounds = cfg["previous_box_inner_fraction"]
    x1, y1, x2, y2 = subregion(box, bounds, bounds)
    grid = cfg["inner_grid"]
    xs = np.linspace(x1, x2, grid + 1).astype(int).clip(0, width)
    ys = np.linspace(y1, y2, grid + 1).astype(int).clip(0, height)
    patches = []
    for i in range(grid):
        for j in range(grid):
            sl = np.s_[ys[i]:ys[i+1], xs[j]:xs[j+1]]
            valid = cur_valid[sl]
            if valid.size == 0 or valid.mean() < cfg["patch_coverage_min"]:
                continue
            a = old_gray[sl][valid].astype(float)
            b = new_gray[sl][valid].astype(float)
            old_std, new_std = a.std(), b.std()
            if min(old_std, new_std) < cfg["min_past_gray_std"]:
                continue
            correlation = float(np.mean((a-a.mean()) * (b-b.mean())) / (old_std * new_std))
            color_delta = np.median(past_lab[sl][valid], axis=0) - np.median(current_lab[sl][valid], axis=0)
            distance = float(np.linalg.norm(color_delta))
            agreement = correlation >= cfg["min_patch_correlation"] and distance <= cfg["max_median_color_distance"]
            patches.append({"row": i, "column": j, "correlation": correlation,
                            "color_distance_lab8": distance, "agreement": bool(agreement)})
    count = sum(x["agreement"] for x in patches)
    accepted = count >= cfg["min_agreeing_patches"] and count / (grid * grid) >= cfg["min_agreement_of_9"]
    return {"accepted": bool(accepted), "reason": "similar_board_region" if accepted else "insufficient_region_agreement",
            "rotation_deg": angle, "agreeing_patches": count, "measured_patches": len(patches), "patches": patches}
