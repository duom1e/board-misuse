"""Causal image activity proxy for choosing which frames merit a model recheck."""

import math

import cv2
import numpy as np


LONG_SIDE = 384
MIN_TRACKS = 18
MIN_INLIERS = 14
RESIDUAL_CHANGE = 16.0
LK_OPTIONS = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .01),
}


def _valid_image(image):
    return (isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3
            and image.dtype == np.uint8 and min(image.shape[:2]) >= 32)


def _cell_count(points, width, height):
    cells = np.minimum((points / [width, height] * 3).astype(int), 2)
    return len(np.unique(cells[:, 0] + 3 * cells[:, 1]))


def _camera_motion(previous, current, interior):
    height, width = previous.shape
    stats = {}
    corners = cv2.goodFeaturesToTrack(previous, maxCorners=260, qualityLevel=.012,
                                      minDistance=6., mask=interior.astype(np.uint8), blockSize=5)
    stats["corners"] = 0 if corners is None else len(corners)
    if corners is None or len(corners) < MIN_TRACKS:
        return None, "insufficient_features", stats
    forward, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None, **LK_OPTIONS)
    if forward is None or found is None:
        return None, "forward_flow_unavailable", stats
    backward, returned, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **LK_OPTIONS)
    if backward is None or returned is None:
        return None, "reverse_flow_unavailable", stats
    to = forward.reshape(-1, 2)
    x, y = to.T
    error = np.linalg.norm((corners - backward).reshape(-1, 2), axis=1)
    keep = (found.ravel().astype(bool) & returned.ravel().astype(bool) & (error <= 1.2)
            & (x >= 4.) & (x < width-4.) & (y >= 4.) & (y < height-4.))
    source, target = corners.reshape(-1, 2)[keep], to[keep]
    stats["bidirectional_tracks"] = len(source)
    if len(source) < MIN_TRACKS:
        return None, "insufficient_bidirectional_tracks", stats
    matrix, chosen = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                ransacReprojThreshold=1.65, maxIters=1000,
                                                confidence=.99, refineIters=10)
    if matrix is None or chosen is None or not np.isfinite(matrix).all():
        return None, "registration_unavailable", stats
    selected = chosen.ravel().astype(bool)
    count = int(selected.sum())
    fraction = count / len(source)
    stats.update(inliers=count, inlier_fraction=fraction)
    if count < MIN_INLIERS or fraction < .60 or count / len(corners) < .18:
        return None, "insufficient_camera_consensus", stats
    src, dst = source[selected], target[selected]
    cells = min(_cell_count(src, width, height), _cell_count(dst, width, height))
    hull = min(cv2.contourArea(cv2.convexHull(points)) for points in (src, dst)) / (width * height)
    displacement = dst - src
    median_displacement = float(np.median(np.linalg.norm(displacement, axis=1)))
    scale = float(math.hypot(matrix[0, 0], matrix[1, 0]))
    angle = float(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
    middle = np.array([width / 2., height / 2.])
    shift = float(np.linalg.norm(matrix[:, :2] @ middle + matrix[:, 2] - middle)
                  / math.hypot(width, height))
    stats.update(inlier_grid_cells=cells, inlier_hull_fraction=hull, median_flow_pixels=median_displacement,
                 scale=scale, rotation_degrees=angle, center_shift_fraction=shift)
    if cells < 3 or hull < (.16 if cells == 3 else .08):
        return None, "registration_too_local", stats
    if not .78 <= scale <= 1.28 or abs(angle) > 22. or shift > .25:
        return None, "registration_motion_outside_limits", stats
    return matrix, "similarity_registered", stats


def _distance(previous_lab, current_lab, valid):
    old = previous_lab.astype(np.float32)
    new = current_lab.astype(np.float32)
    delta = new - old
    # The dominant per-channel offset discounts auto-exposure and mild white balance shifts.
    offset = np.median(delta[valid], axis=0).clip([-36, -14, -14], [36, 14, 14])
    delta -= offset
    weighted = delta * [1.0, .8, .8]
    return np.linalg.norm(weighted, axis=2), [float(v) for v in offset]


def _summarize(delta, valid):
    changed = delta >= RESIDUAL_CHANGE
    mask = valid & changed
    rates = []
    for row in np.array_split(np.arange(valid.shape[0]), 4):
        for col in np.array_split(np.arange(valid.shape[1]), 4):
            patch = np.ix_(row, col)
            total = int(valid[patch].sum())
            if total >= valid[patch].size * .45:
                rates.append(float(mask[patch].sum() / total))
    changed_fraction = float(mask.sum() / valid.sum())
    sorted_rates = sorted(rates, reverse=True)[:4]
    peak_region = float(np.mean(sorted_rates)) if sorted_rates else changed_fraction
    return {"changed_fraction": changed_fraction, "largest_region_mean": peak_region,
            "median_residual": float(np.median(delta[valid])),
            "diffuse_changed_cells": sum(rate >= .55 for rate in rates), "sampled_cells": len(rates)}


def _histogram_gap(previous, current, valid):
    # Hue/saturation keeps this conservative under large uniform illumination changes.
    first = cv2.cvtColor(previous, cv2.COLOR_BGR2HSV)
    second = cv2.cvtColor(current, cv2.COLOR_BGR2HSV)
    mask = valid.astype(np.uint8)
    values = [cv2.calcHist([frame], [0, 1], mask, [12, 8], [0, 180, 0, 256])
              for frame in (first, second)]
    return float(cv2.compareHist(values[0] / values[0].sum(),
                                 values[1] / values[1].sum(), cv2.HISTCMP_BHATTACHARYYA))


def frame_activity(previous_bgr, current_bgr):
    """Return the image-change score using two consecutive available frames only.

    A positive score reflects visible change after an accepted camera correction.
    It does not identify a hand, tool, food or obstruction. A possible cut is
    a conservative image discontinuity clue, not proof of a scene switch.
    """
    if not _valid_image(previous_bgr) or not _valid_image(current_bgr):
        return {"score": 0., "possible_cut": False, "reliable": False, "reason": "missing_or_invalid_frame"}
    if previous_bgr.shape != current_bgr.shape:
        return {"score": 0., "possible_cut": False, "reliable": False, "reason": "frame_geometry_changed"}
    h, w = previous_bgr.shape[:2]
    factor = min(1., LONG_SIDE / max(h, w))
    width, height = round(w*factor), round(h*factor)
    if min(width, height) < 24:
        return {"score": 0., "possible_cut": False, "reliable": False, "reason": "working_frame_too_small"}
    earlier, later = [cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                      for frame in (previous_bgr, current_bgr)]
    # Frame edges, watermarks and the space usually used by captions are excluded.
    margin_x, top, bottom = max(2, round(width*.045)), max(2, round(height*.065)), max(2, round(height*.13))
    valid = np.zeros((height, width), dtype=bool)
    valid[top:height-bottom, margin_x:width-margin_x] = True
    previous_lab, current_lab = [cv2.cvtColor(frame, cv2.COLOR_BGR2LAB) for frame in (earlier, later)]
    delta, offset = _distance(previous_lab, current_lab, valid)
    raw = _summarize(delta, valid)
    available = {"score": 0., "possible_cut": False, "reliable": False,
                 "raw": raw, "raw_color_offset_lab8": offset}
    if raw["changed_fraction"] <= .018 and raw["largest_region_mean"] <= .05 and raw["median_residual"] <= 7.5:
        return {**available, "reliable": True, "reason": "low_change_no_warp", "residual": raw}

    previous_gray, current_gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (earlier, later)]
    matrix, reason, registration = _camera_motion(previous_gray, current_gray, valid)
    available["registration"] = registration
    available["registration_reason"] = reason
    if matrix is not None:
        aligned = cv2.warpAffine(previous_lab, matrix, (width, height))
        source_support = cv2.warpAffine(valid.astype(np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST)
        during_overlap = valid & (source_support != 0)
        shared = float(during_overlap.sum() / valid.sum())
        available["registered_overlap"] = shared
        if shared >= .62:
            after_delta, after_offset = _distance(aligned, current_lab, during_overlap)
            residual = _summarize(after_delta, during_overlap)
            available.update(residual=residual, aligned_color_offset_lab8=after_offset)
            # Identical-background and large movement are difficult to disentangle when most pixels change.
            if residual["median_residual"] <= 16. and residual["changed_fraction"] <= .50:
                score = .54 * residual["largest_region_mean"] + .46 * residual["changed_fraction"]
                return {**available, "score": score, "reliable": True, "reason": reason}
            return {**available, "reason": "registered_but_diffuse_residual"}
        return {**available, "reason": "registered_overlap_too_small"}

    if raw["changed_fraction"] >= .62 and raw["diffuse_changed_cells"] >= 8:
        color_gap = _histogram_gap(earlier, later, valid)
        available["color_histogram_gap"] = color_gap
        if color_gap >= .52 and raw["median_residual"] >= 28.:
            return {**available, "possible_cut": True, "reason": "unregistered_diffuse_discontinuity"}
    return {**available, "reason": reason}
