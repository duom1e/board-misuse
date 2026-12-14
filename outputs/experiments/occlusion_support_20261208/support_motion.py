"""Register background outside a previously detected board in two causal frames."""

import math

import cv2
import numpy as np


WORK_LONG_SIDE = 640
MIN_MATCHES = 18
MIN_INLIERS = 14
MIN_INLIER_FRACTION = .60
MIN_SUPPORT_HULL = .07
MIN_SUPPORT_CELLS = 4
MIN_VISIBLE_BOARD = .85
RANSAC_ERROR_PX = 2.5


def _transform(points, matrix):
    return np.asarray(points, dtype=np.float64) @ matrix[:, :2].T + matrix[:, 2]


def _points_on_grid(points, width, height):
    columns = np.minimum(2, (3 * points[:, 0] / width).astype(int))
    rows = np.minimum(2, (3 * points[:, 1] / height).astype(int))
    return int(np.unique(3 * rows + columns).size)


def _hull_fraction(points, width, height):
    hull = cv2.convexHull(points.astype(np.float32))
    return float(cv2.contourArea(hull) / (width * height))


def _mutual_matches(previous, current):
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = matcher.knnMatch(previous, current, k=2)
    backward = matcher.knnMatch(current, previous, k=2)
    reverse_valid = {
        (pair[0].trainIdx, pair[0].queryIdx) for pair in backward
        if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance
    }
    return [
        pair[0] for pair in forward
        if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance
        and (pair[0].queryIdx, pair[0].trainIdx) in reverse_valid
    ]


def register_board(previous_bgr, current_bgr, previous_board_xyxy):
    """Estimate a 2D background warp; a valid warp alone says nothing about board presence."""
    diagnostics = {}

    def result(reason, matrix=None, board=None):
        return {"accepted": reason == "background_registered", "reason": reason,
                "warped_board_xyxy": board, "matrix": matrix, "diagnostics": diagnostics}

    if (previous_bgr is None or current_bgr is None
            or previous_bgr.ndim != 3 or current_bgr.ndim != 3
            or previous_bgr.shape[2] != 3 or current_bgr.shape[2] != 3
            or previous_bgr.dtype != np.uint8 or current_bgr.dtype != np.uint8
            or min(previous_bgr.shape[:2]) < 64 or min(current_bgr.shape[:2]) < 64):
        return result("invalid_bgr_frames")
    if previous_bgr.shape != current_bgr.shape:
        return result("frame_geometry_changed")
    native_h, native_w = previous_bgr.shape[:2]
    board = np.asarray(previous_board_xyxy, dtype=np.float64)
    if board.shape != (4,) or not np.isfinite(board).all():
        return result("invalid_previous_board")
    x1, y1, x2, y2 = board
    if not (0 <= x1 < x2 <= native_w and 0 <= y1 < y2 <= native_h):
        return result("invalid_previous_board")

    shrink = min(1., WORK_LONG_SIDE / max(native_w, native_h))
    width, height = round(native_w * shrink), round(native_h * shrink)
    sx, sy = width / native_w, height / native_h
    previous = cv2.resize(cv2.cvtColor(previous_bgr, cv2.COLOR_BGR2GRAY), (width, height),
                          interpolation=cv2.INTER_AREA)
    current = cv2.resize(cv2.cvtColor(current_bgr, cv2.COLOR_BGR2GRAY), (width, height),
                         interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = board * np.array([sx, sy, sx, sy])
    if min(x2 - x1, y2 - y1) < 12:
        return result("previous_board_too_small_for_registration")
    margin = max(5, round(max(width, height) * .025))
    current_mask = np.zeros_like(current, dtype=np.uint8)
    current_mask[margin:height - margin, margin:width - margin] = 255
    previous_mask = current_mask.copy()
    previous_mask[max(0, math.floor(y1) - margin):min(height, math.ceil(y2) + margin),
                  max(0, math.floor(x1) - margin):min(width, math.ceil(x2) + margin)] = 0
    background_fraction = float(np.count_nonzero(previous_mask) / previous_mask.size)
    diagnostics["previous_background_fraction"] = background_fraction
    if background_fraction < .20:
        return result("insufficient_unmasked_background")

    detector = cv2.ORB_create(nfeatures=1400, edgeThreshold=16, fastThreshold=12)
    prev_keypoints, prev_desc = detector.detectAndCompute(previous, previous_mask)
    curr_keypoints, curr_desc = detector.detectAndCompute(current, current_mask)
    diagnostics.update(previous_keypoints=len(prev_keypoints), current_keypoints=len(curr_keypoints))
    if prev_desc is None or curr_desc is None or min(len(prev_desc), len(curr_desc)) < MIN_MATCHES:
        return result("insufficient_background_features")
    matches = _mutual_matches(prev_desc, curr_desc)
    diagnostics["mutual_matches"] = len(matches)
    if len(matches) < MIN_MATCHES:
        return result("insufficient_mutual_matches")

    src = np.float32([prev_keypoints[m.queryIdx].pt for m in matches])
    dst = np.float32([curr_keypoints[m.trainIdx].pt for m in matches])
    matrix, consensus = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_ERROR_PX,
        maxIters=2000, confidence=.995, refineIters=10,
    )
    if matrix is None or consensus is None or not np.isfinite(matrix).all():
        return result("background_fit_failed")
    inliers = consensus.ravel().astype(bool)
    count = int(inliers.sum())
    fraction = count / len(matches)
    diagnostics.update(inliers=count, inlier_fraction=fraction)
    if count < MIN_INLIERS or fraction < MIN_INLIER_FRACTION:
        return result("insufficient_background_consensus")
    source_hull = _hull_fraction(src[inliers], width, height)
    destination_hull = _hull_fraction(dst[inliers], width, height)
    source_cells = _points_on_grid(src[inliers], width, height)
    destination_cells = _points_on_grid(dst[inliers], width, height)
    diagnostics.update(source_inlier_hull_fraction=source_hull, destination_inlier_hull_fraction=destination_hull,
                       source_inlier_grid_cells=source_cells, destination_inlier_grid_cells=destination_cells)
    if min(source_hull, destination_hull) < MIN_SUPPORT_HULL or min(source_cells, destination_cells) < MIN_SUPPORT_CELLS:
        return result("spatially_concentrated_background")
    errors = np.linalg.norm(_transform(src[inliers], matrix) - dst[inliers], axis=1)
    error_p90 = float(np.percentile(errors, 90))
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    midpoint = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    shift = float(np.linalg.norm(_transform([midpoint], matrix)[0] - midpoint) / math.hypot(width, height))
    diagnostics.update(inlier_error_p90_work_px=error_p90, scale=scale,
                       rotation_degrees=angle, board_center_shift_diagonal_fraction=shift)
    if error_p90 > 2.2 or not .75 <= scale <= 1.33 or abs(angle) > 22 or shift > .30:
        return result("implausible_background_motion")

    corners = _transform([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], matrix).astype(np.float32)
    screen = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    visible, _ = cv2.intersectConvexConvex(corners, screen)
    visible_fraction = float(visible / cv2.contourArea(corners))
    diagnostics["projected_board_visible_fraction"] = visible_fraction
    if visible_fraction < MIN_VISIBLE_BOARD:
        return result("projected_board_leaves_frame")

    projected_background = cv2.warpAffine(previous_mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
    shared = (projected_background > 0) & (current_mask > 0)
    shared_fraction = float(shared.mean())
    diagnostics["shared_background_fraction"] = shared_fraction
    if shared_fraction < .20:
        return result("insufficient_shared_background")
    projected = cv2.warpAffine(previous, matrix, (width, height))
    differences = current[shared].astype(np.float32) - projected[shared].astype(np.float32)
    offset = float(np.median(differences))
    adjusted_difference = np.abs(differences - offset)
    median_error = float(np.median(adjusted_difference))
    agreeing = float(np.mean(adjusted_difference <= 25))
    diagnostics.update(gray_median_offset=offset, gray_median_absolute_error=median_error,
                       gray_fraction_within_25=agreeing)
    if abs(offset) > 36 or median_error > 12 or agreeing < .60:
        return result("background_appearance_changed")

    gains = np.diag([sx, sy, 1.])
    native_matrix = np.linalg.inv(gains) @ np.vstack((matrix, [0, 0, 1])) @ gains
    low = np.maximum([0, 0], corners.min(axis=0)) / [sx, sy]
    high = np.minimum([width, height], corners.max(axis=0)) / [sx, sy]
    return result("background_registered", native_matrix[:2].tolist(), [*low.tolist(), *high.tolist()])
