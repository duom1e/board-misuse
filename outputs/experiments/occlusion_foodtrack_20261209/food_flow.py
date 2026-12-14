"""Conservative causal sparse-flow propagation of one automatically detected food box."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


MIN_POINTS = 8
MIN_GRID_CELLS = 3
MIN_SPAN = .24
FORWARD_BACKWARD_ERROR = 1.4
RANSAC_ERROR = 2.
MIN_INLIER_FRACTION = .65
PATCH_SIZE = 11
LK_OPTIONS = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01),
}


@dataclass(frozen=True)
class FlowState:
    box: tuple[float, float, float, float]
    seed_box: tuple[float, float, float, float]
    gray: np.ndarray
    points: np.ndarray
    seed_points: np.ndarray
    seed_patches: np.ndarray
    initial_points: int
    scale: float = 1.
    angle: float = 0.


def gray_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[2] != 3 or min(frame.shape[:2]) < 24):
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def support(points, box):
    left, top, right, bottom = box
    normal = (points - (left, top)) / (right - left, bottom - top)
    indices = np.clip((normal * 3).astype(int), 0, 2)
    cells = int(np.unique(indices[:, 0] + 3 * indices[:, 1]).size)
    spans = [float(v) for v in np.ptp(normal, axis=0)]
    return cells, spans


def sufficient(points, box):
    cells, spans = support(points, box)
    return cells >= MIN_GRID_CELLS and min(spans) >= MIN_SPAN


def point_patches(gray, points):
    return np.stack([cv2.getRectSubPix(gray, (PATCH_SIZE, PATCH_SIZE), tuple(p)).ravel() for p in points]
                    ).astype(np.float32)


def initialize(frame_bgr, xyxy):
    """Seed on image corners inside a food box; use None when visual support is too weak."""
    gray = gray_frame(frame_bgr)
    box = np.asarray(xyxy, dtype=float)
    if gray is None or box.shape != (4,) or not np.isfinite(box).all():
        return None
    left, top, right, bottom = box
    height, width = gray.shape
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None
    w, h = right - left, bottom - top
    if min(w, h) < 24:
        return None
    inner = .14
    inset_x, inset_y = max(4, inner*w), max(4, inner*h)
    mask = np.zeros_like(gray)
    mask[math.ceil(top+inset_y):math.floor(bottom-inset_y),
         math.ceil(left+inset_x):math.floor(right-inset_x)] = 255
    points = cv2.goodFeaturesToTrack(gray, 130, .015, max(3., min(w, h) / 22), mask=mask, blockSize=5)
    b = tuple(float(v) for v in box)
    if points is None or len(points) < MIN_POINTS:
        return None
    points = points.reshape(-1, 2)
    if not sufficient(points, b):
        return None
    return FlowState(b, b, gray, points, points, point_patches(gray, points), len(points))


def patch_agreement(seed, current):
    first = seed - seed.mean(axis=1, keepdims=True)
    second = current - current.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    ncc = np.divide(np.sum(first * second, axis=1), denom,
                    out=np.zeros(len(seed), dtype=np.float32), where=denom > 1e-6)
    gray_shift = abs(seed.mean(axis=1) - current.mean(axis=1))
    valid = (ncc >= .45) & (gray_shift <= 45)
    return valid, ncc


def transform_box(box, matrix, width, height):
    x1, y1, x2, y2 = box
    corners = np.float32([[[x1,y1], [x2,y1], [x2,y2], [x1,y2]]])
    quad = cv2.transform(corners, matrix)[0]
    canvas = np.float32([[0,0], [width,0], [width,height], [0,height]])
    shared, _ = cv2.intersectConvexConvex(quad, canvas)
    quad_area = cv2.contourArea(quad)
    visible = min(1., max(0., float(shared) / quad_area)) if quad_area else 0.
    lower = np.maximum([0, 0], quad.min(axis=0))
    upper = np.minimum([width, height], quad.max(axis=0))
    clipped = (*map(float, lower), *map(float, upper))
    return clipped, visible


def advance(state, frame_bgr):
    """Advance one native frame. Rejection invalidates this chain until a new detector seed."""
    diagnostics = {"seed_points": state.initial_points, "previous_points": len(state.points)}

    def reject(reason):
        return None, {**diagnostics, "reason": reason, "accepted": False}

    gray = gray_frame(frame_bgr)
    if gray is None or gray.shape != state.gray.shape:
        return reject("frame_shape_changed")
    height, width = gray.shape
    previous = np.ascontiguousarray(state.points.reshape(-1, 1, 2))
    arriving, fwd, _ = cv2.calcOpticalFlowPyrLK(state.gray, gray, previous, None, **LK_OPTIONS)
    if arriving is None or fwd is None:
        return reject("forward_flow_failed")
    backward, bck, _ = cv2.calcOpticalFlowPyrLK(gray, state.gray, arriving, None, **LK_OPTIONS)
    if backward is None or bck is None:
        return reject("backward_flow_failed")

    candidates = arriving.reshape(-1, 2)
    x, y = candidates.T
    margin = PATCH_SIZE / 2
    good = (fwd.ravel().astype(bool) & bck.ravel().astype(bool)
            & (np.linalg.norm(previous[:, 0] - backward[:, 0], axis=1) <= FORWARD_BACKWARD_ERROR)
            & (margin <= x) & (x < width-margin) & (margin <= y) & (y < height-margin))
    current = candidates[good]
    first = state.seed_points[good]
    patches = state.seed_patches[good]
    diagnostics["forward_backward_points"] = len(current)
    if len(current) < MIN_POINTS:
        return reject("insufficient_bidirectional_tracks")

    keep, correlation = patch_agreement(patches, point_patches(gray, current))
    diagnostics["appearance_median_ncc"] = float(np.median(correlation))
    diagnostics["appearance_points"] = int(np.count_nonzero(keep))
    if np.count_nonzero(keep) < max(MIN_POINTS, math.ceil(.50*len(current))):
        return reject("seed_appearance_lost")
    first, current, patches = first[keep], current[keep], patches[keep]

    matrix, fit = cv2.estimateAffinePartial2D(first, current, method=cv2.RANSAC,
                                              ransacReprojThreshold=RANSAC_ERROR,
                                              maxIters=1500, confidence=.99, refineIters=10)
    if matrix is None or fit is None or not np.isfinite(matrix).all():
        return reject("similarity_fit_failed")
    inliers = fit.ravel().astype(bool)
    n_fit = int(np.count_nonzero(inliers))
    diagnostics.update(inliers=n_fit, inlier_fraction=n_fit/len(current))
    if n_fit < max(MIN_POINTS, math.ceil(MIN_INLIER_FRACTION*len(current)),
                   math.ceil(.25*state.initial_points)):
        return reject("insufficient_motion_consensus")

    first, current, patches = first[inliers], current[inliers], patches[inliers]
    grid_cells, spans = support(first, state.seed_box)
    diagnostics.update(inlier_grid_cells=grid_cells, relative_point_span=spans)
    if grid_cells < MIN_GRID_CELLS or min(spans) < MIN_SPAN:
        return reject("spatially_concentrated_tracks")

    scale = math.hypot(matrix[0,0], matrix[1,0])
    angle = math.degrees(math.atan2(matrix[1,0], matrix[0,0]))
    box, visible = transform_box(state.seed_box, matrix, width, height)
    diagnostics.update(scale=scale, rotation_degrees=angle, visible_fraction=visible)
    if visible < .90:
        return reject("box_leaves_frame")
    if (not .66 <= scale <= 1.5 or not .84 <= scale/state.scale <= 1.19 or abs(angle) > 35
            or abs(angle-state.angle) > 18):
        return reject("implausible_scale_or_rotation")
    prev_center = np.asarray(state.box).reshape(2, 2).mean(axis=0)
    center = np.asarray(box).reshape(2, 2).mean(axis=0)
    if np.linalg.norm(center-prev_center) > max(18, .4*min(state.box[2]-state.box[0], state.box[3]-state.box[1])):
        return reject("implausible_single_step_displacement")

    new_state = FlowState(box, state.seed_box, gray, current, first, patches, state.initial_points, scale, angle)
    return new_state, {**diagnostics, "reason": "propagated", "accepted": True}
