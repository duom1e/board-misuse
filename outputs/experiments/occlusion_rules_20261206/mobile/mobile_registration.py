"""Replay frame-to-frame camera registration on prior fixed-weight detections."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

THRESHOLDS = {
    "ratio": 0.75, "ransac_px": 3.0, "min_inliers": 12, "min_inlier_fraction": 0.55,
    "min_source_x_span_fraction": 0.2, "min_source_y_span_fraction": 0.13,
    "min_source_hull_fraction": 0.01, "max_median_error_px": 2.0,
    "min_scale": 0.65, "max_scale": 1.55, "max_rotation_deg": 35.0,
    "area_guard": 0.60, "iou_threshold": 0.50
}
# Source-frame regions based on stills, with contours avoiding the board and central arms.
# Baskets and counter fixtures are only stationary proxies; their height can introduce parallax.
MANUAL_REGIONS = {
    "mobile_partial": [[4, 40, 165, 245], [180, 7, 300, 45], [585, 7, 810, 65]],
    "mobile_pan": [[10, 4, 167, 92], [182, 4, 288, 45], [590, 60, 630, 260]],
}
MOBILE_MODES = ("whole_image", "outside_history_box", "static_regions")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def decode_frames(video, indexes):
    capture = cv2.VideoCapture(str(video))
    frames = {}
    try:
        for index in sorted(indexes):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or capture.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
                raise RuntimeError(f"Unable to decode frame {index} from {video}")
            frames[index] = frame
    finally:
        capture.release()
    return frames


def feature_mask(shape, case, mode, box):
    height, width = shape
    mask = np.zeros((height, width), np.uint8) if mode == "static_regions" else np.full((height, width), 255, np.uint8)
    if mode == "static_regions":
        for x1, y1, x2, y2 in MANUAL_REGIONS[case]:
            mask[y1:y2, x1:x2] = 255
    if mode == "outside_history_box":
        x1, y1, x2, y2 = np.rint(box).astype(int)
        border = 16
        mask[max(y1-border, 0):min(y2+border, height), max(x1-border, 0):min(x2+border, width)] = 0
    if case == "mobile_partial":
        mask[:31, :160] = 0  # watermark
        mask[410:, 130:655] = 0  # subtitles
    return mask


def reciprocal_pairs(source_desc, dest_desc):
    if source_desc is None or dest_desc is None or min(len(source_desc), len(dest_desc)) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    ratio = THRESHOLDS["ratio"]
    reverse = {a.queryIdx: a.trainIdx for pair in matcher.knnMatch(dest_desc, source_desc, k=2)
               if len(pair) == 2 for a, b in [pair] if a.distance < ratio * b.distance}
    return [a for pair in matcher.knnMatch(source_desc, dest_desc, k=2)
            if len(pair) == 2 for a, b in [pair]
            if a.distance < ratio * b.distance and reverse.get(a.trainIdx) == a.queryIdx]


def fit_motion(src, dst, case, mode, history_box):
    height, width = src.shape[:2]
    sift = cv2.SIFT_create(nfeatures=1250, contrastThreshold=0.024)
    src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    dst_gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
    src_features, src_desc = sift.detectAndCompute(src_gray, feature_mask(src_gray.shape, case, mode, history_box))
    dst_features, dst_desc = sift.detectAndCompute(dst_gray, feature_mask(dst_gray.shape, case, "whole_image", history_box))
    matches = reciprocal_pairs(src_desc, dst_desc)
    quality = {"source_keypoints": len(src_features), "dest_keypoints": len(dst_features),
               "n_matches": len(matches), "accepted": False}
    if len(matches) < THRESHOLDS["min_inliers"]:
        quality["reject"] = ["insufficient_matches"]
        return None, quality
    source = np.array([src_features[m.queryIdx].pt for m in matches], dtype=np.float32)
    dest = np.array([dst_features[m.trainIdx].pt for m in matches], dtype=np.float32)
    return fit_similarity(source, dest, width, height, quality)


def fit_similarity(source, dest, width, height, quality):
    if len(source) < THRESHOLDS["min_inliers"]:
        quality["reject"] = ["insufficient_matches"]
        return None, quality
    matrix, inliers = cv2.estimateAffinePartial2D(
        source, dest, ransacReprojThreshold=THRESHOLDS["ransac_px"], maxIters=3000, confidence=.995,
        refineIters=15
    )
    if matrix is None or inliers is None:
        quality["reject"] = ["fit_failed"]
        return None, quality
    good = inliers[:, 0].astype(bool)
    a, b = source[good], dest[good]
    if not len(a):
        quality["reject"] = ["no_inliers"]
        return None, quality
    points = cv2.transform(a[None, :, :], matrix)[0]
    median = float(np.median(np.linalg.norm(points - b, axis=1)))
    hull_fraction = float(cv2.contourArea(cv2.convexHull(a)) / (width * height))
    rotation = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    quality.update(
        inliers=int(good.sum()), inlier_fraction=float(good.mean()),
        source_x_span_fraction=float(np.ptp(a[:, 0]) / width),
        source_y_span_fraction=float(np.ptp(a[:, 1]) / height),
        source_hull_fraction=hull_fraction, median_error_px=median, scale=scale,
        rotation_deg=rotation, matrix=matrix.tolist()
    )
    checks = {
        "min_inliers": quality["inliers"] >= THRESHOLDS["min_inliers"],
        "min_inlier_fraction": quality["inlier_fraction"] >= THRESHOLDS["min_inlier_fraction"],
        "min_source_x_span_fraction": quality["source_x_span_fraction"] >= THRESHOLDS["min_source_x_span_fraction"],
        "min_source_y_span_fraction": quality["source_y_span_fraction"] >= THRESHOLDS["min_source_y_span_fraction"],
        "min_source_hull_fraction": hull_fraction >= THRESHOLDS["min_source_hull_fraction"],
        "max_median_error_px": median <= THRESHOLDS["max_median_error_px"],
        "scale_range": THRESHOLDS["min_scale"] <= scale <= THRESHOLDS["max_scale"],
        "max_rotation_deg": abs(rotation) <= THRESHOLDS["max_rotation_deg"]
    }
    quality["reject"] = [name for name, passed in checks.items() if not passed]
    quality["accepted"] = not quality["reject"]
    return matrix if quality["accepted"] else None, quality


def lk_track(source_frame_id, target_frame_id, images, history_box, case):
    """Track only features surviving all intermediates, with forward-backward checks."""
    source_image = images[source_frame_id]
    height, width = source_image.shape
    mask = feature_mask(source_image.shape, case, "static_regions", history_box)
    start = cv2.goodFeaturesToTrack(source_image, 450, .01, 5, mask=mask, blockSize=7)
    quality = {"accepted": False, "initial_points": len(start) if start is not None else 0}
    if start is None:
        return None, quality | {"reject": ["no_corners"]}
    previous = source_image
    points = start
    lk_options = {"winSize": (21, 21), "maxLevel": 3,
                  "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01)}
    for idx in range(source_frame_id+1, target_frame_id+1):
        current = images[idx]
        forward, status_forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **lk_options)
        if forward is None:
            return None, quality | {"reject": ["flow_failed"], "failed_frame": idx}
        reverse, status_reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **lk_options)
        if reverse is None:
            return None, quality | {"reject": ["reverse_flow_failed"], "failed_frame": idx}
        consistent = np.linalg.norm(points[:, 0] - reverse[:, 0], axis=1) <= 1.3
        good = status_forward[:, 0].astype(bool) & status_reverse[:, 0].astype(bool) & consistent
        prev_x, prev_y = forward[:,0,0], forward[:,0,1]
        good &= (prev_x >= 3) & (prev_x < width-3) & (prev_y >= 3) & (prev_y < height-3)
        points = forward[good]
        start = start[good]
        previous = current
        if len(points) < THRESHOLDS["min_inliers"]:
            return None, quality | {"reject": ["too_few_surviving_tracks"], "failed_frame": idx,
                                    "surviving_tracks": len(points)}
    quality["surviving_tracks"] = len(points)
    return fit_similarity(start[:,0], points[:,0], width, height, quality)


def area(box):
    return max(0, box[2]-box[0])*max(0, box[3]-box[1])


def iou(a, b):
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap / (area(a)+area(b)-overlap)


def corners(box):
    x1, y1, x2, y2 = box
    return np.array([[x1,y1], [x2,y1], [x2,y2], [x1,y2]], dtype=np.float32)


def project(box, matrix, width, height):
    transformed = cv2.transform(corners(box)[None, :, :], matrix)[0]
    lo, hi = transformed.min(axis=0), transformed.max(axis=0)
    return [float(v) for v in np.clip([lo[0], lo[1], hi[0], hi[1]], 0, [width,height,width,height])]


def box_metrics(box, ref, width, height):
    fraction = area(box) / (width * height)
    return {"box": box, "iou": iou(box,ref) if ref is not None else None,
            "area_fraction": fraction, "locatable_by_area_rule": 0 < fraction < THRESHOLDS["area_guard"]}


def largest_confidence(candidates):
    return max(candidates, key=lambda b: b["score"])["xyxy"]


def pair_metrics(case, anchor, target, box, ref, frames, manual_box=None):
    height, width = frames[target].shape[:2]
    result = {"case": case, "anchor": anchor, "target": target, "reference_box": ref,
              "raw_hold": box_metrics(box, ref, width, height), "transforms": {}}
    if manual_box is not None:
        result["manual_anchor_raw_hold"] = box_metrics(manual_box, ref, width, height)
    for mode in MOBILE_MODES:
        matrix, quality = fit_motion(frames[anchor], frames[target], case, mode, box)
        mode_result = {"registration": quality}
        if matrix is not None:
            mode_result["projected"] = box_metrics(project(box, matrix, width, height), ref, width, height)
            if manual_box is not None:
                mode_result["manual_anchor_projected"] = box_metrics(project(manual_box, matrix, width, height), ref, width, height)
        result["transforms"][mode] = mode_result
    return result


def synthetic_control(source, box, motion_x, feature_mode):
    height, width = source.shape[:2]
    matrix = cv2.getRotationMatrix2D((width/2, height/2), 7.0, .94)
    matrix[:, 2] += [motion_x, 18]
    target = cv2.warpAffine(source, matrix, (width, height))
    target[125:280, 250:480] = 35
    truth = project(box, matrix, width, height)
    matrix_hat, quality = fit_motion(source, target, "mobile_partial", feature_mode, box)
    info = {"feature_mode": feature_mode, "known_affine": matrix.tolist(), "occluder": [250,125,480,280], "registration": quality,
            "raw_hold": box_metrics(box, truth, width, height)}
    if matrix_hat is not None:
        actual = cv2.transform(corners(box)[None, :, :], matrix)[0]
        recovered = cv2.transform(corners(box)[None, :, :], matrix_hat)[0]
        info["corner_error_px"] = np.linalg.norm(actual-recovered, axis=1).tolist()
        info["corrected"] = box_metrics(project(box, matrix_hat, width, height), truth, width, height)
    return info


def summarize(pairs, has_reference):
    expected = pairs if not has_reference else [a for a in pairs if a["reference_box"] is not None]
    out = {"n_pairs": len(pairs), "n_geometry_reference": len(expected) if has_reference else 0}
    for mode in ("raw_hold", *MOBILE_MODES):
        boxes = [p["raw_hold"] if mode == "raw_hold" else p["transforms"][mode].get("projected")
                 for p in expected]
        area_valid = [b for b in boxes if b and b["locatable_by_area_rule"]]
        result = {"emits_box": sum(bool(b and area(b["box"])) for b in boxes),
                  "locatable_after_input_and_output_area_guard": sum(
                      bool(p["raw_hold"]["locatable_by_area_rule"] and b and b["locatable_by_area_rule"])
                      for p, b in zip(expected, boxes)
                  )}
        if has_reference:
            result.update(
                passes_iou_alone=sum(bool(b and b["iou"] >= THRESHOLDS["iou_threshold"]) for b in boxes),
                passes_output_area_and_iou=sum(b["iou"] >= THRESHOLDS["iou_threshold"] for b in area_valid),
                passes_input_output_area_and_iou=sum(
                    bool(p["raw_hold"]["locatable_by_area_rule"] and b and b["locatable_by_area_rule"]
                         and b["iou"] >= THRESHOLDS["iou_threshold"]) for p, b in zip(expected, boxes)
                )
            )
        out[mode] = result
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/CodexProjects/board-misuse"))
    args = parser.parse_args()
    root = args.root
    experiments = root/"outputs"/"experiments"
    prior = experiments/"occlusion_events_20261205"
    output = experiments/"occlusion_rules_20261206"/"mobile"
    output.mkdir(parents=True, exist_ok=True)
    data_path = prior/"frozen_yolo_replay.json"
    source_path = prior/"source_anchors.json"
    supplemental_path = prior/"supplemental_review_labels.json"
    label_path = experiments/"occlusion_rules_20261206"/"labels"/"first_person_board_labels.json"
    data, supplemental = read_json(data_path), read_json(supplemental_path)
    srcs = {s["id"]: s for s in read_json(source_path)}
    partial = data["cases"]["mobile_partial"]
    pan = data["cases"]["mobile_pan"]
    default_path = experiments/"occlusion_rules_20261206"/"two_frozen_weights.json"
    default_data = read_json(default_path)["default_predictions"] if default_path.is_file() else {}
    prior_refs = {int(f): b for f, b in supplemental["mobile_reference_visible_box_xyxy"].items()}
    refs = {}
    # Source-only approximate anchor boxes for the two prior historical forecasts.
    manual_anchor_boxes = {4026: [192, 29, 623, 360], 4086: [217, 64, 623, 397]}
    if label_path.is_file():
        manual_labels = read_json(label_path)
        for row in manual_labels["labels"]:
            if row.get("visible_bounding_box_xyxy") is not None:
                refs[row["frame"]] = row["visible_bounding_box_xyxy"]
                if row["frame"] in manual_anchor_boxes:
                    manual_anchor_boxes[row["frame"]] = row["visible_bounding_box_xyxy"]
    else:
        refs = prior_refs
    frame_id_sets = {
        "mobile_partial": {r["frame"] for r in partial},
        "mobile_pan": {r["frame"] for r in pan} | {2598}
    }
    frames = {}
    for case, indexes in frame_id_sets.items():
        video = root/srcs[case]["source"]
        if hash_file(video) != srcs[case]["sha256"]:
            raise ValueError(f"Source hash changed for {case}")
        frames[case] = decode_frames(video, indexes)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    naturally_held = [
        pair_metrics("mobile_partial", p["held_from"], p["frame"], largest_confidence(p["hold"]),
                     refs.get(p["frame"]), frames["mobile_partial"], manual_anchor_boxes.get(p["held_from"]))
        for p in partial if p["held_from"] is not None
    ]
    pan_anchor, anchor_box = 2604, largest_confidence(next(p["own"] for p in pan if p["frame"] == 2604))
    pan_labels = read_json(prior/"replay_labels.json")["mobile_pan"]
    future = pan_labels["no_board_frames"]
    forced_pan = [pair_metrics("mobile_pan", pan_anchor, index, anchor_box, None, frames["mobile_pan"])
                  for index in future]
    diagnostic_pan = [pair_metrics("mobile_pan", a, b, anchor_box, None, frames["mobile_pan"])
                      for a, b in [(2598, 2604), (2604, 2610), (2634, 2640), (2640, 2646), (2646, 2652)]]
    prior_two_pairs = [
        pair_metrics("mobile_partial", p["held_from"], p["frame"], largest_confidence(p["hold"]),
                     prior_refs[p["frame"]], frames["mobile_partial"], manual_anchor_boxes.get(p["held_from"]))
        for p in partial if p["frame"] in prior_refs and p["held_from"] is not None
    ]
    controls = {
        "moderate_warp_static_regions": synthetic_control(frames["mobile_partial"][4026], manual_anchor_boxes[4026], -15, "static_regions"),
        "stronger_warp_static_regions": synthetic_control(frames["mobile_partial"][4026], manual_anchor_boxes[4026], -52, "static_regions"),
        "stronger_warp_full_image": synthetic_control(frames["mobile_partial"][4026], manual_anchor_boxes[4026], -52, "whole_image")
    }
    default_held, default_current = [], {}
    last_frame, last_current = None, []
    for row in default_data.get("mobile_partial", []):
        frame = row["frame"]
        current = [prediction for prediction in row["raw"] if prediction["score"] >= .25]
        if current:
            default_current[frame] = current
            last_frame, last_current = frame, current
        elif last_frame is not None and frame-last_frame <= srcs["mobile_partial"]["fps"]:
            default_held.append(pair_metrics("mobile_partial", last_frame, frame, largest_confidence(last_current),
                                            refs.get(frame), frames["mobile_partial"]))
    candidate_current = {p["frame"]:p["own"] for p in partial if p["own"]}
    height, width = frames["mobile_partial"][4026].shape[:2]

    def dense_method_summary(current, pairs):
        active = [fr for fr in sorted(refs) if fr in frames["mobile_partial"]]
        base = {
            "n_labels": len(active),
            "emits_current": len(set(active) & current.keys()),
            "correct_locatable_current": sum(
                any(area(box["xyxy"])/(width*height) < THRESHOLDS["area_guard"]
                    and iou(box["xyxy"],refs[fr]) >= THRESHOLDS["iou_threshold"]
                    for box in current.get(fr, [])) for fr in active
            )
        }
        add = summarize(pairs, True)
        return {
            **base,
            "correct_locatable_current_plus_held": {
                key: base["correct_locatable_current"] + add[key]["passes_input_output_area_and_iou"]
                for key in ("raw_hold", *MOBILE_MODES)
            }
        }

    flow_cases = {
       "candidate_partial": naturally_held,
       "default_partial": default_held,
       "forced_pan": forced_pan,
    }
    options = {
       "features": "goodFeaturesToTrack, max corners 450, quality .01, spacing 5 px, block 7",
       "pyramid": "PyrLK, 21x21 window, maxLevel=3, 25 steps, epsilon=0.01",
       "step_validation": "tracking must survive every frame, forward-backward <=1.3 px, 3 px within border",
       "geometry": "same feature mask and cumulative similarity threshold as static SIFT",
    }
    full_size_gray = {}
    for case in ("mobile_partial", "mobile_pan"):
        intervals = [(p["anchor"],p["target"]) for pairs in flow_cases.values() for p in pairs if p["case"]==case]
        indexes = {f for start,stop in intervals for f in range(start,stop+1)}
        original = decode_frames(root/srcs[case]["source"], indexes)
        full_size_gray[case] = {f:cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) for f,img in original.items()}
    sequential_flow = {}
    for name, pairs in flow_cases.items():
        rows = []
        for pair in pairs:
            source, target = pair["anchor"], pair["target"]
            historical = pair["raw_hold"]["box"]
            case = pair["case"]
            matrix, quality = lk_track(source, target, full_size_gray[case], historical, case)
            flow_result = {"anchor": source, "target":target, "quality":quality}
            if matrix is not None:
                h, w = full_size_gray[case][source].shape
                flow_result["projected"] = box_metrics(project(historical,matrix,w,h),pair["reference_box"],w,h)
                if "manual_anchor_raw_hold" in pair:
                    manual_box = pair["manual_anchor_raw_hold"]["box"]
                    flow_result["manual_projected"] = box_metrics(project(manual_box,matrix,w,h),pair["reference_box"],w,h)
            rows.append(flow_result)
        sequential_flow[name] = {"n":len(rows),"accepted":sum(v["quality"]["accepted"] for v in rows),
            "usable_both_area_and_iou":sum(
                p["raw_hold"]["locatable_by_area_rule"] and r.get("projected",{}).get("locatable_by_area_rule",False)
                and r["projected"]["iou"] is not None and r["projected"]["iou"] >= THRESHOLDS["iou_threshold"]
                for p,r in zip(pairs,rows)
            ),"rows":rows}

    result = {
        "kind": "development_only",
        "thresholds": THRESHOLDS,
        "model_sha256": data["model_sha256"],
        "inputs_sha256": {p.name: hash_file(p) for p in [data_path, source_path, supplemental_path]},
        "labels_sha256": hash_file(label_path) if label_path.is_file() else None,
        "sources_sha256": {key: srcs[key]["sha256"] for key in frames},
        "manual_regions_xyxy": MANUAL_REGIONS,
        "manual_anchor_boxes_xyxy": manual_anchor_boxes,
        "natural_mobile_partial": naturally_held,
        "summary_natural_mobile_geometry": summarize(naturally_held, True),
        "prior_two_matched_labels": summarize(prior_two_pairs, True),
        "prior_two_details": prior_two_pairs,
        "default_natural_mobile_partial": default_held,
        "default_held_summary": summarize(default_held, True),
        "dense_method_summary": {
            "candidate": dense_method_summary(candidate_current, naturally_held),
            "default": dense_method_summary(default_current, default_held) if default_data else None
        },
        "forced_extended_pan_hold": forced_pan,
        "summary_forced_extended_pan": summarize(forced_pan, False),
        "pan_adjacent_sample_registration": diagnostic_pan,
        "synthetic_control": controls,
        "sequential_flow": sequential_flow,
        "sequential_flow_options": options,
        "default_replay_sha256": hash_file(default_path) if default_path.is_file() else None,
        "notes": [
            "No YOLO executed. These forecasts reuse cached detections at 5 Hz, threshold .25.",
            "Reference boxes are approximate visible-board boxes, not full amodal masks.",
            "Natural mobile pan has no eligible candidate-model history at the confirmed out-of-view samples. Extended hold is counterfactual.",
            "Whole-image features and case-specific masks are ablations. Stable fixtures are imperfect proxies for the counter plane.",
            "Synthetic control applies a whole-frame affine + a rectangular overlay; natural results are evaluated separately.",
        ]
    }
    (output/"mobile_registration_results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k.startswith("summary") or k in
                      ("prior_two_matched_labels", "dense_method_summary")},indent=2))


if __name__ == "__main__":
    main()
