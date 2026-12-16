"""Deterministic mock-video checks for the activity proxy."""

import json
from hashlib import sha256
from pathlib import Path
import time

import cv2
import numpy as np

from activity import frame_activity
from activity_sensitivity import frame_activity as frame_activity_sensitivity


def background():
    rng = np.random.default_rng(35)
    pic = rng.integers(0, 175, (322, 500, 3), dtype=np.uint8)
    pic = cv2.GaussianBlur(pic, (3, 3), 1.3)
    for n in range(150):
        x, y, side = [int(v) for v in rng.integers([6, 5, 5], [485, 308, 20])]
        color = (int(n * 38 % 230), int(n * 13 % 240), int(n * 17 % 238))
        cv2.rectangle(pic, (x, y), (x+side, y+side), color, -1)
    return pic


def main():
    reference = background()
    still = reference.copy()
    local = reference.copy()
    cv2.ellipse(local, (177, 144), (83, 38), 31, 0, 360, (50, 225, 245), -1)
    w, h = 500, 322
    matrix = cv2.getRotationMatrix2D((w/2, h/2), -4, 1.01)
    matrix[:, 2] += (17, -12)
    pan = cv2.warpAffine(reference, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    active_pan = cv2.warpAffine(local, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    uniform_exposure = np.minimum(reference.astype(np.int16) + 22, 255).astype(np.uint8)
    hsv_recolored = np.zeros((h,w,3), dtype=np.uint8)
    hsv_recolored[:] = (110, 232, 194)
    rng = np.random.default_rng(3)
    altered = rng.integers(30, 290, (h,w), dtype=np.uint16)
    hsv_recolored[..., 2] = np.clip(altered, 0, 255).astype(np.uint8)
    cut_1 = cv2.cvtColor(hsv_recolored, cv2.COLOR_HSV2BGR)
    recoloring_only = reference[:, :, ::-1].copy()
    checks = {"stable": still, "activity": local, "pan": pan, "pan_with_activity": active_pan,
              "exposure": uniform_exposure, "cut": cut_1, "similar_color_change": recoloring_only}
    versions = {"activity.py": frame_activity, "activity_sensitivity.py": frame_activity_sensitivity}
    result = {}
    for version, function in versions.items():
        rows = {}
        for name, current in checks.items():
            started = time.perf_counter()
            rows[name] = row = function(reference, current)
            spent = 1000*(time.perf_counter()-started)
            print(f"{version:25s} {name:20s} {row['reason']:35s} "
                  f"score={row['score']:.4f} cut={row['possible_cut']}    {spent:.1f} ms")
        invalid = function(None, still)
        assert not invalid["reliable"] and not invalid["possible_cut"]
        assert rows["stable"]["reliable"] and rows["stable"]["score"] == 0
        assert rows["pan"]["reliable"] and rows["pan"]["score"] < .08
        assert rows["exposure"]["reliable"] and rows["exposure"]["score"] < .08
        assert rows["activity"]["reliable"] and rows["activity"]["score"] > .10
        if version == "activity.py":
            assert not rows["pan_with_activity"]["reliable"]
            assert rows["pan_with_activity"]["reason"] == "registration_too_local"
        else:
            assert rows["pan_with_activity"]["reliable"] and rows["pan_with_activity"]["score"] > .10
        assert rows["cut"]["possible_cut"] and not rows["cut"]["reliable"]
        assert not rows["similar_color_change"]["possible_cut"]
        source = Path(__file__).with_name(version)
        result[version] = {"sha256": sha256(source.read_bytes()).hexdigest(), "checks": rows}
    artifact = Path(__file__).with_name("activity_synthetic_checks.json")
    artifact.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
