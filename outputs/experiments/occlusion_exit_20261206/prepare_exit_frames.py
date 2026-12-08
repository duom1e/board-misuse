"""Freeze dense camera-exit windows from reviewed local originals."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("D:/CodexProjects/board-misuse")
OUT = Path(__file__).resolve().parent
EXPERIMENTS = OUT.parent
SAMPLE_STEP = 6
SPECS = {
    "green_pan": {
        "source_id": "BV1nm4y1Z7qs", "sha256": "88157b0758390eef4ef224274ff01d03ed9b6c8a5b3347dfb5b2b530e9a3e1b1",
        "video_range": [2550, 2712], "positive": [2550, 2622], "uncertain": [2628, 2646],
        "negative": [2652, 2706], "review": "Prior reviewers established first certain original-frame exit F2649. Fast motion and edge frames excluded initially.",
    },
    "wood_hold_cut": {
        "source_id": "BV1UALG6XEPE", "sha256": "7441ceef49b2b058771c2316aba15ebf4f318bd1ef650e9df36e13bbd0345298",
        "video_range": [3954, 4182], "positive": [3954, 4134], "uncertain": [4140, 4182],
        "review": "Existing 31-frame annotations are positive. Verified edit F4138 to F4139. Post-cut frames require additional visual review.",
    },
}


def write(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def frame_states(plan):
    return {frame: next((s for s in ("positive", "negative", "uncertain")
                         if s in plan and plan[s][0] <= frame <= plan[s][1]), "uncertain")
            for frame in range(plan["video_range"][0], 1 + plan["video_range"][1], SAMPLE_STEP)}


def decode(video, numbers):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        for frame in numbers:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = cap.read()
            if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != frame + 1:
                raise RuntimeError(f"Failed decoding {video.name} F{frame}")
            yield fps, frame, bgr
    finally:
        cap.release()


def main():
    all_videos = list((ROOT / "待导入视频").glob("*.mp4"))
    cases = {}
    for key, plan in SPECS.items():
        video, = [p for p in all_videos if plan["source_id"] in p.name]
        assert digest(video) == plan["sha256"]
        folder = OUT / "frames" / key
        folder.mkdir(parents=True, exist_ok=True)
        states = frame_states(plan)
        rows = []
        grid = Image.new("RGB", (1500, 161 * ((len(states) + 5) // 6)), "#f2f5f7")
        draw = ImageDraw.Draw(grid)
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
        for index, (fps, f, bgr) in enumerate(decode(video, states)):
            assert fps == 30.0
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            path = folder / f"f{f:06d}.jpg"
            img.save(path, quality=96, subsampling=0)
            rows.append({"frame": f, "sha256": digest(path), "file": path.relative_to(OUT).as_posix(),
                         "time_s": round(f / fps, 6), "initial_state": states[f]})
            img.thumbnail((242, 133))
            x, y = 5 + index % 6 * 250, 3 + index // 6 * 161
            grid.paste(img, (x, y))
            draw.text((x, y + 135), f"F{f}  {states[f]}", font=font, fill="#23384c")
        grid.save(OUT / f"{key}_review.jpg", quality=94)
        cases[key] = {**plan, "source": video.relative_to(ROOT).as_posix(), "fps": fps, "rows": rows}
    write(OUT / "frame_manifest.json", {"case_scope": "Known project videos, developmental causal replay.", "cases": cases})
    print({key: len(case["rows"]) for key, case in cases.items()})


if __name__ == "__main__":
    main()
