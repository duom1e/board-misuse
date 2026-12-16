"""Create manual contact sheets from native video, without model overlays."""
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LOCKED = HERE.parent.parent / "occlusion_foodtrack_20261209/tracking_inputs.json"
FRAMES = {
    "fixed_red_pepper_to_box": (3415, 3436, 3445, 3455, 3466, 3474, 3479, 3480,
                                3481, 3482, 3483, 3484, 3485, 3486, 3488, 3495),
    "fixed_pink_slices_to_bowl": (5850, 5862, 5872, 5885, 5900, 5917, 5930, 5945,
                                  5956, 5964, 5968, 5973, 5978, 5982, 5986, 5995),
    "moving_pale_chunks": (4092, 4096, 4098, 4100, 4104, 4106, 4109, 4113,
                           4117, 4121, 4127, 4132, 4137, 4138, 4139, 4141),
    "moving_brown_cube": (17240, 17254, 17264, 17272, 17278, 17283, 17288, 17292,
                          17296, 17300, 17304, 17306, 17310, 17316, 17322, 17330),
}
# Insets indicate where to look in a landscape frame, including last target position and distractors.
CROPS = {
    "fixed_red_pepper_to_box": (0, 0, 660, 370),
    "fixed_pink_slices_to_bowl": (0, 220, 480, 715),
    "moving_pale_chunks": (130, 20, 690, 480),
    "moving_brown_cube": (0, 0, 640, 350),
}


def extract(cap, frame):
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    okay, bgr = cap.read()
    assert okay and cap.get(cv2.CAP_PROP_POS_FRAMES) == frame + 1
    return bgr


def main():
    source = json.loads(LOCKED.read_text(encoding="utf-8"))
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
    provenance = {}
    for e in source["episodes"]:
        eid = e["id"]
        if eid not in FRAMES:
            continue
        vid = e["source_id"]
        detail = source["sources"][vid]
        fps = detail["fps"]
        clip = ROOT / detail["project_relative_path"]
        with clip.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == detail["source_sha256"]
        cap = cv2.VideoCapture(str(clip))
        source_rows = []
        tw, th = 290, 220
        panel = Image.new("RGB", (tw * 4, th * 4), "#17202a")
        draw = ImageDraw.Draw(panel)
        for i, f in enumerate(FRAMES[eid]):
            bgr = extract(cap, f)
            photo = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).crop(CROPS[eid])
            thumb = ImageOps.contain(photo, (tw - 10, th - 32))
            y, x = (i // 4) * th, (i % 4) * tw
            panel.paste(thumb, (x + (tw - thumb.width) // 2, y + 29))
            draw.text((x + 10, y + 4), f"F{f}   {f/fps:.3f}s", font=font, fill="white")
            source_rows.append({"frame": f, "seconds": round(f/fps, 6),
                                "decoded_bgr_sha256": hashlib.sha256(bgr.tobytes()).hexdigest()})
        cap.release()
        panel.save(HERE / (eid + ".jpg"), quality=91)
        provenance[eid] = {"source_id": vid, "source_sha256": detail["source_sha256"],
                           "crop_xyxy": CROPS[eid], "fps": fps, "native_frames": source_rows}
    (HERE/"visual_frame_hashes.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

