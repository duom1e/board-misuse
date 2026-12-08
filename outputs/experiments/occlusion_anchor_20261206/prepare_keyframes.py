"""Freeze and cache local benchmark clips and keyframes for anchor-source comparison."""
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
from PIL import Image
from ultralytics import YOLO


ROOT = Path("D:/CodexProjects/board-misuse")
OUT = Path(__file__).resolve().parent
EXPERIMENTS = OUT.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def find_clip(bvid):
    files = [p for p in (ROOT / "待导入视频").glob("*.mp4") if bvid in p.name]
    if len(files) != 1:
        raise ValueError(files)
    return files[0]


def decode(path, wanted):
    cap = cv2.VideoCapture(str(path))
    width, height, fps = (cap.get(key) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    frames = {}
    try:
        for frame in sorted(wanted):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, data = cap.read()
            if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != frame + 1:
                raise RuntimeError(f"Could not decode {path.name} frame {frame}")
            frames[frame] = data
    finally:
        cap.release()
    return int(width), int(height), fps, frames


def main():
    old_dir = EXPERIMENTS / "occlusion_events_20261205"
    known = {row["id"]: row for row in read(old_dir / "source_anchors.json")}
    fish = next(row for row in read(EXPERIMENTS / "occlusion_phase1_readonly/window_labels_reviewed.json")
                if row["source"] == "BV1wS4y1T78o")
    fish_absent = [row["frame_index"] for row in fish["rows"] if row["board_visible"] == "no"]
    pan_absent = read(old_dir / "replay_labels.json")["mobile_pan"]["no_board_frames"]
    specs = {
        "wood_board": (known["mobile_partial"]["video_id"], known["mobile_partial"]["sha256"],
                       list(range(3954, 4135, 30)), []),
        "white_board": ("BV1dHckzwEBA", "325b3279fac3c0280d5ffc04416ff11e70fff61b047adbc026f22182652a44cf",
                        list(range(3942, 4075, 30)), []),
        "potato_out_of_view": (known["mobile_pan"]["video_id"], known["mobile_pan"]["sha256"],
                               pan_absent, pan_absent),
        "fish_tray": (fish["source"], fish["video_sha256"], fish_absent, fish_absent),
    }
    manifests = {}
    caches = {}
    frame_dir = OUT / "keyframes"
    frame_dir.mkdir(exist_ok=True)
    for key, (bvid, expected, sample, negative) in specs.items():
        video = find_clip(bvid)
        actual = digest(video)
        if expected != actual:
            raise ValueError(f"Source changed for {bvid}")
        det_frame_numbers = list(range(3942, 4075, 6)) if key == "white_board" else sample if key == "fish_tray" else []
        width, height, fps, frames = decode(video, set(sample) | set(det_frame_numbers))
        records = []
        for frame in sample:
            image = Image.fromarray(cv2.cvtColor(frames[frame], cv2.COLOR_BGR2RGB))
            output = frame_dir / f"{key}_{frame:06d}.jpg"
            image.save(output, quality=96, subsampling=0)
            records.append({"frame": frame, "image": output.relative_to(OUT).as_posix(), "image_sha256": digest(output)})
        manifests[key] = {"id": key, "source": video.relative_to(ROOT).as_posix(), "video_id": bvid, "source_sha256": expected,
                          "fps": fps, "width": width, "height": height, "keyframes": records,
                          "confirmed_no_board_at": negative, "detector_frame_numbers": det_frame_numbers}
        if det_frame_numbers:
            caches[key] = [frames[frame] for frame in det_frame_numbers]
    write(OUT / "keyframes_manifest.json", {"sets": manifests, "selection": "Positive clips take a fixed one-second sequence. Negatives are previously manually verified. All clips were known to the project."})
    settings = read(ROOT / "outputs/active_models.json")
    models = {"default": settings["board"]["weights"], "candidate": settings["board_candidate_neg15"]["weights"]}
    sections = {}
    for model_id, weights in models.items():
        model = YOLO(weights)
        cases = {}
        for key, images in caches.items():
            output = []
            for start in range(0, len(images), 8):
                results = model.predict(images[start:start + 8], imgsz=640, conf=.01, rect=True, device=0, verbose=False)
                for p in results:
                    output.append([{"score": float(s), "xyxy": [float(v) for v in b]}
                                   for b, s in zip(p.boxes.xyxy.tolist(), p.boxes.conf.tolist())])
            original = manifests[key]["detector_frame_numbers"]
            assert len(original) == len(output)
            cases[key] = [{"frame": f, "raw": raw} for f, raw in zip(original, output)]
        sections[model_id] = {"weights": str(Path(weights).relative_to(ROOT)), "weights_sha256": digest(Path(weights)), "cases": cases}
    write(OUT / "transfer_yolo_raw.json", {"manifest_sha256": digest(OUT / "keyframes_manifest.json"), "models": sections})
    print({k: len(v["keyframes"]) for k, v in manifests.items()})


if __name__ == "__main__":
    main()
