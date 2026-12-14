"""Rebuild manually selected tracking control and seed annotations from local native video."""
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
PRIOR = ROOT / "outputs/experiments/occlusion_transition_20261209"

CONTROLS = [
    ("fixed_red_pepper_to_box", 3485, "out_of_view_or_removed", True,
     "画面左侧蓝扣盒被操作者带出画面；盒中的目标椒片已随盒移走。板上的两个孤立椒片和散籽不在预标批次内。"),
    ("fixed_pink_slices_to_bowl", 5986, "merged_or_unidentifiable", True,
     "第二趟把同色余片装入同一白碗并用手整理。仍可辨认碗内粉色食材，但第一趟与第二趟的薄片重叠，不能确定原批次的边界。"),
    ("moving_brown_cube", 17306, "occluded_unknown", True,
     "手臂经过左侧透明盒，遮挡一部分原批次与相邻条块。盒及部分棕色条块仍在，无法从这一帧确认原批次的完整范围，不作缺失计分。"),
    ("moving_pale_chunks", 4127, "merged_or_unidentifiable", True,
     "新加入的浅棕白切块经手整理后与原有白篮内的同形食材混合，一些区域还有刀挡。看得见篮内同类食材，无法建立原目标批次的独立框。"),
    ("moving_pale_chunks", 4141, "out_of_view_or_removed", False,
     "F4138仍是案板和白篮，F4139已剪切到灶台和锅具。原目标食材、篮子及案板均不在画面。"),
]

SEEDS = [
    ("fixed_pink_slices_to_bowl", 5724, "board", [25, 259, 180, 465],
     "画面左侧第一趟要移出的粉片还在板面，手正向左侧收拢，右下被手遮挡；框是当前暴露部分的近似范围，排除右侧散片。"),
    ("moving_pale_chunks", 4058, "board", [39, 138, 211, 247],
     "圆木板左缘沿对角线排列的最后一小组浅色切块尚未被铲起，手此刻在这组切块右侧，排除篮子内的其他食材。"),
]


def get_episodes():
    episodes = {}
    for camera in ("fixed", "mobile"):
        d = json.loads((PRIOR / f"prelabel_{camera}/transition_truth.json").read_text(encoding="utf-8-sig"))
        for e in d["episodes"]:
            episodes[e["id"]] = (e, d["sources"][e["source_id"]])
    return episodes


def native_frame(source, frame):
    path = ROOT / source["project_relative_path"]
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.isOpened()
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, bgr = cap.read()
        assert ok and bgr is not None and cap.get(cv2.CAP_PROP_POS_FRAMES) == frame + 1
        assert list(bgr.shape[1::-1]) == source["native_wh"]
        return bgr, hashlib.sha256(bgr.tobytes()).hexdigest()
    finally:
        cap.release()


def write_evidence(pairs):
    width, height = 380, 269
    im = Image.new("RGB", (width*3, height*((len(pairs)+2)//3)), "#182333")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
    small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 15)
    for idx, (record, bgr) in enumerate(pairs):
        xx, yy = idx%3*width, idx//3*height
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        preview = ImageOps.contain(pil, (width-12, height-49))
        native_box = record.get("food_box")
        if native_box:
            factors = [preview.width/pil.width, preview.height/pil.height] * 2
            ImageDraw.Draw(preview).rectangle([v*f for v, f in zip(native_box, factors)], outline="#e737ff", width=2)
        im.paste(preview, (xx+(width-preview.width)//2, yy+48+(height-49-preview.height)//2))
        draw.text((xx+7, yy+3), f"{record['episode']}   F{record['frame']}", font=font, fill="#e7f8ff")
        draw.text((xx+7, yy+27), record.get("kind", "pre-transfer " + record.get("state", "")),
                  font=small, fill="#ffc684")
    im.save(HERE / "control_and_seed_evidence.jpg", quality=94)


def main():
    episodes = get_episodes()
    controls, seeds, evidence = [], [], []
    for episode, frame, kind, same_shot, observation in CONTROLS:
        e, source = episodes[episode]
        image, sha = native_frame(source, frame)
        before = e["anchors"][-1]
        assert before["state"] == "container" and frame > before["frame"]
        _, previous_sha = native_frame(source, before["frame"])
        assert previous_sha == before["decoded_bgr_sha256"]
        record = {
            "episode": episode, "source_id": e["source_id"], "frame": frame, "kind": kind,
            "same_shot": same_shot, "age_from_container_anchor_seconds": round((frame-before["frame"])/source["fps"], 6),
            "control_seed": {k: before[k] for k in ("frame", "food_box", "state", "decoded_bgr_sha256")},
            "decoded_bgr_sha256": sha, "observation": observation,
        }
        controls.append(record)
        evidence.append((record, image))
    for episode, frame, state, food_box, observation in SEEDS:
        e, source = episodes[episode]
        image, sha = native_frame(source, frame)
        assert frame not in {a["frame"] for a in e["anchors"]}
        h, w = image.shape[:2]
        assert 0 <= food_box[0] < food_box[2] <= w and 0 <= food_box[1] < food_box[3] <= h
        record = {
            "episode": episode, "source_id": e["source_id"], "frame": frame, "state": state,
            "food_box": food_box, "decoded_bgr_sha256": sha, "same_shot_as_existing_anchors": True,
            "observation": observation,
        }
        seeds.append(record)
        evidence.append((record, image))
    doc = {"format_version": 1, "controls": controls, "seeds": seeds,
           "scope": "Manually selected on native video before reviewing current tracker or detector results. Original container anchors serve only as optional conditional reference inputs. Mixed/unidentifiable follows batch identity; it does not label existing food absent. Occluded-unknown is not a confirmed disappearance."}
    (HERE / "controls.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    write_evidence(evidence)
    print("saved", len(controls), "controls and", len(seeds), "extra seeds")


if __name__ == "__main__":
    main()
