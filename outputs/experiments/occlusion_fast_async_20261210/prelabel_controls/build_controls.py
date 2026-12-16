"""Rebuild preselected non-food control annotations and the native-frame evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXPERIMENTS = HERE.parents[1]
RECHECK = EXPERIMENTS / "occlusion_recheck_20261209" / "recheck_manifest.json"
SOURCE_INDEX = EXPERIMENTS / "occlusion_foodtrack_20261209" / "tracking_inputs.json"
LIGHTWEIGHT = HERE.parent / "light_proposals.json"
SELECTED = [
    ("red_transfer", 3485, [
        ("knife_blade", [54, 128, 312, 318], "发亮的刀刃停在板左侧，框与板上两片剩余红椒分离。"),
        ("knife_handle", [267, 53, 409, 149], "黑色刀柄及铆钉，邻近板外暗背景。"),
    ]),
    ("pink_transfer", 5756, [
        ("empty_bowl", [110, 528, 301, 721], "白碗内可见整个底面，粉色食材仍在板上与手下，分离于碗边。"),
    ]),
    ("pov_carry", 16573, [
        ("white_glove_no_food", [541, 4, 640, 143], "画面右边的另一只白手套未承托任何可见食材。棕块由左手持有。"),
        ("floor_drain", [253, 198, 342, 316], "走道地漏格栅，框内没有食材。"),
    ]),
    ("pov_release", 17297, [
        ("board_after_transfer", [273, 0, 543, 242], "深色圆案板，棕块已进左侧容器。板面可见刀具、手套遮挡及旧污渍或零星碎屑，未见完整食材组。"),
    ]),
    ("pale_transfer", 4133, [
        ("empty_basket", [22, 47, 298, 337], "左侧白篮的可见内部为空，篮边有手，右篮中的浅色块与此框分离。"),
    ]),
    ("pale_transfer", 4141, [
        ("pot_no_visible_food", [230, 42, 581, 382], "切镜后的中央钢锅无可辨识固体食材，右边装液体的小勺位于框外。"),
    ]),
    ("fixed_landing", 2945, [
        ("visible_empty_plate", [0, 234, 246, 718], "白盘在左缘裁切，可见盘面没有食材。胡萝卜都在右侧案板。"),
        ("cleaver_handle", [357, 196, 509, 397], "案板左侧横放刀具的木柄，和右侧胡萝卜分离。"),
    ]),
    ("moving_landing", 3989, [
        ("cleaver_blade_visible_section", [515, 238, 704, 387], "刀身左侧可见的钢面，避开右边手掌及下方浅色瓜条。"),
    ]),
]
EXAMPLES = [
    ("pink_transfer", 5756, "empty_bowl", "food_type", 640, "空白碗"),
    ("pale_transfer", 4133, "empty_basket", "food_type", 960, "空白滤篮"),
    ("pov_release", 17297, "board_after_transfer", "foodseg", 640, "切块移走后的案板"),
    ("red_transfer", 3485, "knife_blade", "food_type", 640, "发亮刀刃"),
]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build():
    prior = read(RECHECK)
    sources = read(SOURCE_INDEX)["sources"]
    windows = {window["id"]: window for window in prior["windows"]}
    frames = []
    records = []
    for window_id, index, labels in SELECTED:
        window = windows[window_id]
        assert index in {item["frame"] for item in window["grid"]}, (window_id, index)
        video = window["video"]
        meta = sources[video]
        capture = cv2.VideoCapture(str(ROOT / meta["project_relative_path"]))
        try:
            assert capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, bgr = capture.read()
            assert ok and capture.get(cv2.CAP_PROP_POS_FRAMES) == index + 1
        finally:
            capture.release()
        width, height = meta["native_wh"]
        assert (width, height) == (bgr.shape[1], bgr.shape[0])
        observations = []
        for label, box, notes in labels:
            left, top, right, bottom = box
            assert 0 <= left < right <= width and 0 <= top < bottom <= height
            observations.append({"label": label, "box": box, "notes": notes})
        records.append({
            "window": window_id, "video": video, "camera": meta["camera"], "frame": index,
            "native_wh": meta["native_wh"], "decoded_bgr_sha256": hashlib.sha256(bgr.tobytes()).hexdigest(),
            "observations": observations,
        })
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return records, frames


def paint(records, frames):
    tile_width, tile_height = 475, 305
    background = (24, 34, 44)
    color = (74, 222, 231)
    output = Image.new("RGB", (tile_width * 2, tile_height * 4), background)
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 17)
    for index, (record, native) in enumerate(zip(records, frames, strict=True)):
        frame = native.copy()
        frame.thumbnail((tile_width - 20, 246))
        chw = frame.width / native.width, frame.height / native.height
        paint = ImageDraw.Draw(frame)
        for observation in record["observations"]:
            xyxy = tuple(value * chw[i % 2] for i, value in enumerate(observation["box"]))
            paint.rectangle(xyxy, outline=color, width=2)
        tile = Image.new("RGB", (tile_width, tile_height), background)
        tile.paste(frame, ((tile_width - frame.width) // 2, (246 - frame.height) // 2 + 7))
        paint = ImageDraw.Draw(tile)
        title = f"F{record['frame']}  {record['window']}"
        names = ", ".join(item["label"] for item in record["observations"])
        paint.text((10, 257), title, font=font, fill="white")
        paint.text((10, 281), names, font=font, fill=color)
        output.paste(tile, (index % 2 * tile_width, index // 2 * tile_height))
    return output


def intersection_over_union(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def paint_examples(records, frames):
    raw = read(LIGHTWEIGHT)
    assert raw["stage"] == "complete"
    indexed = {(row["window"], row["frame"], row["model"], row["imgsz"]): row for row in raw["rows"]}
    evidence = {(record["window"], record["frame"]): (record, frame)
                for record, frame in zip(records, frames, strict=True)}
    canvas = Image.new("RGB", (1100, 695), "#f5f7fa")
    ink = "#172b42"
    draw = ImageDraw.Draw(canvas)
    font = "C:/Windows/Fonts/msyh.ttc"
    draw.text((24, 18), "轻量食材检测的实际错框", fill=ink, font=ImageFont.truetype(font, 28))
    draw.text((25, 58), "蓝绿色为人工非食材区域，红色为模型食材候选。",
              fill="#405365", font=ImageFont.truetype(font, 15))
    for index, (window, index_in_video, label, model, dimension, title) in enumerate(EXAMPLES):
        control, native = evidence[window, index_in_video]
        row = indexed[window, index_in_video, model, dimension]
        assert row["frame_sha256"] == control["decoded_bgr_sha256"]
        truth = next(obj["box"] for obj in control["observations"] if obj["label"] == label)
        qualifying = [box for box in row["boxes"] if intersection_over_union(truth, box["xyxy"]) >= .5]
        proposal = max(qualifying, key=lambda box: box["score"])
        iou = intersection_over_union(truth, proposal["xyxy"])
        tile = native.copy()
        tile.thumbnail((515, 231))
        scale = tile.width / native.width, tile.height / native.height
        overlay = ImageDraw.Draw(tile)
        for box, color in ((truth, "#047e89"), (proposal["xyxy"], "#d12a46")):
            scaled = tuple(value * scale[i % 2] for i, value in enumerate(box))
            overlay.rectangle(scaled, outline=color, width=3)
        x, y = 24 + index % 2 * 540, 90 + index // 2 * 300
        canvas.paste(tile, (x + (515 - tile.width) // 2, y))
        draw.text((x, y + 237), f"{title}  F{index_in_video}", fill=ink, font=ImageFont.truetype(font, 18))
        caption = f"{model} {dimension}    {proposal['class_name']} {proposal['score']:.3f}    IoU {iou:.3f}"
        draw.text((x, y + 269), caption, fill="#405365", font=ImageFont.truetype(font, 15))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true", help="Render representative errors from frozen predictions.")
    args = parser.parse_args()
    controls, frames = build()
    if args.examples:
        paint_examples(controls, frames).save(HERE / "non_food_spurious_examples.jpg", quality=94)
        return
    artifact = {
        "scope": "Purposefully selected non-food distractor regions, annotated visually before model results. "
                 "Presence of other food on the same frame is allowed. No population false-positive rate.",
        "recheck_manifest_sha256": hashlib.sha256(RECHECK.read_bytes()).hexdigest(),
        "controls": controls,
    }
    out = HERE / "non_food_controls.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    paint(controls, frames).save(HERE / "non_food_controls.jpg", quality=94)
    print(f"{len(controls)} frames, {sum(len(r['observations']) for r in controls)} distractor regions")


if __name__ == "__main__":
    main()
