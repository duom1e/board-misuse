"""Render paired detector and Qwen anchor results from the scored JSON."""
from PIL import Image, ImageDraw, ImageFont

from prepare_keyframes import OUT, read


def main():
    report = read(OUT / "anchor_source_comparison.json")
    manifest = read(OUT / "keyframes_manifest.json")
    specs = [("wood_board", 3954, "移动木圆板"), ("wood_board", 4134, "移动木圆板"),
             ("white_board", 3972, "移动白圆板"), ("white_board", 4062, "移动白圆板")]
    canvas = Image.new("RGB", (1264, 828), "#f2f5f7")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 27)
    note = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 19)
    draw.text((20, 11), "移动机位关键帧   绿：人工可见框    蓝：Qwen3-VL    橙：低阈值 YOLO", font=title, fill="#142b3d")
    for index, (case, frame, name) in enumerate(specs):
        item = next(item for item in manifest["sets"][case]["keyframes"] if item["frame"] == frame)
        row = next(row for row in report["cases"][case]["keyframes"] if row["frame"] == frame)
        with Image.open(OUT / item["image"]) as source:
            im = source.convert("RGB")
        overlay = ImageDraw.Draw(im)
        overlay.rectangle(row["reference"], outline="#23ef61", width=5)
        series = [("qwen4b", "#1bafff"), ("candidate_cache_low", "#ff8b38")]
        scores = []
        for key, color in series:
            entry = row["methods"][key]
            if entry["box"]:
                overlay.rectangle(entry["box"], outline=color, width=4)
            scores.append(f'{entry["iou"]:.2f}' if entry["iou"] is not None else "无框")
        im.thumbnail((596, 328))
        x, y = 20 + (index % 2) * 622, 59 + (index // 2) * 377
        canvas.paste(im, (x, y))
        draw.text((x, y + 333), f"{name}  F{frame}   Qwen3-VL  {scores[0]}    YOLO  {scores[1]}", font=note, fill="#203645")
    canvas.save(OUT / "移动机位关键帧对照.jpg", quality=94)


if __name__ == "__main__":
    main()
