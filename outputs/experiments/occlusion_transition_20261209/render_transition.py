"""Build local comparison panels for the held, board and container sample anchors."""
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont, ImageOps

from run_transition import HERE, METHODS, load_locked, read

WIDTH = 1210
CELL_WIDTH = 230
CELL_HEIGHT = 240
BACKGROUND = "#111922"
COLORS = {"held": "#ffc684", "board": "#8ff2d4", "container": "#b4d7ff",
          "unknown": "#c9cbd0", "missing_food": "#e8abab"}


def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", size)


def main():
    result = read(HERE / "transition_scores.json")
    states = defaultdict(dict)
    for row in result["per_target"]:
        states[(row["episode"], row["frame"])][row["method"]] = row["prediction"]
    for camera in ("fixed", "moving"):
        truth, manifest, _, pn = load_locked(camera)
        inf = read(pn)
        selected = {(r["episode"], r["frame"]): r["auto_food_box"]
                    for r in inf["semantics"] if r["arm"] == "semantic_current"}
        for e in truth["episodes"]:
            f_all = e["anchors"]
            height = 74 + CELL_HEIGHT * ((len(f_all)+4)//5)
            panel = Image.new("RGB", (WIDTH, height), BACKGROUND)
            draw = ImageDraw.Draw(panel)
            draw.text((24, 16), f"{camera.title()} camera   /   {e['id']}", font=font(24), fill="#f3f7ff")
            draw.text((25, 50), "Magenta: matched Qwen food box. States below are per-anchor outputs.",
                      font=font(14), fill="#a8b9c9")
            for idx, a in enumerate(f_all):
                i = a["frame"]
                left, top = 24+(idx%5)*(CELL_WIDTH+6), 74+(idx//5)*CELL_HEIGHT
                file = HERE / manifest["inputs"][e["source_id"]][str(i)]["file"]
                with Image.open(file) as raw:
                    image = raw.convert("RGB")
                preview = ImageOps.contain(image, (CELL_WIDTH, 135))
                box = selected.get((e["id"], i))
                if box:
                    w, h = image.size
                    ImageDraw.Draw(preview).rectangle([box[0]*preview.width/w, box[1]*preview.height/h,
                                                      box[2]*preview.width/w, box[3]*preview.height/h],
                                                     outline="#ff32ba", width=2)
                panel.paste(preview, (left, top + (135-preview.height)//2))
                draw.text((left, top+137), f"F{i}   Truth: {a['state']}", font=font(17), fill=COLORS[a["state"]])
                plan = states[e["id"], i]
                for y, title, name in ((160, "Whole", METHODS[0]), (177, "Local", METHODS[1]),
                                       (194, "Vision", METHODS[2]), (211, "+ history", METHODS[3])):
                    yy = top + y
                    value = plan[name]
                    draw.text((left, yy), title, font=font(13), fill="#bac9d7")
                    draw.text((left + 78, yy), value.replace("_", " "), font=font(13), fill=COLORS[value])
            directory = HERE / "review"
            directory.mkdir(exist_ok=True)
            panel.save(directory / f"{e['id']}.jpg", quality=92)


if __name__ == "__main__":
    main()
