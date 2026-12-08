"""Supplemental frozen YOLO probe for hard-cut, return, and steel-occluder cases."""
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from prepare_exit_frames import OUT, ROOT, decode, digest, write

SPECS = {
    "green": ("BV1nm4y1Z7qs", "88157b0758390eef4ef224274ff01d03ed9b6c8a5b3347dfb5b2b530e9a3e1b1", 2550, 2712, 6),
    "wood": ("BV1UALG6XEPE", "7441ceef49b2b058771c2316aba15ebf4f318bd1ef650e9df36e13bbd0345298", 3954, 4194, 6),
    "fish": ("BV1wS4y1T78o", "6097c02ad31d97bd72c1b689d354a361672d280be8ba826f8aa024c37a234940", 2280, 2418, 6),
    "steel": ("BV1hK411u73L", "2263e28571940440a10c8d74e9d879514ac28db60caf9a8d9842e78bdbec1120", 10104, 10464, 12),
}


def main():
    videos = list((ROOT / "待导入视频").glob("*.mp4"))
    cases = {}
    for key,(bvid, expected, start,end,step) in SPECS.items():
        path, = [p for p in videos if bvid in p.name]
        assert digest(path) == expected
        decoded = list(decode(path, range(start, end + 1, step)))
        h,w = decoded[0][2].shape[:2]
        cases[key] = {"video": str(path.relative_to(ROOT)), "video_sha256": expected,
                      "fps": decoded[0][0],"w":w,"h":h,"frames":decoded}
    configs = json.loads((ROOT/'outputs/active_models.json').read_text(encoding="utf-8-sig"))
    outcomes = {}
    for model_id,key in (("default","board"),("candidate","board_candidate_neg15")):
        weights = Path(configs[key]["weights"])
        model = YOLO(str(weights))
        outcome = {}
        for clip, inputs in cases.items():
            raws = []
            for start in range(0,len(inputs["frames"]),8):
                chunk = inputs["frames"][start:start+8]
                results = model.predict([r[2] for r in chunk], imgsz=640, conf=.01, device="cpu", rect=True, verbose=False)
                for frame,result in zip(chunk,results):
                    boxes=[{"score":float(s),"xyxy":list(map(float,b))}
                       for s,b in zip(result.boxes.conf.tolist(),result.boxes.xyxy.tolist())]
                    raws.append({"frame":frame[1],"boxes":boxes})
            outcome[clip]={**{k:v for k,v in inputs.items() if k!="frames"},"rows":raws}
        outcomes[model_id]={"weights_sha256":digest(weights),"weights":str(weights.relative_to(ROOT)),"clips":outcome}
    write(OUT/'frozen_yolo_exit.json',{"inference_device":"cpu","imgsz":640,"confidence_floor":.01,"models":outcomes})


if __name__ == "__main__":
    main()
