"""Run the existing frozen Qwen 4B location prompt on a locked anchor sample."""
import argparse
import hashlib
import json
from time import perf_counter
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

ROOT = Path("D:/CodexProjects/board-misuse")
OUT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "work/models/Qwen3-VL-4B-Instruct"
PROMPT = (
    "Ignore subtitles. Locate visible cutting boards, food containers (bowls, plates, jars, "
    "processor bowls), and visible food groups. Return JSON only with keys boards, containers, food; "
    "each value is a list of bounding boxes [x1,y1,x2,y2]. Coordinates must be normalized integers "
    "0 to 1000 relative to the whole image. Do not include hands or knives as food. "
    "Empty lists if absent. Use separate boxes for separate groups; food in containers still "
    "needs a food box. Maximum 6 boxes per category."
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def parse(raw, size):
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    obj = json.loads(cleaned)
    if not isinstance(obj, dict) or set(obj) != {"boards", "containers", "food"}:
        raise ValueError("Expected original three-key JSON schema")
    w, h = size
    boxes = {}
    for key, result in obj.items():
        if not isinstance(result, list) or len(result) > 6:
            raise ValueError(f"Bad list for {key}")
        boxes[key] = []
        for box in result:
            if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int or not 0 <= v <= 1000 for v in box):
                raise ValueError(f"Bad box for {key}: {box}")
            x1, y1, x2, y2 = box
            if x1 >= x2 or y1 >= y2:
                raise ValueError(f"Invalid ordering for {key}: {box}")
            boxes[key].append([x1 * w / 1000, y1 * h / 1000, x2 * w / 1000, y2 * h / 1000])
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=OUT / "contact_qwen_manifest.json")
    parser.add_argument("--output", type=Path, default=OUT / "contact_qwen_predictions.json")
    args = parser.parse_args()
    m = args.manifest
    manifest = json.loads(m.read_text(encoding="utf-8"))
    artifact = args.output
    doc = {
        "manifest_sha256": sha(m),
        "prompt": PROMPT,
        "synthetic_or_training": False,
        "thumbnail": 512,
        "max_new_tokens": 300,
        "do_sample": False,
        "dtype": "bfloat16",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model_download_recorded_revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "model_configuration_sha256": sha(MODEL_PATH / "config.json"),
        "stage": "in_progress",
        "rows": [],
    }
    write(artifact, doc)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(str(MODEL_PATH), local_files_only=True)
    for case_id, case in manifest["sets"].items():
        for item in case["keyframes"]:
            path = OUT / item["image"]
            if sha(path) != item["image_sha256"]:
                raise RuntimeError(f"Unverified keyframe: {path.name}")
            with Image.open(path) as original:
                image = original.convert("RGB")
            size = image.size
            image.thumbnail((512, 512))
            msg = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
            started = perf_counter()
            inputs = processor.apply_chat_template(msg, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                prediction = model.generate(**inputs, max_new_tokens=300, do_sample=False)
            answer = processor.batch_decode(prediction[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            row = {"case": case_id, "frame": item["frame"], "answer": answer, "elapsed_s": round(perf_counter()-started, 3)}
            try:
                row["pixel_boxes"] = parse(answer, size)
            except ValueError as err:
                row["parse_error"] = str(err)
            doc["rows"].append(row)
            write(artifact, doc)
            print(case_id, item["frame"], row.get("pixel_boxes", {}).get("boards", row.get("parse_error")), flush=True)
    doc["stage"] = "complete"
    write(artifact, doc)


if __name__ == "__main__":
    main()
