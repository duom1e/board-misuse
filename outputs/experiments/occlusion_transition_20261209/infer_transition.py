"""Use a frozen local Qwen checkpoint for box proposals and support-state cues."""
import json
from pathlib import Path
from time import perf_counter
import sys

from PIL import Image, ImageDraw
import torch
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from run_transition import HERE, PILOT, PROTOCOL, METHODS, key, load_locked, matched_proposals, read, sha, write

sys.path.insert(0, str(PILOT))
from contact_qwen import MODEL_PATH, PROMPT as BOX_PROMPT, parse as parse_boxes

STATE_CUES = {"held": "visible_air_gap", "board": "board_contact", "container": "container_support",
              "unknown": "unclear"}
SEMANTIC_PROMPT = (
    "Determine the current support of the food indicated by the thin magenta rectangle in the LAST image. "
    "Ignore other ingredients and ignore subtitles. Earlier images, if provided, are in chronological order "
    "and only help identify the same food, a board or a container. The state must be visible in the LAST image. "
    "If the selected food visibly rests on a cutting-board surface, use board and board_contact. "
    "If it visibly rests in or on a bowl, plate or tray, use container and container_support, even if "
    "the vessel is sitting on the board. If the hand or a utensil visibly carries this food with clear "
    "separation from its possible supporting surfaces, use held and visible_air_gap. "
    "A hand touching food by itself, overlap in the image, and the previous state are insufficient. "
    "If the support is hidden, ambiguous, or none of these, use unknown and unclear. "
    "Return JSON only, with exactly two keys: state and cue. No other words."
)


def semantic_labels(row):
    if "parse_error" in row:
        return "unknown", False
    state, cue = row["raw_state"], row["cue"]
    reject = STATE_CUES[state] != cue
    return ("unknown" if reject else state), reject


def semantic_json(answer):
    clean = answer.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    obj = json.loads(clean)
    if (not isinstance(obj, dict) or set(obj) != {"state", "cue"}
            or not isinstance(obj["state"], str) or obj["state"] not in STATE_CUES
            or not isinstance(obj["cue"], str) or obj["cue"] not in STATE_CUES.values()):
        raise ValueError("Invalid support-state output")
    return {"raw_state": obj["state"], "cue": obj["cue"]}


def resized(img, side, box=None):
    width, height = img.size
    current = img.copy()
    current.thumbnail((side, side))
    if box is not None:
        sx, sy = current.width / width, current.height / height
        ImageDraw.Draw(current).rectangle([box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy],
                                         outline="#ff32ba", width=2)
    return current


def infer(batch):
    truth, manifest, manifest_path, output = load_locked(batch)
    cfg = read(PROTOCOL)["semantic"]
    side = cfg["max_image_side"]
    artifact = {"stage": "in_progress", "manifest_sha256": sha(manifest_path), "box_prompt": BOX_PROMPT,
                "semantic_prompt": SEMANTIC_PROMPT, "retained_answer_categories": STATE_CUES,
                "semantic_runner_sha256": sha(Path(__file__)), "box_runner_sha256": sha(PILOT / "contact_qwen.py"),
                "configuration_sha256": sha(MODEL_PATH / "config.json"), "torch": torch.__version__,
                "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0),
                "greedy_decoding": True, "boxes": [], "semantics": []}
    write(output, artifact)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(str(MODEL_PATH), local_files_only=True)

    def query(images, prompt, max_tokens):
        message = [{"role": "user", "content": [
            *({"type": "image", "image": image} for image in images), {"type": "text", "text": prompt}]}]
        started = perf_counter()
        args = processor.apply_chat_template(message, tokenize=True, add_generation_prompt=True,
                                             return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            completion = model.generate(**args, max_new_tokens=max_tokens, do_sample=False)
        answer = processor.batch_decode(completion[:, args.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return answer, round(perf_counter()-started, 3)

    images = {}
    for video, frames in manifest["inputs"].items():
        for index, meta in frames.items():
            path = HERE / meta["file"]
            assert sha(path) == meta["sha256"], path
            with Image.open(path) as f:
                images[video, int(index)] = f.convert("RGB")
    regions = {}
    for video, frame in sorted({key(e, a) for e in truth["episodes"] for a in e["anchors"]}):
        img = images[video, frame]
        answer, seconds = query([resized(img, 512)], BOX_PROMPT, 300)
        row = {"video": video, "frame": frame, "raw": answer, "seconds": seconds}
        try:
            row["boxes"] = parse_boxes(answer, img.size)
        except ValueError as err:
            row["parse_error"] = str(err)
        artifact["boxes"].append(row)
        regions[video, frame] = row.get("boxes")
        write(output, artifact)
        print("boxes", batch, video, frame, len((row.get("boxes") or {}).get("food", [])), seconds, flush=True)

    selections = matched_proposals(truth, regions)
    for e in truth["episodes"]:
        video = e["source_id"]
        for a in e["anchors"]:
            frame = a["frame"]
            selection = selections.get((e["id"], frame))
            if selection is None:
                continue
            roi = selection["box"]
            current = resized(images[video, frame], side, roi)
            past = manifest["history_frames"][e["id"]][str(frame)]
            first = None
            for arm in METHODS[2:]:
                previous = [] if arm == METHODS[2] else past
                supplied = [resized(images[video, old], side) for old in previous] + [current]
                if arm == METHODS[3] and not previous:
                    answer, seconds = first, None
                else:
                    answer, seconds = query(supplied, SEMANTIC_PROMPT, cfg["max_new_tokens"])
                first = answer
                row = {"episode": e["id"], "video": video, "frame": frame, "arm": arm,
                       "auto_food_box": roi, "history_frames": previous, "seconds": seconds, "raw": answer}
                try:
                    row.update(semantic_json(answer))
                except ValueError as err:
                    row["parse_error"] = str(err)
                row["prediction"], row["cue_rejected"] = semantic_labels(row)
                artifact["semantics"].append(row)
                write(output, artifact)
                print(arm, batch, frame, row["prediction"], seconds, flush=True)
    artifact["stage"] = "complete"
    write(output, artifact)
