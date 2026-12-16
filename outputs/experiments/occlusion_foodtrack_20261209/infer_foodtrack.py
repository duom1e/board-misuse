"""Run frozen extra localization and support checks for the replay."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from run_foodtrack import ARMS, EXTRA, HERE, KNOWN, PREPARED, PREVIOUS, PROBE, SCORES, read, sha, write

sys.path.insert(0, str(PREVIOUS))
from infer_transition import BOX_PROMPT, MODEL_PATH, parse_boxes, resized
from probe_choice import OPTIONS, PROMPT


def model_and_processor():
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
        local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(str(MODEL_PATH), local_files_only=True)
    return model, processor


def tensors(processor, device, image, prompt):
    return processor.apply_chat_template([{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt}]}], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt").to(device)


def box_predictions():
    plan = read(PREPARED)
    model, processor = model_and_processor()
    artifact = {"input_sha256": sha(PREPARED), "stage": "in_progress", "box_prompt": BOX_PROMPT,
                "model_config_sha256": sha(MODEL_PATH / "config.json"),
                "runner_sha256": sha(Path(__file__)), "rows": []}
    for r in plan["queries"]:
        path = HERE / r["image"]
        assert sha(path) == r["sha256"]
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
        started = perf_counter()
        inputs = tensors(processor, model.device, resized(rgb, 512), BOX_PROMPT)
        with torch.inference_mode():
            result = model.generate(**inputs, do_sample=False, max_new_tokens=300)
        answer = processor.batch_decode(result[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        row = {"video": r["video"], "frame": r["frame"], "raw": answer,
               "seconds": round(perf_counter()-started, 3)}
        try:
            row["boxes"] = parse_boxes(answer, rgb.size)
        except ValueError as exc:
            row["parse_error"] = str(exc)
        artifact["rows"].append(row)
        write(EXTRA, artifact)
        print("box", r["video"], r["frame"], len(row.get("boxes", {}).get("food", [])), row["seconds"], flush=True)
    artifact["stage"] = "complete"
    write(EXTRA, artifact)


def choice_predictions():
    plan, scores = read(PREPARED), read(SCORES)
    assert scores["input_sha256"] == sha(PREPARED)
    model, processor = model_and_processor()
    token_ids = {letter: sorted({q[0] for variant in (letter, " "+letter)
                                if len(q := processor.tokenizer.encode(variant, add_special_tokens=False)) == 1})
                 for letter in OPTIONS}
    assert all(token_ids.values())
    frames = {(e["id"], r["frame"]): r for e in plan["episodes"] for r in (*e["anchors"], *e["controls"])}
    artifact = {"stage": "in_progress", "tracking_sha256": sha(SCORES), "prompt": PROMPT,
                "weights_config_sha256": sha(MODEL_PATH/"config.json"), "token_ids": token_ids, "rows": []}
    out = HERE / "tracked_support_predictions.json"
    for row in scores["rows"]:
        frame = row["frame"]
        eid = row["episode"]
        unique = {}
        for arm in (*ARMS, *PROBE):
            b = row["decisions"][arm]["box"]
            if b is not None:
                unique.setdefault(tuple(b), []).append(arm)
        if not unique:
            continue
        item = frames[eid, frame]
        p = HERE / item["image"]
        assert sha(p) == item["image_sha256"]
        with Image.open(p) as opened:
            rgb = opened.convert("RGB")
        for box, arms in unique.items():
            marked = resized(rgb, 512, box)
            with torch.inference_mode():
                logits = model(**tensors(processor, model.device, marked, PROMPT),
                               logits_to_keep=1).logits[0, -1].float()
                values = {a: float(torch.logsumexp(logits[b], dim=0)) for a,b in token_ids.items()}
            answer = OPTIONS[max(values, key=values.get)]
            artifact["rows"].append({"episode":eid, "frame":frame,"truth":row["state"],
                                     "control":row["control"],"arms":arms, "choice":answer, "box":box,
                                     "logits":values})
    artifact["stage"] = "complete"
    preds = {(r["episode"],r["frame"],arm):r["choice"] for r in artifact["rows"] for arm in r["arms"]}
    truth_pairs, endpoint_pairs = [], []
    for e in plan["episodes"]:
        known = [(idx, a) for idx, a in enumerate(e["anchors"]) if a["state"] in KNOWN]
        for (i, a), (j, b) in zip(known, known[1:]):
            if a["state"] != b["state"]:
                endpoint = (e["id"], e["cohort"], a["frame"], b["frame"])
                endpoint_pairs.append(endpoint)
                if j == i+1:
                    truth_pairs.append(endpoint)
    totals = {}
    for cohort in ("development","different_source"):
        ref = [r for r in scores["rows"] if r["cohort"] == cohort and r["state"] in KNOWN]
        totals[cohort] = {}
        for arm in (*ARMS, *PROBE):
            hits = [r for r in ref if (r["decisions"][arm]["iou"] or 0.) >= .50]
            successful = {(r["episode"],r["frame"]) for r in hits
                          if preds[r["episode"], r["frame"], arm] == r["state"]}
            bad = [r for r in ref if r["decisions"][arm]["box"] and (r["decisions"][arm]["iou"] or 0.) < .50]
            pairs = [p for p in truth_pairs if p[1] == cohort]
            endpoints = [p for p in endpoint_pairs if p[1] == cohort]
            neg = [r for r in scores["rows"] if r["cohort"] == cohort and r["control"] and
                   r["control"] != "occluded_unknown" and r["decisions"][arm]["box"]]
            totals[cohort][arm] = {"n":len(ref),"localized":len(hits),"correct_localized_and_state":len(successful),
                "wrong_box_with_definite_state":sum(preds[r["episode"],r["frame"],arm] != "unknown" for r in bad),
                "stale_box_with_definite_state":sum(preds[r["episode"],r["frame"],arm] != "unknown" for r in neg),
                "state_change_pairs":len(pairs),
                "correct_state_change_pairs":sum((eid, first) in successful and (eid,second) in successful
                                                 for eid, _, first, second in pairs),
                "known_endpoint_pairs":len(endpoints),
                "correct_known_endpoint_pairs":sum((eid, first) in successful and (eid,second) in successful
                                                  for eid, _, first, second in endpoints)}
    artifact["summary"] = totals
    write(out, artifact)
    print(totals)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("boxes","choice"))
    args = cli.parse_args()
    (box_predictions if args.phase=="boxes" else choice_predictions)()


if __name__ == "__main__":
    main()
