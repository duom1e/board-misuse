"""Run only missing unique Qwen requests from the two frozen schedules."""
import argparse
from collections import Counter
import sys
from time import perf_counter

from PIL import Image
import torch

from recheck import ARMS, HERE, INFERENCE, KNOWN, MANIFEST, SCORES, read, sha, write

sys.path.insert(0, str(HERE.parent / "occlusion_foodtrack_20261209"))
from infer_foodtrack import BOX_PROMPT, MODEL_PATH, OPTIONS, PROMPT, model_and_processor, parse_boxes, resized, tensors


def open_verified(key):
    path = HERE / key["image"]
    assert sha(path) == key["sha256"]
    with Image.open(path) as image:
        return image.convert("RGB")


def box_jobs():
    manifest = read(MANIFEST)
    digest = sha(MANIFEST)
    artifact = {"manifest_sha256":digest, "stage":"in_progress", "box_prompt":BOX_PROMPT,
                "model_configuration_sha256":sha(MODEL_PATH/"config.json"), "rows":[]}
    done = {}
    if INFERENCE.exists():
        previous = read(INFERENCE)
        if previous["manifest_sha256"] == digest:
            done = {(r["video"],r["frame"]):r for r in previous["rows"]}
    has_missing = any((q["video"],q["frame"]) not in done and q["cached"] is None for q in manifest["queries"])
    if has_missing:
        model, processor = model_and_processor()
    for item in manifest["queries"]:
        video, frame = item["video"],item["frame"]
        found = done.get((video,frame))
        if found is not None:
            row = found
        elif item["cached"] is not None:
            row = {**item["cached"],"source_kind":"previous_frozen_run"}
        else:
            rgb = open_verified({"image":item["image"],"sha256":item["jpeg_sha256"]})
            started = perf_counter()
            inputs = tensors(processor,model.device,resized(rgb,512),BOX_PROMPT)
            with torch.inference_mode():
                result = model.generate(**inputs,do_sample=False,max_new_tokens=300)
            answer = processor.batch_decode(result[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            row = {"video":video,"frame":frame,"raw":answer,"seconds":round(perf_counter()-started,3),
                   "source_kind":"new_run"}
            try:
                row["boxes"] = parse_boxes(answer,rgb.size)
            except ValueError as err:
                row["parse_error"] = str(err)
        artifact["rows"].append(row)
        write(INFERENCE,artifact)
        print(row["source_kind"],video,frame,len((row.get("boxes") or {}).get("food",[])),row["seconds"],flush=True)
    artifact["stage"] = "complete"
    write(INFERENCE,artifact)


def choice_jobs():
    scores, manifest = read(SCORES), read(MANIFEST)
    assert scores["manifest_sha256"]==sha(MANIFEST)
    chosen = [r for r in scores["per_anchor"] if r["mode"]=="offline" and r["kind"]=="anchor" and
              r["state"] in KNOWN and r["matched"]]
    current_items = {(w["id"],a["frame"]):{"image":a["image"],"sha256":a["image_sha256"]}
                     for w in manifest["windows"] for a in w["anchors"]}
    prior_images = HERE.parent / "occlusion_foodtrack_20261209"
    artifact = {"box_scores_sha256":sha(SCORES), "prompt":PROMPT, "scope":"Current-frame four-choice classifier, matched proposals only.", "rows":[]}
    cache = {}
    if chosen:
        model, processor = model_and_processor()
        tokenizer = processor.tokenizer
        ids = {letter:sorted({k[0] for variant in (letter," "+letter)
                              if len(k := tokenizer.encode(variant,add_special_tokens=False))==1}) for letter in OPTIONS}
        assert all(ids.values())
    for row in chosen:
        key = row["window"],row["frame"]
        candidate = row["selected_food_box"]
        lookup = (*key,tuple(candidate))
        if lookup not in cache:
            path = prior_images/current_items[key]["image"]
            assert sha(path)==current_items[key]["sha256"]
            with Image.open(path) as image:
                current = image.convert("RGB")
            mark = resized(current,512,candidate)
            with torch.inference_mode():
                values = model(**tensors(processor,model.device,mark,PROMPT),logits_to_keep=1).logits[0,-1].float()
                logits = {a:float(torch.logsumexp(values[b],dim=0)) for a,b in ids.items()}
            cache[lookup] = OPTIONS[max(logits,key=logits.get)],logits
        result,values = cache[lookup]
        artifact["rows"].append({**row,"prediction":result,"correct":result==row["state"],"logits":values})
    artifact["counts"] = {a:dict(Counter("correct" if r["correct"] else "wrong"
                                        for r in artifact["rows"] if r["arm"]==a)) for a in ARMS}
    artifact["by_camera"] = {
        camera:{a:dict(Counter("correct" if r["correct"] else "wrong"
                               for r in artifact["rows"] if r["arm"]==a and r["camera"]==camera))
                for a in ARMS} for camera in ("fixed","moving")
    }
    write(HERE/"recheck_choice.json",artifact)
    print(artifact["counts"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("boxes","choice"))
    args = cli.parse_args()
    (box_jobs if args.phase=="boxes" else choice_jobs)()


if __name__=="__main__":
    main()
