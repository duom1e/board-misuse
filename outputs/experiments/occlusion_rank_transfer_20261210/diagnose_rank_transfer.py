"""Cross image crop and prompt on the same frozen candidate boxes."""
import argparse
from collections import Counter

from pilot_data import HERE, PREVIOUS, load_locked, read, sha, write
from pilot_inference import (
    CROP_PROMPT, FOOD_OPTIONS, FOOD_PROMPT, ask, input_images,
    local_crop, model_and_processor, resized, token_ids,
)
from pilot_score import assign
from run_transition import overlap

OUT = HERE / "prompt_and_crop_diagnostic.json"


def select():
    files, truth, plan = load_locked("fixed_extra")
    queued = read(files["queue"])
    prior_reviews = read(files["review"])
    assert prior_reviews["queue_sha256"] == sha(files["queue"])
    assert queued["inputs_sha256"] == sha(files["inputs"])
    images = dict(input_images(plan))
    annotated = {(r["video"], r["frame"]): r for r in truth["frames"]}
    requested = []
    for row in queued["frames"]:
        key = row["video"], row["frame"]
        ref = annotated[key]
        proposals = row["arms"]["interleave"]
        held = [r for r in ref["targets"] if r["state"] == "held"]
        assert len(held) == 1
        matched = assign(held, proposals)[held[0]["id"]]
        if matched is not None:
            requested.append(("same_dish_held_garlic", matched, images[key]))
        vessel, = (r for r in ref["distractors"] if r["kind"] == "empty_container")
        unique = {}
        for arm in ("interleave", "food_type_control"):
            for proposal in row["arms"][arm]:
                if overlap(vessel["box"], proposal["box"])[0] >= .5:
                    unique[proposal["candidate_id"]] = proposal
        requested.extend(("same_dish_empty", p, images[key]) for p in unique.values())

    previous = read(PREVIOUS/"food_presence_probe.json")
    old_images = HERE.parent/"occlusion_foodtrack_20261209"
    from PIL import Image

    tracking = read(old_images/"tracking_inputs.json")
    e, = (e for e in tracking["episodes"] if e["id"]=="fixed_pink_slices_to_bowl")
    source = tracking["sources"][e["source_id"]]
    import cv2
    import hashlib
    from pilot_data import ROOT

    original = ROOT/source["project_relative_path"]
    assert sha(original) == source["source_sha256"]
    controls = read(PREVIOUS/"prelabel_controls/non_food_controls.json")["controls"]
    probe, = (p for p in controls if p["frame"]==5756 and p["video"]==e["source_id"])
    cap = cv2.VideoCapture(str(original))
    try:
        assert cap.set(cv2.CAP_PROP_POS_FRAMES,5756)
        ok,bgr=cap.read()
        assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==5757
        assert hashlib.sha256(bgr.tobytes()).hexdigest()==probe["decoded_bgr_sha256"]
    finally:
        cap.release()
    historical_image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    for r in previous["rows"]:
        if r["cohort"]=="annotated_non_food" and r["label"]=="empty_bowl" and r["frame"]==5756:
            requested.append(("prior_empty_bowl_failure",{
                "candidate_id":f"prior-{r['model']}-{r['size']}",
                "video":e["source_id"], "frame":5756,"box":r["box"],"model":r["model"],
            },historical_image))
    return requested


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-frame-replay", action="store_true")
    args = parser.parse_args()
    if args.full_frame_replay:
        return full_frame_replay()
    requests=select()
    model,processor=model_and_processor()
    ids=token_ids(processor,FOOD_OPTIONS)
    output={"scope":"Small posthoc crossover diagnostic on locked paired-vessel candidates and an archived exception, not a generalization test.",
            "prompts":{"prior":FOOD_PROMPT,"main_object":CROP_PROMPT},"rows":[]}
    for cohort,c,img in requests:
        box=c["box"]
        variants={}
        for visual,view in {"full":resized(img,512,box),"crop":local_crop(img,box)}.items():
            for key,prompt in {"prior":FOOD_PROMPT,"main_object":CROP_PROMPT}.items():
                variants[f"{visual}_{key}"]=ask(model,processor,view,prompt,ids,FOOD_OPTIONS)
        output["rows"].append({"cohort":cohort,**c,"variants":variants})
    output["summary"]={name:{v:dict(Counter(r["variants"][v]["label"] for r in output["rows"] if r["cohort"]==name))
        for v in output["rows"][0]["variants"]} for name in sorted({r["cohort"] for r in output["rows"]})}
    write(OUT,output)
    print(output["summary"])


def full_frame_replay():
    from pilot_score import ARMS, ALL_ARMS
    from pilot_data import KNOWN

    model, processor = model_and_processor()
    ids=token_ids(processor,FOOD_OPTIONS)
    results={"scope":"Posthoc full-frame prompt crossover on locked model candidates. No model ranking changes, no refill.",
             "prompt":CROP_PROMPT,"input_sha256":{},"comparisons":[],"predictions":[]}
    chosen_arms=(*ARMS,"food_type_control")
    assert set(chosen_arms) <= set(ALL_ARMS)
    for batch in ("fixed","moving","fixed_extra"):
        files,truth,inputs=load_locked(batch)
        queue=read(files["queue"])
        previous=read(files["review"])
        assert previous["stage"]=="complete" and previous["queue_sha256"]==sha(files["queue"])
        assert queue["inputs_sha256"]==sha(files["inputs"])
        results["input_sha256"][batch]={k:sha(files[k]) for k in ("queue","review")}
        images=dict(input_images(inputs))
        original={r["candidate_id"]:r["full"] for r in previous["rows"]}
        refreshed={}
        for c in queue["unique_candidates"]:
            img=images[c["video"],c["frame"]]
            reply=ask(model,processor,resized(img,512,c["box"]),CROP_PROMPT,ids,FOOD_OPTIONS)
            refreshed[c["candidate_id"]]=reply
            results["predictions"].append({"camera":batch,**c,"prior":original[c["candidate_id"]],"main_object":reply})
        annotations={(r["video"],r["frame"]):r for r in truth["frames"]}
        for row in queue["frames"]:
            ref=annotations[row["video"],row["frame"]]
            refs=[r for r in ref["targets"] if r["state"] in KNOWN]
            for arm in chosen_arms:
                selected=[p for p in row["arms"][arm] if not p.get("filtered")]
                for label, outputs in (("prior",original),("main_object",refreshed)):
                    keep=[p for p in selected if outputs[p["candidate_id"]]["label"]=="food"]
                    paired=assign(refs,keep)
                    results["comparisons"].append({"batch":batch,"video":row["video"],"frame":row["frame"],
                        "arm":arm,"prompt":label,"retained":len(keep),
                        "targets":[{"id":r["id"],"state":r["state"],"matched":paired[r["id"]] is not None} for r in refs],
                        "distractors":[{"id":r["id"],"kind":r["kind"],
                            "hit":any(overlap(r["box"],p["box"])[0]>=.5 for p in keep)} for r in ref["distractors"]]})
        print(batch,"tested",len(refreshed),"cached candidates",flush=True)
    write(HERE/"main_object_prompt_replay.json",results)


if __name__=="__main__":
    main()
