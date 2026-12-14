"""Qwen full-frame oracle comparison and targeted review of the fixed-budget crop ablation."""
from collections import Counter
import sys
from time import perf_counter

import cv2
from PIL import Image
import torch

from food_crop import HERE, RANK, assign, load_truth, measure_overlap, native_sources, read, sha, write
sys.path.insert(0, str(RANK))
from pilot_inference import (CROP_PROMPT, FOOD_OPTIONS, FOOD_PROMPT, SUPPORT_PROMPT, OPTIONS,
                              ask, model_and_processor, resized, token_ids, tensors, BOX_PROMPT, parse_boxes)

OUTPUT=HERE/"transfer_vlm_diagnostic.json"


def main():
    p=HERE/"transfer_crop_scores.json"
    scored=read(p)
    _,sources,truth=load_truth("transfer")
    images=native_sources(sources,truth)
    model,processor=model_and_processor()
    presence_ids=token_ids(processor,FOOD_OPTIONS)
    support_ids=token_ids(processor,OPTIONS)
    annotations={(r["video"],r["frame"]):r for r in truth}
    result={"scope":"Frozen full image diagnostic with archived annotated frames and actual fixed-budget matched "
                    "candidate selection for interpreting gains. Review results are offline, targeted checks.",
            "scores_sha256":sha(p),"rows":[],"selective_reviews":[]}
    for (video,frame), bgr in images.items():
        rgb=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        t0=perf_counter()
        batch=tensors(processor,model.device,resized(rgb,512),BOX_PROMPT)
        with torch.inference_mode():
            raw=model.generate(**batch,max_new_tokens=300,do_sample=False)
        reply=processor.batch_decode(raw[:,batch.input_ids.shape[1]:],skip_special_tokens=True)[0]
        row={"video":video,"frame":frame,"camera":sources[video]["camera"],
             "seconds":perf_counter()-t0,"reply":reply}
        try:
            regions=parse_boxes(reply,rgb.size)
            row["regions"]=regions
        except ValueError as e:
            row["parse_error"]=str(e)
            regions={}
        a=annotations[video,frame]
        refs=[r for r in a["targets"] if r["state"]!="unknown"]
        proposed=[{"box":b,"score":1.} for b in regions.get("food",[])]
        matched=assign(refs,proposed)
        result["rows"].append({**row,
            "assignments":{r["id"]:{"state":r["state"],"proposal":matched[r["id"]]} for r in refs},
            "negatives":[{"id":r["id"],"kind":r["kind"],"max_iou":max(
                (measure_overlap(b["box"],r["box"])[0] for b in proposed),default=0.)} for r in a["distractors"]]})
        print(video,frame,round(row["seconds"],2),bool(regions),flush=True)
        write(OUTPUT,result)
    for r in scored["targets"]:
        if r["arm"]!="whole_center" or r["budget"]!="fixed3" or not r["matched"]:
            continue
        video,frame=r["video"],r["frame"]
        bgr=images[video,frame]
        rgb=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        marked=resized(rgb,512,r["proposal"]["box"])
        result["selective_reviews"].append({"video":video,"frame":frame,"target_id":r["target_id"],
                    "state":r["state"],"proposal":r["proposal"],
                    "presence":ask(model,processor,marked,FOOD_PROMPT,presence_ids,FOOD_OPTIONS),
                    "main_object":ask(model,processor,marked,CROP_PROMPT,presence_ids,FOOD_OPTIONS),
                    "support":ask(model,processor,marked,SUPPORT_PROMPT,support_ids,OPTIONS)})
    values=[(a["state"],a["proposal"] is not None) for r in result["rows"] for a in r["assignments"].values()]
    result["summary"]={"group_matches":[{"state":state,"matched":match,"n":n}
            for (state,match),n in sorted(Counter(values).items())],
            "annotated_negative_hits":sum(x["max_iou"]>=.5 for r in result["rows"] for x in r["negatives"]),
            "parse_failures":sum("parse_error" in r for r in result["rows"])}
    write(OUTPUT,result)
    print(result["summary"])


if __name__=="__main__":
    main()
