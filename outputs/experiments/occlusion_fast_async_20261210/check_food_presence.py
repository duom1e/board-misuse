"""Probe whether an explicit food/nonfood abstention filters known errors."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import cv2
from PIL import Image
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"occlusion_foodtrack_20261209"))
from run_foodtrack import read,sha,write,overlap
from run_live import ROOT, TRACK, resized, tensors, model_and_processor

PROMPT = ("Look at the rectangle shown in the image. Is the main object delineated by the rectangle visible food? "
          "A: yes, the box delineates a visible group of food or an ingredient. "
          "B: no, the box mainly delineates a hand, knife, empty container, cutting board or other non-food object. "
          "C: uncertain, including mixed boxes without a clear main object. Ignore food outside the rectangle. "
          "Return only A, B or C.\nAnswer:")


def run():
    scores_path=HERE/"fast_async_scores.json"
    light_path=HERE/"light_proposals.json"
    source_path=HERE/"source_top3.json"
    manual_path=HERE/"prelabel_controls/non_food_controls.json"
    scores,light,chosen,manual,tracker=map(read,(scores_path,light_path,source_path,manual_path,TRACK))
    assert chosen["stage"]=="complete" and chosen["light_source_sha256"]==sha(light_path)
    assert scores["raw_sha256"]["light_proposals.json"]==sha(light_path)
    assert scores["controls_sha256"]==sha(manual_path)
    requests=[]
    for r in chosen["rows"]:
        if r["iou"]>=.50:
            requests.append({"cohort":"matched_food","model":r["model"],"window":r["window"],"video":r["video"],
                             "frame":r["frame"],"box":r["box"],"iou":r["iou"],"label":r["truth"]})
    detections = {(r["window"],r["frame"],r["model"],r["imgsz"]):r for r in light["rows"]}
    for c in manual["controls"]:
        for obs in c["observations"]:
            for model,size in (("foodseg",640),("vegetable",960),("food_type",640),("food_type",960)):
                r=detections[c["window"],c["frame"],model,size]
                hypotheses=[(overlap(b["xyxy"],obs["box"])[0],b) for b in r["boxes"] if b["score"]>=.05]
                iou,box=max(hypotheses,key=lambda a:a[0],default=(0.,None))
                if iou>=.5:
                    requests.append({"cohort":"annotated_non_food","model":model,"size":size,"window":c["window"],
                        "video":c["video"],"frame":c["frame"],"box":box["xyxy"],"iou":iou,"label":obs["label"],
                        "confidence":box["score"]})
    model,processor=model_and_processor()
    tokens={n:sorted({k[0] for variant in (n," "+n) if len(k:=processor.tokenizer.encode(variant,add_special_tokens=False))==1})
            for n in ("A","B","C")}
    assert all(tokens.values())
    answers={"A":"food","B":"non_food","C":"uncertain"}
    output={"stage":"complete","prompt":PROMPT,"control_sha256":sha(manual_path),
            "source_top3_sha256":sha(source_path),"light_sha256":sha(light_path),"rows":[]}
    for r in requests:
        src=ROOT/tracker["sources"][r["video"]]["project_relative_path"]
        cap=cv2.VideoCapture(str(src))
        try:
            assert cap.set(cv2.CAP_PROP_POS_FRAMES,r["frame"])
            ok,bgr=cap.read()
            assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==r["frame"]+1
        finally:
            cap.release()
        img=resized(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)),512,r["box"])
        t0=perf_counter()
        with torch.inference_mode():
            vec=model(**tensors(processor,model.device,img,PROMPT),logits_to_keep=1).logits[0,-1].float()
            logits={a:float(torch.logsumexp(vec[b],dim=0)) for a,b in tokens.items()}
        output["rows"].append({**r,"answer":answers[max(logits,key=logits.get)],"logits":logits,
                               "elapsed_ms":1000*(perf_counter()-t0)})
    output["summary"]={c:dict(Counter(r["answer"] for r in output["rows"] if r["cohort"]==c))
                       for c in ("matched_food","annotated_non_food")}
    write(HERE/"food_presence_probe.json",output)
    print(output["summary"])


if __name__=="__main__":
    run()
