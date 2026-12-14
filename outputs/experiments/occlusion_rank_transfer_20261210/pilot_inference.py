"""Frozen detectors, full-context and local-crop food presence probes."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter
import sys

import cv2
from PIL import Image
import torch
from ultralytics import YOLO

from pilot_data import HERE,ROOT,PREVIOUS,PROTOCOL,MODELS,load_locked,read,sha,write
sys.path.insert(0,str(PREVIOUS))
from run_live import OPTIONS, PROMPT as SUPPORT_PROMPT, model_and_processor, resized, tensors
from check_food_presence import PROMPT as FOOD_PROMPT
from infer_foodtrack import BOX_PROMPT,MODEL_PATH,parse_boxes

CROP_PROMPT = (
    "This is a crop. Judge only the main object enclosed by the magenta box. "
    "A: clearly visible edible ingredient or food group. "
    "B: the box mainly frames a bowl, plate, board, hand, knife, or other nonfood item; "
    "a few crumbs or an unrelated food group do not make the object food. "
    "C: unsure, or not enough visible evidence to distinguish. "
    "Return only A, B or C.\nAnswer:"
)
FOOD_OPTIONS = {"A":"food","B":"non_food","C":"unknown"}


def light(batch):
    files,truth,inputs = load_locked(batch)
    spec=read(PROTOCOL)["pool"]
    weights=read(ROOT/"outputs/active_models.json")
    earlier=read(PREVIOUS/"light_proposals.json")["weights"]
    caps={}
    rows=[]
    try:
        for q in inputs["inputs"]:
            vid,f=q["video"],q["frame"]
            if vid not in caps:
                path=ROOT/truth["sources"][vid]["project_relative_path"]
                assert sha(path)==truth["sources"][vid]["source_sha256"]
                caps[vid]=cv2.VideoCapture(str(path))
            cap=caps[vid]
            assert cap.set(cv2.CAP_PROP_POS_FRAMES,f)
            ok,bgr=cap.read()
            assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==f+1
            assert hashlib.sha256(bgr.tobytes()).hexdigest()==q["decoded_bgr_sha256"]
            rows.append((vid,f,bgr))
    finally:
        for cap in caps.values():
            cap.release()
    output={"stage":"in_progress","inputs_sha256":sha(files["inputs"]),"archive_weights":{},"rows":[]}
    for m in MODELS:
        weight=Path(weights[m]["weights"])
        assert sha(weight)==earlier[m]["sha256"]
        output["archive_weights"][m]=earlier[m]
        yolo=YOLO(str(weight))
        def detect(image):
            return yolo.predict(image,imgsz=spec[m],rect=spec["rect"],conf=spec["cache_floor"],
                                iou=.7,device=0,verbose=False,half=False)[0].boxes
        for _,_,img in rows[:3]:
            detect(img)
        for v,f,img in rows:
            started=perf_counter()
            p=detect(img)
            out=[{"box":b,"score":s,"class_id":int(k)} for b,s,k in zip(
                p.xyxy.tolist(),p.conf.tolist(),p.cls.tolist(),strict=True) if b[0]<b[2] and b[1]<b[3]]
            output["rows"].append({"model":m,"video":v,"frame":f,"boxes":out,
                                   "ms":round(1000*(perf_counter()-started),3)})
        del yolo
    output["stage"]="complete"
    write(files["light"],output)
    print(batch,"lightweight rows",len(output["rows"]),flush=True)


def input_images(plan):
    for q in plan["inputs"]:
        p=HERE/q["image"]
        assert sha(p)==q["sha256"]
        with Image.open(p) as f:
            rgb=f.convert("RGB")
        yield (q["video"],q["frame"]),rgb


def context(batch,model,processor):
    files,_,plan=load_locked(batch)
    output={"stage":"in_progress","inputs_sha256":sha(files["inputs"]),"prompt":BOX_PROMPT,
            "model_config_sha256":sha(MODEL_PATH/"config.json"),"rows":[]}
    done={}
    if files["context"].exists():
        previous=read(files["context"])
        if previous["inputs_sha256"]==output["inputs_sha256"]:
            assert previous["prompt"]==output["prompt"] and previous["model_config_sha256"]==output["model_config_sha256"]
            done={(r["video"],r["frame"]):r for r in previous["rows"]}
    for (vid,n),image in input_images(plan):
        key=vid,n
        if key in done:
            output["rows"].append(done[key])
            continue
        t0=perf_counter()
        args=tensors(processor,model.device,resized(image,512),BOX_PROMPT)
        with torch.inference_mode():
            raw=model.generate(**args,max_new_tokens=300,do_sample=False)
        decoded=processor.batch_decode(raw[:,args.input_ids.shape[1]:],skip_special_tokens=True)[0]
        row={"video":vid,"frame":n,"raw":decoded,"seconds":round(perf_counter()-t0,3)}
        try:
            row["regions"]=parse_boxes(decoded,image.size)
        except ValueError as e:
            row["parse_error"]=str(e)
        output["rows"].append(row)
        write(files["context"],output)
        print(batch,vid,n,row["seconds"],"valid",("regions" in row),flush=True)
    output["stage"]="complete"
    write(files["context"],output)


def token_ids(processor, options):
    ids={letter:sorted({k[0] for variant in (letter," "+letter)
                        if len(k:=processor.tokenizer.encode(variant,add_special_tokens=False))==1}) for letter in options}
    assert all(ids.values()) and len(set().union(*map(set,ids.values())))==sum(map(len,ids.values()))
    return ids


def ask(model,processor,img,prompt,ids,labels):
    t0=perf_counter()
    encoded=tensors(processor,model.device,img,prompt)
    with torch.inference_mode():
        vec=model(**encoded,logits_to_keep=1).logits[0,-1].float()
        scores={a:float(torch.logsumexp(vec[b],dim=0)) for a,b in ids.items()}
    return {"label":labels[max(scores,key=scores.get)],"logits":scores,"ms":round(1000*(perf_counter()-t0),3)}


def local_crop(image, box):
    w,h=image.size
    x1,y1,x2,y2=box
    pad=max(3,.12*max(x2-x1,y2-y1))
    x0=max(0,int(x1-pad))
    y0=max(0,int(y1-pad))
    crop=image.crop((x0,y0,min(w,int(x2+pad)+1),min(h,int(y2+pad)+1)))
    return resized(crop,384,(x1-x0,y1-y0,x2-x0,y2-y0))


def review_views(model, processor, image, box, presence_ids, support_ids):
    marked=resized(image,512,box)
    full=ask(model,processor,marked,FOOD_PROMPT,presence_ids,FOOD_OPTIONS)
    crop=ask(model,processor,local_crop(image,box),CROP_PROMPT,presence_ids,FOOD_OPTIONS)
    support=ask(model,processor,marked,SUPPORT_PROMPT,support_ids,OPTIONS)
    return {"full":full,"crop":crop,"support":support}


def review(batch,model,processor):
    files,_,plan=load_locked(batch)
    queue=read(files["queue"])
    assert queue["inputs_sha256"]==sha(files["inputs"])
    images=dict(input_images(plan))
    ids=token_ids(processor,FOOD_OPTIONS)
    sup=token_ids(processor,OPTIONS)
    output={"stage":"in_progress","queue_sha256":sha(files["queue"]),"model_config_sha256":sha(MODEL_PATH/"config.json"),
            "prompts":{"full":FOOD_PROMPT,"crop":CROP_PROMPT,"support":SUPPORT_PROMPT},"rows":[]}
    prior={}
    if files["review"].exists():
        old=read(files["review"])
        if old["queue_sha256"]==output["queue_sha256"] and old["prompts"]==output["prompts"]:
            assert old["model_config_sha256"]==output["model_config_sha256"]
            prior={r["candidate_id"]:r for r in old["rows"]}
    for r in queue["unique_candidates"]:
        key=r["candidate_id"]
        if key in prior:
            output["rows"].append(prior[key])
            continue
        image=images[(r["video"],r["frame"])]
        output["rows"].append({**r,**review_views(model,processor,image,r["box"],ids,sup)})
        if len(output["rows"])%10==0:
            write(files["review"],output)
            print(batch,"candidate probes",len(output["rows"]),"/",len(queue["unique_candidates"]),flush=True)
    output["stage"]="complete"
    write(files["review"],output)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("light","context","review","all"))
    cli.add_argument("--batch",required=True,choices=("fixed","moving","fixed_extra"))
    args=cli.parse_args()
    c=args.batch
    if args.phase in {"light","all"}:
        light(c)
        if args.phase=="light":
            return
    model,processor=model_and_processor()
    if args.phase in {"context","all"}:
        context(c,model,processor)
    if args.phase=="all":
        from pilot_score import enqueue
        enqueue(c)
    if args.phase in {"review","all"}:
        review(c,model,processor)


if __name__=="__main__":
    main()
