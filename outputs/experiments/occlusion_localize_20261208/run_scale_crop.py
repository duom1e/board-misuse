"""Development replay of detector scale and crop recovery under a shared geometry gate."""
import cv2
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from ultralytics import YOLO

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
E=OUT.parent

def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def dimensions(b):
    return max(0,b[2]-b[0]),max(0,b[3]-b[1])

def area(b):
    w,h=dimensions(b)
    return w*h

def iou(a,b):
    o=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    u=area(a)+area(b)-o
    return o/u if u else 0

def labels():
    refs=list(map(lambda f:E/f,[
        "occlusion_sustained_20261208/label_review/sustained_anchor_labels.json",
        "occlusion_anchor_20261206/transfer_labels/white_board_labels.json",
        "occlusion_rules_20261206/labels/first_person_board_labels.json",
        "occlusion_exit_20261206/annotations/exit_windows_labels.json",
        "occlusion_exit_20261206/annotations/white_reentry_labels.json",
        "occlusion_phase1_readonly/cached_geometry_eval.json",
        "blind_test_v1/frames_manifest.json","blind_test_v1/labels_blind.json",
        "paired_support_20261116/geometry/labels.json",
        "paired_support_20261116/geometry/additional_labels.json"]))
    seen={}
    def add(group,src,frame,y,b=None,bgrhash=None,asset=None,jpghash=None):
        key=(src,frame if frame is not None else asset)
        if key in seen:
            old=seen[key]
            if old["present"]!=y:
                raise ValueError(key)
            if old["box"] is None and b is not None:
                old["box"]=b
            return
        seen[key]={"source":src,"group":group,"frame":frame,"present":y,"box":b,
                   "bgr_sha256":bgrhash,"image":asset,"image_sha256":jpghash}
    for s in read(refs[0])["clips"]:
        for r in s["frames"]:
            if r["state"] not in ("present","absent"):
                continue
            add(s["camera"]+"_anchors", s["source_id"],r["source_frame"],r["state"]=="present",
                r["bbox_xyxy_visible"],r["decoded_bgr_sha256"])
    for p, group in zip(refs[1:3],("white_board","wood_first_person")):
        d=read(p)
        for r in d["labels"]:
            if r["state"]=="present":
                add(group,d["source_video_id"],r["frame"],True,r["visible_bounding_box_xyxy"],r.get("decoded_bgr_sha256"))
    for p in refs[3:5]:
        for c in read(p)["cases"]:
            for r in c["labels"]:
                if r["state"] in ("out_of_view","absent_after_cut","absent_after_dissolve"):
                    add(c["id"],c["video_id"],r["frame"],False,bgrhash=r["decoded_bgr_sha256"])
    for r in read(refs[5])["frames"]:
        add("earlier_geometry",r["source"],None,r["presence"]=="yes",r["box"],
            asset=f"occlusion_phase0/frames/{r['name']}",jpghash=r["sha256"])
    follow_up={r["name"]:r for p in refs[8:10] for r in read(p)}
    for r in read(refs[6])["frames"]:
        name=Path(r["file"]).name
        reviewed=follow_up.get(name)
        if reviewed is None:
            raise ValueError(f"Missing review for {name}")
        assert reviewed["image_sha256"]==r["sha256"]
        presence=reviewed["presence_review"]
        if presence=="no" or presence=="yes" and reviewed["box"] is not None:
            add("older_kitchens",r["source_bvid"],None,presence=="yes",reviewed["box"],
                asset=f"blind_test_v1/frames/{name}",jpghash=r["sha256"])
    return list(seen.values()), {p.name:sha(p) for p in refs}

def load_frames(records):
    paths=list((ROOT/"待导入视频").glob("*.mp4"))
    handles={}
    ids={}
    try:
        for r in records:
            file=r["image"]
            if file:
                origin=E/file
                assert sha(origin)==r["image_sha256"]
                img=cv2.imread(str(origin))
            else:
                source=r["source"]
                if source not in handles:
                    p,=[f for f in paths if source in f.name]
                    ids[source]=sha(p)
                    handles[source]=cv2.VideoCapture(str(p))
                cap=handles[source]
                assert cap.set(cv2.CAP_PROP_POS_FRAMES,r["frame"])
                ok,img=cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==r["frame"]+1
                if r["bgr_sha256"]:
                    assert hashlib.sha256(img.tobytes()).hexdigest()==r["bgr_sha256"],r
            assert img is not None
            yield r,img,ids
    finally:
        for h in handles.values(): h.release()

def infer(model,image,size):
    result=model.predict(image,imgsz=size,conf=.025,rect=True,device=0,verbose=False)[0]
    return [(list(map(float,b)),s) for b,s in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist())]

def crops(w,h):
    cw,ch=round(w*.74),round(h*.74)
    mw,mh=round(w*.90),round(h*.90)
    return [(x,y,x+cw,y+ch) for y in (0,h-ch) for x in (0,w-cw)]+[
        ((w-mw)//2,(h-mh)//2,(w-mw)//2+mw,(h-mh)//2+mh)]

def tile_predict(model,img):
    h,w=img.shape[:2]
    rows=[]
    for num,(x,y,right,bottom) in enumerate(crops(w,h)):
        view=img[y:bottom,x:right]
        for (a,b,c,d),score in infer(model,view,640):
            touches=(x>0 and a<=2) or (y>0 and b<=2) or (right<w and c>=right-x-2) or (bottom<h and d>=bottom-y-2)
            rows.append({"xyxy":[x+a,y+b,x+c,y+d],"score":score,"tile":num,"touches_interior_edge":touches})
    return rows

def accepted(boxes,conf,w,h):
    return [r for r in boxes if r["score"]>=conf and not r.get("touches_interior_edge",False)
            and 0<area(r["xyxy"])<.60*w*h and min(dimensions(r["xyxy"]))<.85*min(w,h)]

def score_out(boxes, truth):
    winner=max(boxes,key=lambda r:r["score"],default=None)
    r=truth["box"]
    return {"published":winner is not None,"top_iou":iou(winner["xyxy"],r) if winner and r else None,
            "any_iou":max((iou(b["xyxy"],r) for b in boxes),default=0) if r else None,
            "top":winner,"candidates":len(boxes)}

def summarize(records):
    active=defaultdict(list)
    for case in records:
        for key, gates in case["methods"].items():
            for gate,row in gates.items():
                for group in ("all",case["group"]):
                    active[(key,gate,group)].append((case,row))
    data={}
    for (k,gate,group), rows in active.items():
        positive=[m for case,m in rows if case["present"] and case["box"]]
        negative=[m for case,m in rows if not case["present"]]
        data.setdefault(k,{}).setdefault(gate,{})[group]={
            "positive_n":len(positive),"negative_n":len(negative),
            "top_iou50":sum((m["top_iou"] or 0)>=.5 for m in positive),
            "any_iou50":sum((m["any_iou"] or 0)>=.5 for m in positive),
            "negative_with_report":sum(m["published"] for m in negative),
            "miss_geometry_no_report":sum(not m["published"] for m in positive)}
    return data

def run_one(model,records):
    out=[]
    digests={}
    decoded=load_frames(records)
    r,img,digests=next(decoded)
    for size in (640,960,1280):
        infer(model,img,size)
    from itertools import chain
    for i,(r,img,digests) in enumerate(chain([(r,img,digests)],decoded),1):
        h,w=img.shape[:2]
        cache={}
        timings={}
        for size in (640,960,1280):
            start=perf_counter()
            name=f"global_{size}"
            cache[name]=[{"xyxy":b,"score":s} for b,s in infer(model,img,size)]
            timings[name]=1000*(perf_counter()-start)
        start=perf_counter()
        cache["tiles_only_640"]=tile_predict(model,img)
        timings["tiles_only_640"]=1000*(perf_counter()-start)
        methods={}
        for conf in (.25,.50):
            choices={m:accepted(b,conf,w,h) for m,b in cache.items()}
            global640=choices["global_640"]
            local=choices["tiles_only_640"]
            consensus=[r for r in local if any(
               r["tile"]!=b["tile"] and iou(r["xyxy"],b["xyxy"])>=.50 for b in local)]
            choices["fallback_640"]=global640 or local
            choices["fallback_agreement_640"]=global640 or consensus
            for name,ret in choices.items():
                methods.setdefault(name,{})[str(conf)]=score_out(ret,r)
        out.append({**r,"width":w,"height":h,"methods":methods,"milliseconds":timings,"raw_predictions":cache})
        if i%25==0:
            print(f"  {i}/{len(records)}",flush=True)
    return out,digests

def main():
    records,provenance=labels()
    criteria=OUT/"protocol.json"
    dump(OUT/"sample_plan.json",{"provenance_sha256":provenance,"protocol_sha256":sha(criteria),"rows":records})
    n=len(records)
    print(f"{n} frames, {sum(r['present'] for r in records)} positive; {len(set(r['source'] for r in records))} sources",flush=True)
    active=read(ROOT/"outputs/active_models.json")
    models={}
    for name,key in [("candidate","board_candidate_neg15"),("default","board")]:
        print(name,flush=True)
        weight=Path(active[key]["weights"])
        rows,source_hashes=run_one(YOLO(str(weight)),records)
        models[name]={"weight_sha256":sha(weight),"weight_name":str(weight.relative_to(ROOT)),"source_sha256":source_hashes,
                      "metrics":summarize(rows),"rows":rows}
        dump(OUT/"scale_crop_results.json",{"stage":"complete" if name=="default" else "candidate_done",
              "plan_sha256":sha(OUT/"sample_plan.json"),"torch":torch.__version__,"device":torch.cuda.get_device_name(0),
              "models":models})
        for method,gates in models[name]["metrics"].items():
            print(method, gates["0.25"]["all"],flush=True)
if __name__=="__main__": main()
