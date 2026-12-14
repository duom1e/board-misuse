"""Frozen automatic food predictions on manually reviewed contact anchors."""
import hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import cv2
import torch
from ultralytics import YOLO

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
PRIOR=OUT.parent/"occlusion_localize_20261208"


def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def all_frames(truth):
    groups={}
    for row in truth["labels"]:
        groups.setdefault(row["source_id"],{})[row["source_frame"]]=row["decoded_bgr_sha256"]
    output={}
    for vid,targets in groups.items():
        source=truth["sources"][vid]
        path=ROOT/source["project_relative_path"]
        assert sha(path)==source["source_sha256"]
        cap=cv2.VideoCapture(str(path))
        try:
            for f,digest in sorted(targets.items()):
                cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                ok,img=cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==f+1
                assert hashlib.sha256(img.tobytes()).hexdigest()==digest
                output[(vid,f)]=img
        finally:
            cap.release()
    return output


def main():
    protocol=OUT/"protocol.json"
    truth_path=PRIOR/"contact/source_contact_truth.json"
    cfg=read(protocol)
    truth=read(truth_path)
    frames=all_frames(truth)
    registry=read(ROOT/"outputs/active_models.json")
    out={"stage":"in_progress","protocol_sha256":sha(protocol),"labels_sha256":sha(truth_path),
         "device":torch.cuda.get_device_name(0),"torch":torch.__version__,"opencv":cv2.__version__,
         "native_frames":len(frames),"detectors":{}}
    for label in cfg["detectors"]:
        weights=Path(registry[label]["weights"])
        model=YOLO(str(weights))
        def infer(img,size):
            return model.predict(img,imgsz=size,conf=cfg["cache_minimum_confidence"],
                                 rect=True,device=0,verbose=False)[0]
        for size in cfg["image_sizes"]:
            infer(next(iter(frames.values())),size)
        rows=[]
        for (vid,f),img in frames.items():
            for size in cfg["image_sizes"]:
                start=perf_counter()
                output=infer(img,size)
                confs=output.boxes.conf.tolist()
                boxes=output.boxes.xyxy.tolist()
                classes=output.boxes.cls.tolist()
                elapsed_ms=(perf_counter()-start)*1000
                rows.append({"source_id":vid,"frame":f,"size":size,"elapsed_ms":elapsed_ms,
                    "boxes":[{"box":b,"score":c,"category":model.names[int(k)]} for b,c,k in zip(boxes,confs,classes)]})
        out["detectors"][label]={"weight_path":weights.relative_to(ROOT).as_posix(),"weight_sha256":sha(weights),
            "rows":rows}
        write(OUT/"automatic_food_predictions.json",out)
        print(label,len(rows),round(median(r["elapsed_ms"] for r in rows),2),flush=True)
    out["stage"]="complete"
    write(OUT/"automatic_food_predictions.json",out)


if __name__=="__main__": main()
