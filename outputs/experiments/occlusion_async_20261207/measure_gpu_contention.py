"""Measure 5 Hz deadline service with real simultaneous inference on this laptop."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter, sleep

import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from ultralytics import YOLO

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
EXIT=HERE.parent/"occlusion_exit_20261206"
ONLINE=HERE.parent/"occlusion_online_20261207"
WINDOW=3
PERIOD=.20


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def measure(detector, frames, model, processor, inputs, worker_count):
    begin=Barrier(2) if worker_count else None

    def qwen_worker():
        begin.wait()
        started=perf_counter()
        stream=torch.cuda.Stream()
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(WINDOW):
                model.generate(**inputs, max_new_tokens=96, do_sample=False)
        stream.synchronize()
        return [started, perf_counter()]

    def yolo_worker():
        if begin:
            begin.wait()
        tick=perf_counter()
        rows=[]
        for n, (frame_id, image) in enumerate(frames):
            deadline=tick+n*PERIOD
            wait=deadline-perf_counter()
            if wait>0:
                sleep(wait)
            start=perf_counter()
            with torch.inference_mode():
                result=detector.predict(image,imgsz=640,conf=.01,rect=True,device=0,verbose=False)[0]
                count=len(result.boxes.conf.cpu().tolist())
            now=perf_counter()
            rows.append({"frame":frame_id,"dispatch_delay_ms":(start-deadline)*1000,
                         "finish_seconds":now,"duration_ms":(now-start)*1000,
                         "deadline_elapsed_ms":(now-deadline)*1000,"boxes":count})
        return rows

    if not worker_count:
        rows=yolo_worker()
        interval=None
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fy=pool.submit(yolo_worker)
            fq=pool.submit(qwen_worker)
            rows, interval=fy.result(), fq.result()
    for row in rows:
        end=row.pop("finish_seconds")
        row["during_qwen_window"]=bool(interval and interval[0]<=end<=interval[1])
    elapsed=[r["deadline_elapsed_ms"] for r in rows]
    return {"n":len(rows),"elapsed_ms_median":median(elapsed),
            "elapsed_ms_max":max(elapsed),"finished_by_200_ms":sum(x<=200 for x in elapsed),
            "qwen_total_s":interval[1]-interval[0] if interval else None,"rows":rows}


def main():
    assert torch.cuda.is_available()
    weights=Path(read(PROJECT/"outputs/active_models.json")["board_candidate_neg15"]["weights"])
    detector=YOLO(str(weights))
    saved=EXIT/"frame_manifest.json"
    data=read(saved)["cases"]["wood_hold_cut"]
    frames=[(r["frame"],cv2.imread(str(EXIT/r["file"]))) for r in data["rows"][:20]]
    assert all(im is not None for _,im in frames)
    location=PROJECT/"work/models/Qwen3-VL-2B-Instruct"
    model=Qwen3VLForConditionalGeneration.from_pretrained(str(location),dtype=torch.bfloat16,
                    device_map="cuda:0",attn_implementation="sdpa",local_files_only=True).eval()
    processor=AutoProcessor.from_pretrained(str(location),local_files_only=True)
    image_path=EXIT/"frames/wood_hold_cut/f004086.jpg"
    with Image.open(image_path) as im:
        rgb=im.convert("RGB")
    rgb.thumbnail((512,512))
    prompt=read(ONLINE/"compact_protocol.json")["modes"]["compact"]["prompt"]
    content=[{"type":"image","image":rgb},{"type":"text","text":prompt}]
    inputs=processor.apply_chat_template([{"role":"user","content":content}],
        tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(model.device)
    with torch.inference_mode():
        for _,img in frames[:4]:
            detector.predict(img,imgsz=640,conf=.01,rect=True,device=0,verbose=False)
        model.generate(**inputs,max_new_tokens=96,do_sample=False)
    torch.cuda.synchronize()
    measured={}
    for name,workers in (("standalone",0),("shared_gpu",1)):
        measured[name]=measure(detector,frames,model,processor,inputs,workers)
        print(name,{k:v for k,v in measured[name].items() if k!="rows"},flush=True)
    with weights.open("rb") as file:
        weight_digest=hashlib.file_digest(file,"sha256").hexdigest()
    out={"device":torch.cuda.get_device_name(0),"weights_sha256":weight_digest,
         "qwen_fixed_image_sha256":hashlib.sha256(image_path.read_bytes()).hexdigest(),
         "sample_period_seconds":PERIOD,"qwen_requests_in_burst":WINDOW,
         "limitations":"Single short warm run. GPU shared by two Python worker threads; Qwen uses its own stream. Repeated one archived image three times as throughput pressure, not a quality test. Video decode and image disk reads excluded.", "results":measured}
    (HERE/"gpu_contention.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
