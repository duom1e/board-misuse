"""Run sustained media decoding and matched YOLO / archive-only Qwen profiling."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
EXP = HERE.parent
ONLINE = EXP / "occlusion_online_20261207"
EXIT = EXP / "occlusion_exit_20261206"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_by_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stats(values):
    seq = sorted(values)
    if not seq:
        return None
    pick = lambda fraction: seq[max(0, math.ceil(len(seq) * fraction) - 1)]
    return dict(n=len(seq), p50=median(seq), p90=pick(.90), p95=pick(.95), p99=pick(.99), max=seq[-1])


def board_result(detector, bgr, cfg):
    result = detector.predict(bgr, imgsz=cfg["board_input_size"], conf=.01, rect=True,
                              device=0, verbose=False)[0]
    return [{"score":conf,"xyxy":box} for box,conf in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist())
            if conf >= cfg["board_conf"]]


def validity(box, width, height):
    w=box[2]-box[0]
    h=box[3]-box[1]
    return 0 < w*h/(width*height) < .60 and min(w,h)/min(width,height) < .85


class CutProbe:
    """Same native-rate adaptive cut heuristic as the previous development replay."""

    def __init__(self):
        self.old = None
        self.recent = deque(maxlen=8)
        self.epoch = 0
        self.flags = []

    def add(self, bgr, frame):
        small = cv2.resize(bgr,(120,68), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
        chroma = cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256])
        hist = cv2.normalize(chroma,None,alpha=1,norm_type=cv2.NORM_L1)
        gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        if self.old is not None:
            gray_before, hs_before = self.old
            delta = float(np.abs(gray.astype(np.float32)-gray_before).mean()/255)
            base = max(.015, float(np.median(self.recent))) if self.recent else .015
            hs_diff = float(cv2.compareHist(hs_before,hist,cv2.HISTCMP_BHATTACHARYYA))
            if len(self.recent)>=4 and delta>=.12 and hs_diff>=.30 and delta/base>=2.5:
                self.epoch += 1
                self.flags.append({"frame":frame,"epoch":self.epoch,"mad":delta,"hist_distance":hs_diff})
            self.recent.append(delta)
        self.old=gray,hist


def request_qwen(model, processor, stream, prompt, image, cfg, capture, frame, source_id, epoch, batch):
    start=perf_counter()
    with torch.cuda.stream(stream), torch.inference_mode():
        rgb=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        w,h=rgb.size
        rgb.thumbnail((cfg["qwen_long_side"],cfg["qwen_long_side"]))
        packet=[{"role":"user","content":[{"type":"image","image":rgb},{"type":"text","text":prompt}]}]
        ids=processor.apply_chat_template(packet,tokenize=True,add_generation_prompt=True,
                return_dict=True,return_tensors="pt").to(model.device)
        result=model.generate(**ids,max_new_tokens=cfg["qwen_max_new_tokens"],do_sample=False)
        tokens=result[:,ids.input_ids.shape[1]:]
        answer=processor.batch_decode(tokens,skip_special_tokens=True)[0]
    stream.synchronize()
    done=perf_counter()
    row={"source_id":source_id,"batch":batch,"source_frame":frame,"source_shot":epoch,"capture":capture,
         "started":start,"completed":done,"generated_tokens":int(tokens.shape[1]),"answer":answer}
    try:
        fence=chr(96)*3
        text=answer.strip().removeprefix(fence+"json").removeprefix(fence).removesuffix(fence).strip()
        value=json.loads(text)
        if not isinstance(value,dict) or set(value)!={"boards"} or not isinstance(value["boards"],list):
            raise ValueError("expected boards array")
        boxes=[]
        for box in value["boards"]:
            if not isinstance(box,list) or len(box)!=4 or any(type(v) is not int or not 0<=v<=1000 for v in box):
                raise ValueError("bad coordinate")
            x1,y1,x2,y2=box
            if x2<=x1 or y2<=y1:
                raise ValueError("bad box ordering")
            boxes.append([w*x1/1000,h*y1/1000,w*x2/1000,h*y2/1000])
        row["boxes"]=boxes
        row["state"]="valid_box" if any(validity(b,w,h) for b in boxes) else "detections_too_large" if boxes else "explicit_empty"
    except (TypeError, ValueError) as error:
        row["state"]="invalid_json"
        row["error"]=str(error)
    return row


def run_condition(condition, path, cfg, detector, model, processor, prompt):
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(cv2.CAP_PROP_FPS)
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert cap.isOpened() and fps in (25,30,60) and fps%cfg["sample_hz"]==0
    start_frame=round(condition["start_s"]*fps)
    limit=start_frame+round(condition["duration_s"]*fps)
    assert 0<=start_frame<limit<=total
    assert cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
    before_gpu=float(torch.cuda.memory_allocated()/2**20)
    torch.cuda.reset_peak_memory_stats()
    probe=CutProbe()
    stream=torch.cuda.Stream() if condition["qwen"] else None
    planned=int(fps/cfg["sample_hz"])
    every=round(cfg["qwen_request_period_s"]*cfg["sample_hz"])
    rows,jobs,skipped=[],[],[]
    future=None
    request_count=0
    decoded=0
    native_seconds=0.0
    wait_start=perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for frame in range(start_frame,limit,planned):
                tick=wait_start+(frame-start_frame)/fps
                wait=tick-perf_counter()
                if wait>0:
                    sleep(wait)
                decode_start=perf_counter()
                for current in range(start_frame if frame==start_frame else frame-planned+1,frame+1):
                    ret,bgr=cap.read()
                    if not ret or cap.get(cv2.CAP_PROP_POS_FRAMES)!=current+1:
                        raise RuntimeError(f"Cannot read exact frame {current}")
                    decoded+=1
                    probe.add(bgr,current)
                decoded_at=perf_counter()
                native_seconds+=decoded_at-decode_start
                inferred_at=perf_counter()
                boxes=board_result(detector,bgr,cfg)
                published=perf_counter()
                if future and future.done():
                    jobs.append(future.result())
                    future=None
                sample_index=len(rows)
                if condition["qwen"] and sample_index%every==0:
                    request_count+=1
                    if future is None:
                        future=pool.submit(request_qwen,model,processor,stream,prompt,bgr.copy(),
                                           cfg,tick,frame,condition["source_id"],probe.epoch,condition["id"])
                    else:
                        skipped.append(frame)
                h,w=bgr.shape[:2]
                rows.append({"frame":frame,"planned_at_s":tick-wait_start,"observed_shot":probe.epoch,
                             "decode_ms":(decoded_at-decode_start)*1000,
                             "yolo_ms":(published-inferred_at)*1000,"pipeline_ms":(published-tick)*1000,
                             "published_s":published-wait_start,
                             "usable_boxes":[b for b in boxes if validity(b["xyxy"],w,h)],"all_boxes_at_point25":boxes})
            clip_deadline=wait_start+condition["duration_s"]
            if future:
                jobs.append(future.result())
    finally:
        cap.release()
    for result in jobs:
        arrival_native=start_frame+math.floor((result["completed"]-wait_start)*fps)
        at_frame=min(arrival_native, rows[-1]["frame"])
        arrival_epoch=sum(cut["frame"]<=at_frame for cut in probe.flags)
        result["result_age_s"]=result["completed"]-result["capture"]
        result["in_window"]=result["completed"]<=clip_deadline
        result["received_native_estimate"]=arrival_native
        result["crossed_cut_candidate"]=result["source_shot"]!=arrival_epoch
        result["after_1sec"]=result["result_age_s"]>cfg["freshness_s"]
        result["would_pass_time_and_cut"]=result["in_window"] and not result["crossed_cut_candidate"] and not result["after_1sec"]
        result["assignment"]="source_frame_only"
        result["source_s"]=result.pop("capture")-wait_start
        result["started_s"]=result.pop("started")-wait_start
        result["completed_s"]=result.pop("completed")-wait_start
    period_ms=1000/cfg["sample_hz"]
    point={"gpu_allocated_start_mib":before_gpu,
           "gpu_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
           "gpu_peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20}
    counts={"samples":len(rows),"native_frames_decoded":decoded,
            "deadline_met":sum(r["pipeline_ms"]<=period_ms for r in rows),
            "qwen_scheduled":request_count,"qwen_started":len(jobs),"qwen_busy_skipped":len(skipped),
            "qwen_finished_in_window":sum(j["in_window"] for j in jobs),
            "qwen_fresh_same_shot_boxes":sum(j["would_pass_time_and_cut"] and j["state"]=="valid_box" for j in jobs)}
    assert request_count==len(jobs)+len(skipped)
    print(condition["id"],counts,"pipeline",stats([r["pipeline_ms"] for r in rows]),"mem",point,flush=True)
    return {"condition":condition,"fps":fps,"counts":counts,"pipeline_ms":stats([r["pipeline_ms"] for r in rows]),
        "decode_and_cut_ms":stats([r["decode_ms"] for r in rows]),"yolo_only_ms":stats([r["yolo_ms"] for r in rows]),
        "qwen_age_s":stats([j["result_age_s"] for j in jobs]),"gpu":point,"frames":rows,"qwen_jobs":jobs,
        "qwen_skipped_frames":skipped,"native_cut_candidates":probe.flags}


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--quick", action="store_true")
    opts=args.parse_args()
    assert torch.cuda.is_available()
    protocol=HERE/"protocol.json"
    cfg=read(protocol)
    known=list((PROJECT/"待导入视频").glob("*.mp4"))
    model_path=PROJECT/"work/models/Qwen3-VL-2B-Instruct"
    weights=Path(read(PROJECT/"outputs/active_models.json")["board_candidate_neg15"]["weights"])
    prompt_file=ONLINE/"compact_protocol.json"
    prompt=read(prompt_file)["modes"]["compact"]["prompt"]
    detector=YOLO(str(weights))
    model=Qwen3VLForConditionalGeneration.from_pretrained(str(model_path),dtype=torch.bfloat16,device_map="cuda:0",
                attn_implementation="sdpa",local_files_only=True).eval()
    processor=AutoProcessor.from_pretrained(str(model_path),local_files_only=True)
    infos={}
    for condition in cfg["conditions"]:
        vid=condition["source_id"]
        if vid not in infos:
            video,=[path for path in known if vid in path.name]
            infos[vid]=(video,sha(video))
    warm_path=next(iter(infos.values()))[0]
    cap=cv2.VideoCapture(str(warm_path))
    assert cap.set(cv2.CAP_PROP_POS_MSEC,40000)
    ok,example=cap.read()
    cap.release()
    assert ok
    for _ in range(4):
        board_result(detector,example,cfg)
    when=perf_counter()
    request_qwen(model,processor,torch.cuda.Stream(),prompt,example,cfg,when,0,"warmup",0,"warmup")
    out={"stage":"in_progress","device":torch.cuda.get_device_name(0),"torch":torch.__version__,
         "opencv":cv2.__version__,"protocol_sha256":sha(protocol),"prompt_protocol_sha256":sha(prompt_file),
         "board_weights_sha256":sha(weights),"qwen_config_sha256":sha(model_path/"config.json"),
         "videos":{k:{"source":str(p.relative_to(PROJECT)),"sha256":h} for k,(p,h) in infos.items()},
         "results":{}}
    path=HERE/("quick_smoke.json" if opts.quick else "sustained_results.json")
    save(path,out)
    for item in cfg["conditions"]:
        condition={**item,"duration_s":3} if opts.quick else item
        out["results"][item["id"]]=run_condition(condition,infos[item["source_id"]][0],cfg,detector,model,processor,prompt)
        save(path,out)
    out["stage"]="complete"
    save(path,out)


if __name__=="__main__":
    main()
