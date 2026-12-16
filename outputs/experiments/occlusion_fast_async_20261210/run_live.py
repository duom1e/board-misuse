"""Actual wall-clock replay of FoodSeg with an optional Qwen worker on the same GPU."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from threading import Condition, Thread
from time import perf_counter, sleep

import cv2
from PIL import Image
import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(EXP/"occlusion_foodtrack_20261209"))
from infer_foodtrack import OPTIONS, PROMPT, model_and_processor, resized, tensors
from run_foodtrack import read, sha, write

PROTOCOL = HERE/"protocol.json"
REFERENCE = EXP/"occlusion_recheck_20261209/recheck_manifest.json"
TRACK = EXP/"occlusion_foodtrack_20261209/tracking_inputs.json"


class ChoiceWorker:
    def __init__(self, choose):
        self.choose = choose
        self.lock = Condition()
        self.pending = None
        self.working = False
        self.closing = False
        self.error = None
        self.completed = []
        self.discarded = []
        self.thread = Thread(target=self.run, name="qwen-recheck")
        self.thread.start()

    def submit(self, item):
        with self.lock:
            if self.error:
                raise RuntimeError("VLM worker failed") from self.error
            if self.pending is not None:
                self.discarded.append({"reason":"replaced", **self.pending[0]})
            self.pending = item
            self.lock.notify()

    def drain(self, window_end, cut_timestamps, ttl):
        with self.lock:
            if self.pending is not None:
                self.discarded.append({"reason":"window_ended", **self.pending[0]})
                self.pending = None
            self.lock.wait_for(lambda: not self.working)
            if self.error:
                raise RuntimeError("VLM worker failed") from self.error
            for r in self.completed:
                age = r["finished_s"] - r["scheduled_source_s"]
                crossed_cut = any(r["scheduled_source_s"] < c <= r["finished_s"] for c in cut_timestamps)
                if r["finished_s"] > window_end:
                    reason = "window_ended"
                elif crossed_cut:
                    reason = "cut_crossed"
                elif age > ttl:
                    reason = "expired"
                else:
                    reason = "source_review_available"
                r.update({"arrival_age_s":age,"crossed_cut":crossed_cut,"availability":reason})
            completed, discarded = self.completed, self.discarded
            self.completed, self.discarded = [], []
            return completed, discarded

    def clear_pending_at_cut(self):
        with self.lock:
            if self.pending is not None:
                self.discarded.append({"reason":"cut_reset", **self.pending[0]})
                self.pending = None

    def run(self):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.pending is not None or self.closing)
                if self.closing:
                    return
                job, rgb, clock = self.pending
                self.pending = None
                self.working = True
            started = perf_counter()
            try:
                answer, logits = self.choose(rgb,job["box"])
                finished = perf_counter()
                with self.lock:
                    self.completed.append({**job,"started_s":started-clock,"finished_s":finished-clock,
                                           "runtime_ms":1000*(finished-started),"answer":answer,"scores":logits})
            except Exception as err:
                with self.lock:
                    self.error = err
                    self.pending = None
            finally:
                with self.lock:
                    self.working = False
                    self.lock.notify_all()

    def close(self):
        with self.lock:
            self.closing = True
            self.pending = None
            self.lock.notify()
        self.thread.join()


def choice():
    model, processor = model_and_processor()
    tokens = {}
    for label in OPTIONS:
        variants = [processor.tokenizer.encode(x,add_special_tokens=False) for x in (label," "+label)]
        tokens[label] = sorted({v[0] for v in variants if len(v)==1})
    assert all(tokens.values())
    assert len(set().union(*map(set,tokens.values()))) == sum(map(len,tokens.values()))

    def choose(bgr,box):
        image = Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        img = resized(image,512,box)
        with torch.inference_mode():
            out = model(**tensors(processor,model.device,img,PROMPT),logits_to_keep=1).logits[0,-1].float()
            scores = {label:float(torch.logsumexp(out[ids],dim=0)) for label,ids in tokens.items()}
        return OPTIONS[max(scores,key=scores.get)],scores

    return choose


def load_frames(windows,sources):
    result, verified = {}, set()
    for win in windows:
        video = win["video"]
        source = sources[video]
        src = ROOT/source["project_relative_path"]
        if video not in verified:
            assert sha(src)==source["source_sha256"]
            verified.add(video)
        local = {}
        cap = cv2.VideoCapture(str(src))
        try:
            assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-win["fps"]) < .01
            for row in win["grid"]:
                idx = row["frame"]
                assert cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
                ok,img = cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==idx+1
                assert list(img.shape[1::-1])==source["native_wh"]
                local[idx] = img
        finally:
            cap.release()
        result[win["id"]] = local
    return result


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode",required=True,choices=("solo","concurrent"))
    args = cli.parse_args()
    cfg = read(PROTOCOL)
    spec = cfg["detector"]
    cutoff = spec["operating_confidence"]
    recheck = read(REFERENCE)
    assert recheck["prior_truth_sha256"]==sha(TRACK)
    windows = recheck["windows"]
    images = load_frames(windows,read(TRACK)["sources"])
    source_meta = read(ROOT/"outputs/active_models.json")[spec["key"]]
    weights = Path(source_meta["weights"])
    detector = YOLO(str(weights))

    def proposals(bgr):
        with torch.inference_mode():
            result = detector.predict(bgr,device=0,imgsz=spec["imgsz"],rect=spec["rect"],
                                      conf=spec["cache_confidence"],verbose=False)[0].boxes
            scores, coords, classes = result.conf.tolist(),result.xyxy.tolist(),result.cls.tolist()
        return [{"box":box,"confidence":score,"class":int(cat)}
                for box,score,cat in zip(coords,scores,classes,strict=True)
                if score>=cutoff and box[0]<box[2] and box[1]<box[3]]

    first = next(iter(images[windows[0]["id"]].values()))
    if args.mode=="concurrent":
        qwen = choice()
        h,w = first.shape[:2]
        qwen(first,(.1*w,.1*h,.9*w,.9*h))
        worker = ChoiceWorker(qwen)
    else:
        worker = None
    out = HERE/f"live_{args.mode}.json"
    artifact = {"stage":"in_progress","mode":args.mode,"protocol_sha256":sha(PROTOCOL),
                "reference_sha256":sha(REFERENCE),"source_registry_sha256":sha(TRACK),
                "foodseg_weights_sha256":sha(weights),"qwen_config_sha256":sha(ROOT/"work/models/Qwen3-VL-4B-Instruct/config.json"),
                "gpu":torch.cuda.get_device_name(0),"pytorch":torch.__version__,"windows":[]}
    try:
        for _ in range(3):
            proposals(first)
        for win in windows:
            fps, f0 = win["fps"],win["start"]
            rows, count = [], 0
            cuts = [(r["frame"]-f0)/fps for r in win["grid"] if r["activity"]["possible_cut"]]
            duration = (win["end"]-f0)/fps
            clock = perf_counter()
            for entry in win["grid"]:
                frame = entry["frame"]
                t = (frame-f0)/fps
                wait = clock+t-perf_counter()
                if wait>0:
                    sleep(wait)
                rgb = images[win["id"]][frame]
                begin = perf_counter()
                boxes = proposals(rgb)
                finish = perf_counter()
                rows.append({"frame":frame,"scheduled_source_s":t,"started_s":begin-clock,"done_s":finish-clock,
                             "yolo_ms":1000*(finish-begin),"proposals":boxes})
                if worker is not None and entry["activity"]["possible_cut"]:
                    worker.clear_pending_at_cut()
                if worker is not None and boxes:
                    strongest = max(boxes,key=lambda b:b["confidence"])
                    worker.submit(({"frame":frame,"scheduled_source_s":t,"submitted_s":finish-clock,
                                    **strongest},rgb,clock))
                    count += 1
            completed, discarded = worker.drain(duration,cuts,cfg["async"]["freshness_seconds"]) if worker else ([],[])
            artifact["windows"].append({"id":win["id"],"camera":win["camera"],"duration_s":duration,"rows":rows,
                                         "submitted":count,"completed":completed,"discarded":discarded})
            print(win["id"],"detector",len(rows),"submitted",count,"completed",len(completed),
                  Counter(r["availability"] for r in completed),flush=True)
            write(out,artifact)
        artifact["stage"] = "complete"
        write(out,artifact)
    finally:
        if worker:
            worker.close()


if __name__=="__main__":
    run()
