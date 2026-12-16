"""Frozen current-frame YOLO baselines for annotated recheck windows."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = HERE.parent / "occlusion_recheck_20261209/recheck_manifest.json"
SOURCES = HERE.parent / "occlusion_foodtrack_20261209/tracking_inputs.json"
REGISTRY = ROOT / "outputs/active_models.json"
PREDICTIONS = HERE / "light_proposals.json"
SCORES = HERE / "light_proposal_scores.json"

MODELS = ("foodseg", "food_type", "vegetable")
SIZES = (640, 960)
FLOOR = .01
THRESHOLDS = (.05, .10, .25)
KNOWN = {"board", "held", "container"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def decode(manifest, sources):
    decoded = []
    verified_sources = {}
    for window in manifest["windows"]:
        video = window["video"]
        source = sources[video]
        path = ROOT / source["project_relative_path"]
        if path not in verified_sources:
            verified_sources[path] = digest(path)
        assert verified_sources[path] == source["source_sha256"], video
        grid = {r["frame"] for r in window["grid"]}
        anchors = {r["frame"]: r["decoded_bgr_sha256"] for r in window["anchors"]}
        controls = {r["frame"]: r["decoded_bgr_sha256"] for r in window["controls"]}
        video_capture = cv2.VideoCapture(str(path))
        size = source["native_wh"]
        assert video_capture.isOpened() and abs(video_capture.get(cv2.CAP_PROP_FPS)-source["fps"]) < .01
        try:
            for frame in sorted(grid | anchors.keys() | controls.keys()):
                assert video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame), (video, frame)
                ok, pixels = video_capture.read()
                assert ok and video_capture.get(cv2.CAP_PROP_POS_FRAMES) == frame + 1 and list(pixels.shape[1::-1]) == size
                sha = hashlib.sha256(pixels.tobytes()).hexdigest()
                assert frame not in anchors or sha == anchors[frame], (video, frame, "anchor")
                assert frame not in controls or sha == controls[frame], (video, frame, "control")
                decoded.append(({"window": window["id"], "video": video, "frame": frame,
                                 "is_grid": frame in grid, "is_anchor": frame in anchors,
                                 "is_control": frame in controls, "frame_sha256": sha}, pixels))
        finally:
            video_capture.release()
    return decoded


def infer():
    import torch
    import ultralytics
    from ultralytics import YOLO

    manifest = load(MANIFEST)
    assert manifest["prior_truth_sha256"] == digest(SOURCES)
    frames = decode(manifest, load(SOURCES)["sources"])
    registry = load(REGISTRY)
    predeclared = {"models":list(MODELS),"image_sizes":list(SIZES),"confidence_floor":FLOOR,
                   "analysis_confidences":list(THRESHOLDS),"rect":True, "iou_nms":.7,"half":False,"device":0}
    data = {"stage":"in_progress", "manifest_sha256":digest(MANIFEST),"sources_sha256":digest(SOURCES),
            "active_models_sha256":digest(REGISTRY),"predictor_settings":predeclared,"weights":{},
            "timing_scope":"Unbatched synchronized CUDA comparison after 3 warmups per model/size; includes prediction and box retrieval, excludes JPEG, decode and record serialization.",
            "device":torch.cuda.get_device_name(0),"torch":str(torch.__version__),
            "opencv":cv2.__version__,"ultralytics":ultralytics.__version__,"rows":[]}
    for name in MODELS:
        weight = Path(registry[name]["weights"])
        data["weights"][name] = {"path":weight.relative_to(ROOT).as_posix(),"sha256":digest(weight)}
        model = YOLO(str(weight))
        for size in SIZES:
            def predict(image):
                return model.predict(image, imgsz=size, conf=FLOOR, rect=True, iou=.7,
                                     half=False, device=0, verbose=False)[0]
            for _, image in frames[:3]:
                predict(image)
            torch.cuda.synchronize()
            elapsed = []
            for meta, pixels in frames:
                start = perf_counter()
                result = predict(pixels)
                xyxy = result.boxes.xyxy.tolist()
                scores = result.boxes.conf.tolist()
                classes = result.boxes.cls.tolist()
                torch.cuda.synchronize()
                seconds = perf_counter()-start
                elapsed.append(seconds)
                boxes = [{"xyxy":x,"score":s,"class_id":int(c),"class_name":result.names[int(c)]}
                         for x,s,c in zip(xyxy,scores,classes,strict=True) if x[2]>x[0] and x[3]>x[1]]
                data["rows"].append({**meta,"model":name,"imgsz":size,"inference_s":round(seconds,6),"boxes":boxes})
            write(PREDICTIONS,data)
            print(name, size, len(elapsed), f"median={median(elapsed)*1000:.1f}ms", flush=True)
        del model
    data["stage"] = "complete"
    write(PREDICTIONS,data)


def iou(a,b):
    ix = max(0,min(a[2],b[2])-max(a[0],b[0]))
    iy = max(0,min(a[3],b[3])-max(a[1],b[1]))
    intersect = ix*iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersect
    return intersect/union if union else 0.


def score():
    manifest,preds = load(MANIFEST),load(PREDICTIONS)
    assert preds["manifest_sha256"] == digest(MANIFEST) and preds["stage"]=="complete"
    lookup = {(r["window"],r["frame"],r["model"],r["imgsz"]):r for r in preds["rows"]}
    assert len(lookup) == len(preds["rows"])
    settings = preds["predictor_settings"]
    results = []
    detailed = []
    for model in settings["models"]:
        for size in settings["image_sizes"]:
            for threshold in settings["analysis_confidences"]:
                cases = []
                total_boxes = []
                timing = []
                for w in manifest["windows"]:
                    for g in w["grid"]:
                        source = lookup[w["id"],g["frame"],model,size]
                        timing.append(source["inference_s"])
                        total_boxes.append(sum(b["score"]>=threshold for b in source["boxes"]))
                    for r in (*w["anchors"],*w["controls"]):
                        source = lookup[w["id"],r["frame"],model,size]
                        boxes = sorted((b for b in source["boxes"] if b["score"]>=threshold),
                                       key=lambda b:b["score"],reverse=True)
                        ref = r.get("food_box") or r.get("control_seed",{}).get("food_box")
                        overlaps = [iou(b["xyxy"],ref) for b in boxes] if ref is not None else []
                        best = max(overlaps, default=0.) if ref is not None else None
                        first_match = next((rank for rank,value in enumerate(overlaps,start=1) if value >=.5),None)
                        cases.append({"window":w["id"],"frame":r["frame"],"camera":w["camera"],"state":r.get("state"),
                                      "control":r.get("kind"),"n_proposals":len(boxes),"max_iou":best,
                                      "first_matching_confidence_rank":first_match,"iou50":first_match is not None})
                known = [r for r in cases if r["state"] in KNOWN]
                negatives = [r for r in cases if r["control"] and r["control"]!="occluded_unknown"]
                cohorts = {}
                for key in ("all", "fixed", "moving", *sorted(KNOWN)):
                    relevant = [r for r in known if key in ("all",r["camera"],r["state"])]
                    cohorts[key] = {"iou50":sum(r["iou50"] for r in relevant),"n":len(relevant),
                                    "with_proposals":sum(bool(r["n_proposals"]) for r in relevant),
                                    "confidence_top1_matches":sum(r["first_matching_confidence_rank"]==1 for r in relevant),
                                    "confidence_top3_matches":sum(0<(r["first_matching_confidence_rank"] or 0)<=3
                                                                  for r in relevant)}
                summarized = {"model":model,"imgsz":size,"threshold":threshold,"anchor_cohorts":cohorts,
                              "grid_frames":len(timing),"grid_boxes":sum(total_boxes),
                              "grid_boxes_per_frame":sum(total_boxes)/len(total_boxes),
                              "grid_frames_with_proposals":sum(bool(n) for n in total_boxes),
                              "median_inference_ms":round(median(timing)*1000,3),
                              "negative_controls":len(negatives),
                              "negative_with_proposals":sum(bool(r["n_proposals"]) for r in negatives),
                              "negative_with_box_in_old_region":sum(r["iou50"] for r in negatives)}
                results.append(summarized)
                detailed.append({**{k:summarized[k] for k in ("model","imgsz","threshold")},"rows":cases})
                print(model,size,threshold,cohorts["all"],"held",cohorts["held"],"grid",sum(total_boxes),flush=True)
    write(SCORES,{"manifest_sha256":digest(MANIFEST),"predictions_sha256":digest(PREDICTIONS),
                  "scorer_sha256":digest(Path(__file__)),
                  "contact_and_identity_scope":"Strict IoU≥.50 against previous target ROI. Negative overlap is an old-location candidate, not proof of tracked target identity. Other unlabelled items may be real food.",
                  "summary":results,"detail":detailed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("infer","score"))
    args = parser.parse_args()
    (infer if args.phase=="infer" else score)()


if __name__ == "__main__":
    main()

