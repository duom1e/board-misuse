"""Time per-frame YOLO inference and fill the white-board reentry cache."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import torch
import ultralytics
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PREV = HERE.parent / "occlusion_exit_20261206"
WHITE = PREV / "annotations/white_reentry_labels.json"
ANN = PREV / "annotations/exit_windows_labels.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def decode(case):
    source = PROJECT / case["source"]
    assert sha(source) == case["source_sha256"]
    video = cv2.VideoCapture(str(source))
    try:
        for row in case["labels"]:
            f = row["frame"]
            video.set(cv2.CAP_PROP_POS_FRAMES,f)
            ok, image = video.read()
            if not ok or video.get(cv2.CAP_PROP_POS_FRAMES) != f+1:
                raise RuntimeError(f"Could not decode {source.name} frame {f}")
            assert hashlib.sha256(image.tobytes()).hexdigest()==row["decoded_bgr_sha256"]
            yield f,image
    finally:
        video.release()


def main():
    cases = {row["id"]:row for p in (ANN, WHITE) for row in read(p)["cases"]}
    ids = ("mobile_pan","mobile_hard_cut","mobile_pan_return","mobile_white_return")
    subset={key: list(decode(cases[key])) for key in ids}
    active=read(PROJECT/"outputs/active_models.json")
    candidates=active["board_candidate_neg15"]["weights"]
    model=YOLO(candidates)
    device=0 if torch.cuda.is_available() else "cpu"
    def predict(image):
        return model.predict(image, imgsz=640, conf=.01, rect=True, verbose=False, device=device)[0]
    for _,frame in subset[ids[0]][:4]:
        predict(frame)
    output={}
    for case_id,frames in subset.items():
        rows=[]
        for number, frame in frames:
            if device == 0:
                torch.cuda.synchronize()
            start=perf_counter()
            prediction=predict(frame)
            if device == 0:
                torch.cuda.synchronize()
            duration=perf_counter()-start
            boxes=[{"score":float(conf),"xyxy":list(map(float,coords))}
                   for conf,coords in zip(prediction.boxes.conf.tolist(),prediction.boxes.xyxy.tolist())]
            rows.append({"frame":number,"elapsed_ms":round(1000*duration,4),"boxes":boxes})
        output[case_id]=rows
    data={"source_annotation_sha256":{p.name:sha(p) for p in (ANN,WHITE)},
        "weights_sha256":sha(Path(candidates)), "device":torch.cuda.get_device_name(0) if device==0 else "CPU",
        "torch":torch.__version__,"ultralytics":ultralytics.__version__,"imgsz":640,"rect":True,
        "confidence_floor":.01,"n_warmup":4,"timing_excludes":"Video decode, model load, concurrent Qwen",
        "cases":output}
    (HERE/"timed_yolo.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print({k:len(v) for k,v in output.items()})


if __name__ == "__main__":
    main()
