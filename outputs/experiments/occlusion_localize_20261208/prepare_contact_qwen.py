"""Rebuild the locked Qwen input JPEGs from contact-truth frame numbers."""
import cv2
import hashlib
import json
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent


def digest(file):
    with file.open("rb") as content:
        return hashlib.file_digest(content,"sha256").hexdigest()


def main():
    root=HERE.parents[2]
    raw=(HERE/"contact/source_contact_truth.json").read_bytes()
    truth=json.loads(raw.decode("utf-8-sig"))
    selected={}
    for row in truth["labels"]:
        if row["relation"]!="no_target":
            selected.setdefault(row["source_id"],{})[row["source_frame"]]=row
    sets={}
    for src, targets in selected.items():
        video=root/truth["sources"][src]["project_relative_path"]
        assert digest(video)==truth["sources"][src]["source_sha256"]
        cap=cv2.VideoCapture(str(video))
        native=HERE/"contact/inference_frames"/src
        native.mkdir(parents=True, exist_ok=True)
        rows=[]
        try:
            for frame,row in sorted(targets.items()):
                assert cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,img=cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==frame+1
                assert hashlib.sha256(img.tobytes()).hexdigest()==row["decoded_bgr_sha256"]
                image=native/f"{frame}.jpg"
                Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).save(image,quality=96,subsampling=0)
                rows.append(dict(frame=frame,image=image.relative_to(HERE).as_posix(),image_sha256=digest(image)))
        finally:
            cap.release()
        sets[src]={"keyframes":rows}
    (HERE/"contact_qwen_manifest.json").write_text(
        json.dumps({"labels_sha256":hashlib.sha256(raw).hexdigest(),"sets":sets},ensure_ascii=False,indent=2)+"\n",
        encoding="utf-8")


if __name__=="__main__": main()
