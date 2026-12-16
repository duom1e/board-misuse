"""Lock new video-source annotations and export untouched model inputs."""
import argparse
import hashlib
from pathlib import Path
import sys

import cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent/"occlusion_fast_async_20261210"
sys.path.insert(0,str(HERE.parent/"occlusion_transition_20261209"))
from run_transition import KNOWN,read,sha,verify_box,write

PROTOCOL = HERE/"protocol.json"
PRIOR = {p.name:p for p in (
    HERE.parent/"occlusion_localize_20261208/contact/source_contact_truth.json",
    HERE.parent/"occlusion_contact_transfer_20261208/transfer_truth.json",
    HERE.parent/"occlusion_support_20261208/support_truth.json",
    HERE.parent/"occlusion_foodtrack_20261209/tracking_inputs.json",
)}
MODELS = ("foodseg","vegetable","food_type")


def artifacts(batch):
    return {name:HERE/f"{batch}_{name}.json" for name in ("truth","inputs","light","context","queue","review")}


def lock(batch,path):
    truth = read(path)
    spec = read(PROTOCOL)
    files = artifacts(batch)
    source_ids = set(truth["sources"])
    supplemental = batch=="fixed_extra"
    assert len(source_ids)>=(1 if supplemental else 2) and not source_ids.intersection(spec["excluded_previous_rank_sources"])
    assert len(truth["frames"])>=(2 if supplemental else 5)
    assert all(s["camera"]==("fixed" if supplemental else batch) for s in truth["sources"].values())
    trackers = {}
    selected = sorted(truth["frames"],key=lambda r:(r["video"],r["frame"]))
    assert len(selected)==len({(r["video"],r["frame"]) for r in selected})
    assert {r["video"] for r in selected}==source_ids
    for a in selected:
        group_ids = [item["id"] for item in (*a["targets"],*a["distractors"])]
        assert len(group_ids)==len(set(group_ids)),(a["video"],a["frame"])
        for item in (*a["targets"],*a["distractors"]):
            item["id"] = f"{a['video']}:F{a['frame']}:{item['id']}"
    try:
        rows = []
        for r in selected:
            video,frame = r["video"],r["frame"]
            source = truth["sources"][video]
            if video not in trackers:
                path_video = ROOT/source["project_relative_path"]
                assert sha(path_video)==source["source_sha256"]
                trackers[video] = cv2.VideoCapture(str(path_video))
                assert trackers[video].isOpened() and abs(trackers[video].get(cv2.CAP_PROP_FPS)-source["fps"])<.01
            cap = trackers[video]
            assert cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,bgr = cap.read()
            assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==frame+1
            assert list(bgr.shape[1::-1])==source["native_wh"]
            digest = hashlib.sha256(bgr.tobytes()).hexdigest()
            assert r["decoded_bgr_sha256"]==digest,(video,frame)
            w,h = source["native_wh"]
            assert all(t["state"] in KNOWN|{"unknown"} and verify_box(t["box"],w,h) for t in r["targets"])
            assert all(d["kind"] in {"empty_container","bare_board","hand","tool","other"}
                       and verify_box(d["box"],w,h) for d in r["distractors"])
            where = HERE/"inputs"/video/f"{frame}.jpg"
            where.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).save(where,quality=96,subsampling=0)
            rows.append({"video":video,"frame":frame,"decoded_bgr_sha256":digest,
                         "size":[w,h],"image":where.relative_to(HERE).as_posix(),"sha256":sha(where)})
    finally:
        for cap in trackers.values():
            cap.release()
    archive = {}
    for vid in sorted(source_ids):
        archive[vid] = [n for n,q in PRIOR.items() if vid in read(q)["sources"]]
    write(files["truth"],truth)
    write(files["inputs"], {"inputs":rows,"prelabel_sha256":sha(path),"truth_sha256":sha(files["truth"]),
                           "protocol_sha256":sha(PROTOCOL),"prior_bvid_use":archive})
    print(batch,len(selected),"frames",sum(len(r["targets"]) for r in selected),"targets",
          sum(len(r["distractors"]) for r in selected),"distractors",flush=True)


def load_locked(batch):
    files = artifacts(batch)
    truth,inputs = map(read,(files["truth"],files["inputs"]))
    assert inputs["truth_sha256"]==sha(files["truth"]) and inputs["protocol_sha256"]==sha(PROTOCOL)
    return files,truth,inputs


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--batch",required=True,choices=("fixed","moving","fixed_extra"))
    cli.add_argument("--annotations",required=True,type=Path)
    args=cli.parse_args()
    lock(args.batch,args.annotations)


if __name__=="__main__":
    main()
