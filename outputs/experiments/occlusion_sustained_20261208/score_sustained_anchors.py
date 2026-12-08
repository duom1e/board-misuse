"""Score blind development anchors and compare outputs across load conditions."""
from pathlib import Path
import argparse
import json
import hashlib

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def iou(a,b):
    overlap=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    union=area(a)+area(b)-overlap
    return overlap/union if union else 0.


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--labels",type=Path,required=True)
    options=args.parse_args()
    source=HERE/"sustained_results.json"
    raw=read(source)
    assert raw["stage"]=="complete"
    labels={r["source_id"]:r for r in read(options.labels)["clips"]}
    results={}
    parity={}
    for family in ("fixed","mobile"):
        solo=raw["results"][f"{family}_solo"]
        async_run=raw["results"][f"{family}_async"]
        vid=solo["condition"]["source_id"]
        assert vid==async_run["condition"]["source_id"]
        match=labels.get(vid,labels.get(family))
        src_hash=match.get("sha256",match.get("source_sha256",match.get("video_sha256")))
        assert src_hash==raw["videos"][vid]["sha256"],(vid,src_hash)
        scored=match["frames"]
        byframe={r["frame"]:r for r in async_run["frames"]}
        byrequested={r["source_frame"]:r for r in async_run["qwen_jobs"]}
        pairs=list(zip(solo["frames"],async_run["frames"]))
        assert len(pairs)==300 and all(a["frame"]==b["frame"] for a,b in pairs)
        parity[family]={"matched_frames":len(pairs),
                        "changed_board_presence":sum(bool(a["usable_boxes"])!=bool(b["usable_boxes"]) for a,b in pairs),
                        "changed_cut_epoch":sum(a["observed_shot"]!=b["observed_shot"] for a,b in pairs),
                        "exact_usable_box_lists_match":sum(a["usable_boxes"]==b["usable_boxes"] for a,b in pairs)}
        items=[]
        for lab in scored:
            f=lab["source_frame"]
            state=lab.get("state",lab.get("presence"))
            record=byframe[f]
            job=byrequested.get(f)
            ref=lab["bbox_xyxy_visible"]
            qwen=[]
            if job and job["state"]=="valid_box":
                w=match.get("width",match.get("resolution",[0,0])[0])
                h=match.get("height",match.get("resolution",[0,0])[1])
                qwen=[b for b in job.get("boxes",[]) if 0<area(b)<.60*w*h and min(b[2]-b[0],b[3]-b[1])<.85*min(w,h)]
            own=[v["xyxy"] for v in record["usable_boxes"]]
            measure=lambda boxes:max((iou(b,ref) for b in boxes),default=0) if ref else None
            items.append({"frame":f,"state":state,"reference_xyxy":ref,"current_boxes":own,
                  "qwen_source_boxes":qwen,"qwen_source_status":None if job is None else job["state"],
                  "qwen_source_age":None if job is None else job["result_age_s"],
                  "current_best_iou":measure(own),"qwen_best_iou":measure(qwen)})
        results[family]={"source_id":vid,"anchors":items}
    out={"results_sha256":sha(source),"labels_sha256":sha(options.labels), "samples":results,"output_parity":parity}
    (HERE/"sustained_anchor_audit.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for k,d in results.items():
        print(k,parity[k])
        for r in d["anchors"]:
            print(r["frame"],r["state"],r["current_best_iou"],r["qwen_best_iou"],r["qwen_source_status"])
if __name__=="__main__": main()
