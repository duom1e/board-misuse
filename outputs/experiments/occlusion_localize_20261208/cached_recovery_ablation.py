"""Inspect frozen detections without re-inference or ground truth in policy decisions."""
from pathlib import Path
from statistics import median
import hashlib
import json

from run_scale_crop import accepted, area, dimensions, dump, iou, read, score_out, summarize

OUT=Path(__file__).resolve().parent


def main():
    path=OUT/"scale_crop_results.json"
    archive=read(path)
    assert archive["stage"]=="complete"
    results={}
    for name,model in archive["models"].items():
        all_rows=[]
        times={a:[] for a in ("fallback_640_960","fallback_640_1280","fallback_640_960_1280")}
        for stored in model["rows"]:
            r={key:stored[key] for key in ("source","group","frame","present","box","image")}
            r["methods"]={}
            w,h=stored["width"],stored["height"]
            raws=stored["raw_predictions"]
            for conf in (.25,.50):
                all_640, all_960, all_1280=[raws[f"global_{s}"] for s in (640,960,1280)]
                a,b,c=[accepted(bxs,conf,w,h) for bxs in (all_640,all_960,all_1280)]
                for size, boxes in ((640,all_640),(960,all_960),(1280,all_1280)):
                    available=[box for box in boxes if box["score"]>=conf]
                    available_area=[box for box in available if 0<area(box["xyxy"])<.60*w*h]
                    available_short=[box for box in available if 0<min(dimensions(box["xyxy"]))<.85*min(w,h)]
                    for gate, selection in (("raw",available),("area_only",available_area),("short_only",available_short)):
                        r["methods"].setdefault(f"{gate}_{size}",{})[str(conf)]=score_out(selection,r)
                variants={"fallback_640_960":a or b, "fallback_640_1280":a or c,
                    "fallback_640_960_1280":a or b or c,
                    "960_agrees_with_1280_when_640_missing":a or [
                        cand for cand in b if any(iou(cand["xyxy"],x["xyxy"])>=.5 for x in c)]}
                for k,v in variants.items():
                    r["methods"].setdefault(k,{})[str(conf)]=score_out(v,r)
                if conf==.25:
                    t=stored["milliseconds"]
                    times["fallback_640_960"].append(t["global_640"]+(t["global_960"] if not a else 0))
                    times["fallback_640_1280"].append(t["global_640"]+(t["global_1280"] if not a else 0))
                    times["fallback_640_960_1280"].append(t["global_640"]+(t["global_960"] if not a else 0)
                        +(t["global_1280"] if not a and not b else 0))
            all_rows.append(r)
        stable=summarize(all_rows)
        grouped={}
        for src in sorted(set(r["source"] for r in all_rows)):
            subset=[{**r,"group":r["source"]} for r in all_rows if r["source"]==src]
            grouped[src]=summarize(subset)
        results[name]={"methods":stable,"results_by_video":grouped,"p50_estimated_model_calls_ms":{k:median(v) for k,v in times.items()},
                       "rows":all_rows}
        print(name)
        for method, sections in stable.items():
            d=sections["0.25"]["all"]
            print(method,d["top_iou50"],d["any_iou50"],d["negative_with_report"])
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    dump(OUT/"cached_recovery_ablation.json",{"source_sha256":digest,
        "note":"Post-hoc mechanism diagnostic. Cascades use only model output with joint size gate. Timings sum previously measured isolated passes, not an executed online pipeline.",
        "models":results})


if __name__=="__main__":
    main()
