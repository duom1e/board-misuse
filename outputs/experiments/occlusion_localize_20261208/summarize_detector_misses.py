"""Account for misses using the raw cached 960 and 640 proposals."""
from collections import Counter
from pathlib import Path
from run_scale_crop import accepted, dump, iou, read, sha

OUT=Path(__file__).resolve().parent


def main():
    source=OUT/"scale_crop_results.json"
    replay=read(source)
    assert replay["stage"]=="complete"
    models={}
    for name, model in replay["models"].items():
        details={}
        for scale in (640,960,1280):
            key=f"global_{scale}"
            rows=[]
            for r in model["rows"]:
                if not r["present"]:
                    continue
                b=r["box"]
                cands=r["raw_predictions"][key]
                aligned=[c for c in cands if iou(c["xyxy"],b)>=.50]
                enough=[c for c in aligned if c["score"]>=.25]
                credible=accepted(enough,.25,r["width"],r["height"])
                top=r["methods"][key]["0.25"]
                if (top["top_iou"] or 0)>=.50:
                    state="top_correct"
                elif not aligned:
                    state="no_cached_iou50_candidate"
                elif not enough:
                    state="below_0p25"
                elif not credible:
                    state="rejected_by_size"
                else:
                    state="outranked"
                rows.append({"source":r["source"],"frame":r["frame"],"image":r["image"],"state":state})
            details[key]={"counts":dict(Counter(r["state"] for r in rows)),"rows":rows}
            print(name,key,details[key]["counts"])
        models[name]=details
    dump(OUT/"miss_accounting.json",{"scale_crop_results_sha256":sha(source),"models":models,
          "scope":"Each positive falls in one bucket. Proposal cache contains NMS survivors with score at least 0.025, so no cached match does not prove no pre-NMS proposal."})


if __name__=="__main__":
    main()
