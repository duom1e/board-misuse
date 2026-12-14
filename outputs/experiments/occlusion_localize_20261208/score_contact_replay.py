"""Trace geometry and container safeguards without asserting physical contact."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]))
from food_region_gate import locate


def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def geometry_ok(box,w,h):
    a=box[2]-box[0]
    b=box[3]-box[1]
    return 0<a*b<.60*w*h and min(a,b)<.85*min(w,h)


def outcome(relation,decision):
    if relation=="unknown":
        return "unverified_" + decision
    if relation=="direct":
        return {"board_candidate":"true_board_candidate","container_candidate":"wrong_container",
                "uncertain":"abstained_direct"}[decision]
    return {"board_candidate":"false_board_candidate","container_candidate":"container_candidate",
            "uncertain":"abstained_negative"}[decision]


def main():
    labels=OUT/"contact/source_contact_truth.json"
    manifest=OUT/"contact_qwen_manifest.json"
    preds=OUT/"contact_qwen_predictions.json"
    doc=read(labels)
    frames=read(preds)
    assert frames["stage"]=="complete" and frames["manifest_sha256"]==digest(manifest)
    assert read(manifest)["labels_sha256"]==digest(labels)
    predictions={(row["case"],row["frame"]):row for row in frames["rows"]}
    modes=("manual_board_only","manual_board_qwen_container","qwen_board_only","qwen_board_qwen_container")
    output=[]
    for row in doc["labels"]:
        food=row.get("target_food_roi_xyxy")
        if not food:
            continue
        source,frame=row["source_id"],row["source_frame"]
        data=predictions[(source,frame)]
        w,h=doc["sources"][source]["native_wh"]
        boxes=data.get("pixel_boxes",{})
        board=[b for b in boxes.get("boards",[]) if geometry_ok(b,w,h)]
        containers=boxes.get("containers",[])
        reference=[row["visible_board_roi_xyxy"]] if row["visible_board_roi_xyxy"] else []
        verdicts={}
        for m, (boards, culprits) in zip(modes,(
            (reference,[]),(reference,containers),(board,[]),(board,containers))):
            verdicts[m]=locate(food,boards,culprits)
        output.append({"label_id":row["label_id"],"source_id":source,"frame":frame,
            "relation":row["relation"],"qwen_parse_ok":"parse_error" not in data,
            "model_board_boxes":board,"model_container_boxes":containers,"results":verdicts})
    scorable={"direct","container_over_board","container_beside_board"}
    totals={}
    for mode in modes:
        totals[mode]={}
        for group in ("same_frame_scorable","direct","container_over_board","container_beside_board","container_board_out_of_view","unknown"):
            subset=[r for r in output if (r["relation"] in scorable if group=="same_frame_scorable" else r["relation"]==group)]
            counter=Counter(outcome(r["relation"],r["results"][mode]["location"]) for r in subset)
            totals[mode][group]={"n":len(subset),"outcomes":dict(counter)}
    result={"inputs":{p.name:digest(p) for p in (labels,manifest,preds,OUT.parents[1]/"food_region_gate.py")},
            "scope":"Manual target food boxes in all arms. Qwen full prompt predicts region boxes on source frames. The existing gate provides geometry-only candidates. No food detector scoring, positive physical contact automation or board-usage verification.",
            "stats":totals,"rows":output}
    (OUT/"contact_geometry_replay.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(totals,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
