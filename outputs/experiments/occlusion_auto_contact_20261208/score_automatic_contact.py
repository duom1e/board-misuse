"""Separate automatic food proposal coverage from geometry-only region assignment."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys

from run_food_detectors import OUT, PRIOR, ROOT, read, sha, write
sys.path.insert(0,str(ROOT/"outputs"))
from food_region_gate import locate

DIRECT="direct"
CONTAINERS={"container_over_board","container_beside_board","container_board_out_of_view"}
SCORED={DIRECT,*CONTAINERS}


def area(box):
    return max(0,box[2]-box[0])*max(0,box[3]-box[1])


def overlap(box,target):
    a,b=area(box),area(target)
    common=area([max(box[0],target[0]),max(box[1],target[1]),min(box[2],target[2]),min(box[3],target[3])])
    return common/(a+b-common), common/a, common/b


def match(targets, guesses, metric):
    edges=[]
    for truth in targets:
        ref=truth["target_food_roi_xyxy"]
        eligible=[]
        for idx,guess in enumerate(guesses):
            box=guess["box"]
            iou,inside,cover=overlap(box,ref)
            cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
            by_roi=inside>=.70 and cover>=.20 and ref[0]<=cx<=ref[2] and ref[1]<=cy<=ref[3]
            if iou>=.5 or (metric=="grouped_roi" and by_roi):
                eligible.append((idx,iou,inside,cover))
        edges.append(eligible)

    @lru_cache(maxsize=None)
    def choices(row, active):
        if row==len(targets):
            return (0,0.,0.), ()
        objective, tail=choices(row+1,active)
        best=objective, (None,*tail)
        for edge in edges[row]:
            idx,iou,_,_=edge
            if active & (1<<idx):
                continue
            weight, rest=choices(row+1,active | (1<<idx))
            score=(weight[0]+1,weight[1]+iou,weight[2]+guesses[idx]["score"])
            if score>best[0]:
                best=score,(edge,*rest)
        return best
    return choices(0,0)[1]


def usable(b,w,h):
    return 0<area(b)<.60*w*h and min(b[2]-b[0],b[3]-b[1])<.85*min(w,h)


def categorize(relation, location):
    if location=="missing":
        return "missing_food"
    if relation=="unknown":
        return "unknown_"+location
    if location=="uncertain":
        return "abstained"
    expected="board_candidate" if relation==DIRECT else "container_candidate"
    return "correct_candidate" if location==expected else "wrong_"+location


def reduce(rows,mode):
    groups=defaultdict(list)
    for row in rows:
        groups[row["relation"]].append(row)
        if row["relation"] in SCORED:
            groups["all_known_relations"].append(row)
            if row["relation"]!="container_board_out_of_view":
                groups["board_in_view"].append(row)
    return {name:{"n":len(r),"matched":sum(rr["prediction"] is not None for rr in r),
                  "outcomes":dict(Counter(rr["arms"][mode]["outcome"] for rr in r))}
            for name,r in groups.items()}


def main():
    truth_path=PRIOR/"contact/source_contact_truth.json"
    region_path=PRIOR/"contact_qwen_predictions.json"
    manifest=PRIOR/"contact_qwen_manifest.json"
    pred_path=OUT/"automatic_food_predictions.json"
    protocol=OUT/"protocol.json"
    cfg=read(protocol)
    predicted=read(pred_path)
    regions=read(region_path)
    assert predicted["stage"]=="complete" and predicted["labels_sha256"]==read(manifest)["labels_sha256"]==sha(truth_path)
    assert predicted["protocol_sha256"]==sha(protocol) and regions["manifest_sha256"]==sha(manifest)
    assert regions["stage"]=="complete"
    labels=read(truth_path)
    qwen={(r["case"],r["frame"]):r["pixel_boxes"] for r in regions["rows"]}
    targets=defaultdict(list)
    for row in labels["labels"]:
        if row["relation"]!="no_target":
            targets[(row["source_id"],row["source_frame"])].append(row)
    methods={}
    cache={**predicted["detectors"],"qwen_food":{"rows":[
        {"source_id":v,"frame":f,"size":512,"boxes":[{"box":b,"score":1.,"category":"ungrouped"} for b in m["food"]]}
        for (v,f),m in qwen.items()]}}
    for detector,item in cache.items():
        sizes=sorted({r["size"] for r in item["rows"]})
        for size in sizes:
            lookup={(r["source_id"],r["frame"]):r["boxes"] for r in item["rows"] if r["size"]==size}
            confs=cfg["analysis_confidences"] if detector!="qwen_food" else [None]
            for confidence in confs:
                for matching in ("strict_iou","grouped_roi"):
                    all_rows=[]
                    for key, batch in targets.items():
                        src,f=key
                        w,h=labels["sources"][src]["native_wh"]
                        boxes=qwen[key]
                        q_board=[r for r in boxes["boards"] if usable(r,w,h)]
                        pm=[p for p in lookup[key] if confidence is None or p["score"]>=confidence]
                        for gold, choice in zip(batch, match(batch,pm,matching)):
                            observation={"label_id":gold["label_id"],"source":src,"frame":f,"relation":gold["relation"],
                                 "count_predicted_food":len(pm),"prediction":None,"match_metrics":None,"arms":{}}
                            manual_board=[gold["visible_board_roi_xyxy"]] if gold["visible_board_roi_xyxy"] else []
                            arms={"manual_board_only":(manual_board,[]),"manual_board_container":(manual_board,boxes["containers"]),
                                  "auto_board_only":(q_board,[]),"auto_board_container":(q_board,boxes["containers"])}
                            if choice is not None:
                                index, iou, cover_pred, cover_ref=choice
                                observation["prediction"]=pm[index]
                                observation["match_metrics"]={"iou":iou,"prediction_coverage":cover_pred,"reference_coverage":cover_ref}
                            for name,(boards,containers) in arms.items():
                                info=locate(observation["prediction"]["box"],boards,containers) if choice is not None else {"location":"missing"}
                                observation["arms"][name]={**info,"outcome":categorize(gold["relation"],info["location"])}
                            all_rows.append(observation)
                    kid=f"{detector}:{size}:{confidence}:{matching}"
                    methods[kid]={"stats":{mode:reduce(all_rows,mode) for mode in arms},"targets":all_rows}
    write(OUT/"automatic_contact_replay.json",{
        "sha256":{p.name:sha(p) for p in (truth_path,region_path,manifest,pred_path,protocol,ROOT/"outputs/food_region_gate.py")},
        "scope":"Known video sources. Automatic target box matching and geometry replay. Matching uses manual ROI only for scoring, outputs cannot verify physical contact. Unknown and no-target controls excluded from accuracy.",
        "methods":methods})
    for name, val in methods.items():
        if ":0.25:" not in name and not name.startswith("qwen_food"):
            continue
        marks=val["stats"]["auto_board_container"]
        print(name,marks["all_known_relations"],marks["direct"],marks["container_over_board"],marks["unknown"])


if __name__=="__main__": main()
