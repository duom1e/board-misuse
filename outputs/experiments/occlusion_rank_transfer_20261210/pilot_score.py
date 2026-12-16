"""Compare equal review budgets and validate vetoes against targeted annotations."""
import argparse
from statistics import median

from pilot_data import HERE,KNOWN,PREVIOUS,PROTOCOL,load_locked,read,sha,write
from run_transition import match,overlap

ARMS = ("foodseg_confidence","vegetable_confidence","interleave","agreement","agreement_context")
ALL_ARMS = (*ARMS, "food_type_control","food_type_context","food_type_same_queue_context")
DECISIONS = ("before_veto","after_full","after_crop")


def enqueue(batch):
    from rank_context import rank_candidates
    files,_,plan=load_locked(batch)
    light,context=map(read,(files["light"],files["context"]))
    assert light["stage"]==context["stage"]=="complete"
    assert light["inputs_sha256"]==context["inputs_sha256"]==sha(files["inputs"])
    cut=read(PROTOCOL)["pool"]["conf"]
    limit=read(PROTOCOL)["equal_budget"]["review_per_frame"]
    indexed={(r["video"],r["frame"],r["model"]):r for r in light["rows"]}
    regions={(r["video"],r["frame"]):r for r in context["rows"]}
    assert len(indexed)==3*len(plan["inputs"]) and len(regions)==len(plan["inputs"])
    unique={}
    rows=[]
    for item in plan["inputs"]:
        video,frame=item["video"],item["frame"]
        pools={mode:sorted((b for b in indexed[video,frame,mode]["boxes"] if b["score"]>=cut),
                           key=lambda b:b["score"],reverse=True) for mode in ("foodseg","vegetable","food_type")}
        source_context=regions[video,frame].get("regions")
        if source_context is not None:
            source_context={**source_context,"image_size":item["size"]}
        short={m:pools[m][:limit] for m in ("foodseg","vegetable")}
        variants = {
            "foodseg_confidence":[{**r,"model":"foodseg"} for r in short["foodseg"]],
            "vegetable_confidence":[{**r,"model":"vegetable"} for r in short["vegetable"]],
            "interleave":rank_candidates(short,mode="confidence")[:limit],
            "agreement":rank_candidates(short,mode="agreement")[:limit],
            "agreement_context":rank_candidates(short,source_context,mode="context")[:limit],
            "food_type_control":[{**r,"model":"food_type"} for r in pools["food_type"][:limit]],
            "food_type_context":rank_candidates({"food_type":pools["food_type"][:limit]},source_context,mode="context")[:limit],
        }
        selected={}
        for arm, candidates in variants.items():
            selected[arm]=[]
            for r in candidates:
                key=video,frame,tuple(r["box"])
                if key not in unique:
                    unique[key]={"candidate_id":f"{video}-F{frame}-P{1+len(unique):03d}",
                                 "video":video,"frame":frame,"box":r["box"]}
                selected[arm].append({**unique[key],**r})
        rows.append({"video":video,"frame":frame,"arms":selected,
                     "context_valid":source_context is not None,
                     "all_candidate_pools":pools,"qwen_food":source_context["food"] if source_context else []})
    output={"inputs_sha256":sha(files["inputs"]),"protocol_sha256":sha(PROTOCOL),
            "ranker_sha256":sha(HERE/"rank_context.py"),"light_sha256":sha(files["light"]),
            "context_sha256":sha(files["context"]),"frames":rows,"unique_candidates":list(unique.values())}
    write(files["queue"],output)
    print(batch,"unique candidates",len(unique),flush=True)


def assign(refs,candidates):
    mapped=[{"target_food_roi_xyxy":r["box"]} for r in refs]
    choices=match(mapped,candidates,"strict_iou")
    return {r["id"]:candidates[c[0]] if c is not None else None for r,c in zip(refs,choices,strict=True)}


def score_batch(batch):
    from rank_context import eligible_context, shape_flags
    files,truth,plan=load_locked(batch)
    q,c,rev=map(read,(files["queue"],files["context"],files["review"]))
    assert q["inputs_sha256"]==sha(files["inputs"]) and q["ranker_sha256"]==sha(HERE/"rank_context.py")
    assert q["light_sha256"]==sha(files["light"]) and q["context_sha256"]==sha(files["context"])
    assert rev["stage"]=="complete" and rev["queue_sha256"]==sha(files["queue"])
    idx={(r["video"],r["frame"]):r for r in truth["frames"]}
    contexts={(r["video"],r["frame"]):r.get("regions") for r in c["rows"]}
    lookup={p["candidate_id"]:p for p in rev["rows"]}
    assert len(lookup)==len(rev["rows"]) and set(lookup)=={r["candidate_id"] for r in q["unique_candidates"]}
    targets, distractors, efforts, diagnostics = [],[],[],[]
    for row in q["frames"]:
        f=(row["video"],row["frame"])
        a=idx[f]
        base={"video":f[0],"frame":f[1],"camera":batch}
        known=[r for r in a["targets"] if r["state"] in KNOWN]
        unknown=[r for r in a["targets"] if r["state"]=="unknown"]
        regions=contexts[f] or {}
        extent=eligible_context({**regions,"image_size":truth["sources"][f[0]]["native_wh"]})
        for model,pool in row["all_candidate_pools"].items():
            result=assign(known,pool)
            for t in known:
                diagnostics.append({**base,"target":t["id"],"state":t["state"],"model":model,"matched":result[t["id"]] is not None})
        union=[b for name in ("foodseg","vegetable") for b in row["all_candidate_pools"][name]]
        coverage=assign(known,union)
        for t in known:
            diagnostics.append({**base,"target":t["id"],"state":t["state"],"model":"full_foodseg_vegetable_union",
                                "matched":coverage[t["id"]] is not None})
        qwen_boxes=[{"box":b,"score":1.} for b in row["qwen_food"]]
        coverage=assign(known,qwen_boxes)
        for t in known:
            diagnostics.append({**base,"target":t["id"],"state":t["state"],"model":"qwen_full_frame_diagnostic",
                                "matched":coverage[t["id"]] is not None})
        arms=dict(row["arms"])
        arms["food_type_same_queue_context"]=[{**b,"filtered":bool(shape_flags(b["box"],extent))}
                                             for b in arms["food_type_control"]]
        for model,seq in arms.items():
            if model not in ALL_ARMS:
                continue
            for decision in DECISIONS:
                boxes=[b for b in seq if not b.get("filtered") and (decision=="before_veto"
                       or lookup[b["candidate_id"]][decision.removeprefix("after_")]["label"]=="food")]
                assigned=assign(known,boxes)
                tag={**base,"arm":model,"filter":decision}
                efforts.append({**tag,"budget_used":len(seq),"retained":len(boxes),
                    "geometry_vetoed":sum(b.get("filtered",False) for b in seq),
                    "matched_unknown":sum(max((overlap(b["box"],u["box"])[0] for b in boxes),default=0)>=.50 for u in unknown)})
                for t in known:
                    b=assigned[t["id"]]
                    review=lookup[b["candidate_id"]]["support"]["label"] if b else None
                    targets.append({**tag,"target":t["id"],"state":t["state"],"matched":b is not None,
                                    "correct_support":review==t["state"],"selected":b,"support":review})
                for d in a["distractors"]:
                    candidates=[b for b in boxes if overlap(d["box"],b["box"])[0]>=.50]
                    distractors.append({**tag,"region":d["id"],"kind":d["kind"],"hit":bool(candidates),
                                        "matches":[{"proposal":b,"full":lookup[b["candidate_id"]]["full"]["label"],
                                                    "crop":lookup[b["candidate_id"]]["crop"]["label"]} for b in candidates]})
    return {"camera":batch,"targets":targets,"distractors":distractors,"effort":efforts,"pool_coverage":diagnostics,
            "prior_media_use":plan["prior_bvid_use"],"context_timings":[r["seconds"] for r in c["rows"]],
            "presence_latency_ms":{kind:[r[kind]["ms"] for r in rev["rows"]] for kind in ("full","crop","support")},
            "context_failures":[{k:r[k] for k in ("video","frame","parse_error")} for r in c["rows"] if "parse_error" in r],
            "sources_sha256":{name:sha(p) for name,p in files.items()}}


def reduce(parts):
    summary={}
    for camera in ("all","fixed","moving"):
        groups=[p for p in parts if camera in ("all",p["camera"])]
        summary[camera]={}
        for arm in ALL_ARMS:
            summary[camera][arm]={}
            for filt in DECISIONS:
                def rows(key):
                    return [r for p in groups for r in p[key] if (r["arm"],r["filter"])==(arm,filt)]
                t,d,e=map(rows,("targets","distractors","effort"))
                summary[camera][arm][filt]={"known":len(t),"matched":sum(r["matched"] for r in t),
                     "correct_support":sum(r["correct_support"] for r in t),
                     "held":sum(r["state"]=="held" for r in t),"held_matched":sum(r["state"]=="held" and r["matched"] for r in t),
                     "negative_n":len(d),"negative_hits":sum(r["hit"] for r in d),
                     "empty_n":sum(r["kind"]=="empty_container" for r in d),
                     "empty_hits":sum(r["kind"]=="empty_container" and r["hit"] for r in d),
                     "budget_used":sum(r["budget_used"] for r in e),"retained":sum(r["retained"] for r in e),
                     "geometry_vetoed":sum(r["geometry_vetoed"] for r in e)}
    return summary


def paired(parts):
    result=[]
    comparisons=(("interleave","before_veto","agreement","before_veto"),
                 ("agreement","before_veto","agreement_context","before_veto"),
                 ("agreement","before_veto","agreement","after_full"),
                 ("agreement","before_veto","agreement","after_crop"),
                 ("food_type_control","before_veto","food_type_context","before_veto"),
                 ("food_type_control","before_veto","food_type_same_queue_context","before_veto"),
                 ("food_type_control","before_veto","food_type_control","after_crop"))
    for key,group,value in (("targets","target","matched"),("distractors","region","hit")):
        for base,bfilter,test,tfilter in comparisons:
            lookup={(r[group],r["arm"],r["filter"]):r for p in parts for r in p[key]}
            for ident in sorted({r[group] for p in parts for r in p[key]}):
                a,b=lookup[ident,base,bfilter],lookup[ident,test,tfilter]
                if a[value]!=b[value]:
                    result.append({"camera":a["camera"],"video":a["video"],"frame":a["frame"],"type":key,"id":ident,
                                   "cohort":a.get("state",a.get("kind")),"comparison":[base,bfilter,test,tfilter],
                                   "before":a[value],"after":b[value]})
    return result


def score():
    parts=[score_batch(b) for b in ("fixed","moving")]
    assert set(parts[0]["prior_media_use"]).isdisjoint(parts[1]["prior_media_use"])
    data={"protocol_sha256":sha(PROTOCOL),"eligible_groups":reduce(parts),"paired_changes":paired(parts),
          "median_qwen_context_seconds":median(t for p in parts for t in p["context_timings"]),
          "median_model_call_ms":{kind:median(t for p in parts for t in p["presence_latency_ms"][kind])
                                  for kind in ("full","crop","support")},
          "sections":parts}
    if load_extra():
        supplementary=score_batch("fixed_extra")
        data["paired_vessel_supplement"]={"rows":supplementary,"summary":reduce([supplementary])["all"]}
    write(HERE/"ranking_transfer_scores.json",data)
    for arm,outcomes in data["eligible_groups"]["all"].items():
        print(arm,[(f,r["matched"],r["known"],r["held_matched"],r["held"],
                    r["negative_hits"],r["negative_n"],r["correct_support"]) for f,r in outcomes.items()],flush=True)
    print("context seconds",data["median_qwen_context_seconds"],"VLM milliseconds",data["median_model_call_ms"])


def load_extra():
    from pilot_data import artifacts
    review=artifacts("fixed_extra")["review"]
    return review.is_file() and read(review)["stage"]=="complete"


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("enqueue","score"))
    cli.add_argument("--batch",choices=("fixed","moving","fixed_extra"))
    args=cli.parse_args()
    if args.phase=="enqueue":
        enqueue(args.batch)
    else:
        score()
