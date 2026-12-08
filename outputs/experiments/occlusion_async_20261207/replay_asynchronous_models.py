"""Replay asynchronous YOLO/Qwen observations without looking ahead."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
EXIT=HERE.parent/"occlusion_exit_20261206"
ONLINE=HERE.parent/"occlusion_online_20261207"

CASES = {"mobile_pan":"green_pan","mobile_hard_cut":"wood_hold_cut",
         "mobile_pan_return":"fish_return_review","mobile_white_return":"white_return"}
NEGATIVE = {"out_of_view","absent_after_cut","absent_after_dissolve"}
POLICIES = ("yolo","arrival_override","expire_by_capture","expire_and_scene","yolo_plus_qwen_review")


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def dims(box):
    return max(0,box[2]-box[0]),max(0,box[3]-box[1])


def iou(a,b):
    aw,ah=dims(a)
    bw,bh=dims(b)
    iw,ih=dims([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    union=aw*ah+bw*bh-iw*ih
    return iw*ih/union if union else 0


def usable(box,w,h,cfg):
    x,y=dims(box)
    return (0 < x*y < w*h*cfg["area_ratio_limit_exclusive"]
            and min(x,y) < min(w,h)*cfg["short_side_ratio_limit_exclusive"])


def qwen_sources(archived,base2,base4):
    source={}
    for name,docs in (("4b_full",archived),("2b_compact",[base2]),("4b_compact",[base4])):
        rows={}
        for doc in docs:
            assert doc["stage"]=="complete"
            for r in doc["rows"]:
                if name!="4b_full" and r["mode"]!="compact":
                    continue
                case=r["case"]
                row = dict(frame=r["frame"], seconds=r["elapsed_s"], failed="parse_error" in r,
                    boxes=r.get("boards",r.get("pixel_boxes",{}).get("boards",[])))
                rows.setdefault(case, {})[r["frame"]]=row
        source[name]=rows
    return source


def scene_flags(native):
    return {
        "mobile_pan": [r["frame"] for r in native["cases"]["green_pan"] if r["cut_candidate"]],
        "mobile_hard_cut": [r["frame"] for r in native["cases"]["wood_hold_cut"] if r["cut_candidate"]],
        "mobile_pan_return": [],"mobile_white_return": [],
    }


def sizes_by_model(rows):
    return {row["frame"]:row for row in rows}


def queue(requests, w,h,cfg, samples, fps,flags):
    work=[]
    available_at=-1
    scheduled=sorted(set(samples).intersection(requests))
    skipped=[]
    for frame in scheduled:
        capture=frame/fps
        if capture < available_at:
            skipped.append(frame)
            continue
        response=requests[frame]
        available_at=capture+response["seconds"]
        boxes=[box for box in response["boxes"] if usable(box,w,h,cfg)]
        # Explicitly distinguish empty responses from failed and unusable-box responses.
        status=("failed_parse" if response["failed"] else "box" if boxes else
                "unusable_geometry" if response["boxes"] else "explicit_empty")
        work.append(dict(frame=frame,capture=capture,available_at=available_at,
                         elapsed=response["seconds"],state=status,boxes=boxes,
                         observed_shot=sum(f<=frame for f in flags)))
    return work,skipped


def playback(case,yolo,docs,flags,cfg,policy):
    w,h,fps=case["width"],case["height"],case["fps"]
    outputs=[]
    active=None
    now_processed=0
    for label in case["labels"]:
        f=label["frame"]
        timestamp=f/fps
        shot=sum(c<=f for c in flags)
        while now_processed<len(docs) and docs[now_processed]["available_at"]<=timestamp:
            active=docs[now_processed]
            now_processed+=1
        boxes=[r["xyxy"] for r in yolo[f]["boxes"] if r["score"]>=cfg["yolo_conf"]
               and usable(r["xyxy"],w,h,cfg)]
        out=boxes
        reasons=[]
        qstate=None
        if active:
            qstate=active["state"]
            if qstate in ("failed_parse","unusable_geometry"):
                reasons.append(qstate)
            if timestamp-active["capture"]>cfg["qwen_newness_s"]+1e-9:
                reasons.append("capture_too_old")
            if shot!=active["observed_shot"]:
                reasons.append("shot_changed")
            if not boxes or not any(iou(b,qb)>=cfg["min_box_iou_for_support"] for b in boxes for qb in active["boxes"]):
                reasons.append("no_current_box_overlap")
        used=False
        reviewed=False
        if active and qstate in ("explicit_empty","box"):
            if policy=="arrival_override":
                used=timestamp-active["available_at"]<=cfg["naive_latest_response_retention_s"]+1e-9
            if policy in ("expire_by_capture","expire_and_scene"):
                used="capture_too_old" not in reasons and (policy!="expire_and_scene" or "shot_changed" not in reasons)
            if policy=="yolo_plus_qwen_review":
                reviewed=qstate=="box" and all(r not in reasons for r in ("capture_too_old","shot_changed","no_current_box_overlap"))
        if used:
            out=active["boxes"]
        ref=label.get("visible_bounding_box_xyxy")
        outputs.append(dict(frame=f,state=label["state"],boxes=out,current_yolo_boxes=boxes,
           max_iou=max((iou(b,ref) for b in out),default=0) if ref is not None else None,
           last_qwen_frame=active["frame"] if active else None,qwen_response=qstate,
           qwen_used_for_current=used, qwen_current_review=reviewed, guard_reasons=reasons))
    return outputs


def stats(seq,case,cfg,base,work):
    present=[r for r in seq if r["state"]=="present"]
    negative=[r for r in seq if r["state"] in NEGATIVE]
    geometry=[r for r in present if r["max_iou"] is not None]
    previous={r["frame"]:r for r in base}
    received=seq[-1]["frame"]/case["fps"]
    reentry=case["boundary"].get("first_certain_reentry")
    post=[r for r in geometry if r["frame"]>=reentry] if reentry is not None else []
    ok=lambda r: r["max_iou"] is not None and r["max_iou"]>=cfg["localization_iou"]
    return dict(present_n=len(present),reported=sum(bool(r["boxes"]) for r in present),
       geometry_n=len(geometry),localized=sum(ok(r) for r in geometry),
       absence_n=len(negative),false_positive_frames=[r["frame"] for r in negative if r["boxes"]],
       newly_lost_yolo_hits=[r["frame"] for r in geometry if ok(previous[r["frame"]]) and not ok(r)],
       regained_vs_yolo_hits=[r["frame"] for r in geometry if not ok(previous[r["frame"]]) and ok(r)],
       revised_frames=[r["frame"] for r in seq if r["qwen_used_for_current"]],
       reviewed_frames=[r["frame"] for r in seq if r["qwen_current_review"]],
       revised_cross_cut=[r["frame"] for r in seq if r["qwen_used_for_current"] and "shot_changed" in r["guard_reasons"]],
       in_clip_arrivals=sum(j["available_at"]<=received for j in work),
       reentry_geometry_n=len(post),reentry_localized_mask=[r["frame"] for r in post if ok(r)],
       first_reentry_match_lag_s=next(((r["frame"]-reentry)/case["fps"] for r in post if ok(r)),None))


def review_at_capture(labels, jobs, cfg):
    rows={row["frame"]:row for row in labels["labels"]}
    audit=[]
    for job in jobs:
        source=rows[job["frame"]]
        ref=source.get("visible_bounding_box_xyxy")
        situation=source["state"]
        overlap=max((iou(box, ref) for box in job["boxes"]), default=0) if ref else None
        audit.append({"capture_frame":job["frame"], "source_state":situation,
            "available_at":job["available_at"], "answer_type":job["state"], "source_best_iou":overlap,
            "positive_geometry_verified_for_this_probe":situation=="present" and overlap is not None and overlap>=cfg["localization_iou"]})
    return audit


def main():
    files={k:f for k,f in {
        "protocol":HERE/"protocol.json","yolo":HERE/"timed_yolo.json",
        "annotations":EXIT/"annotations/exit_windows_labels.json",
        "white":EXIT/"annotations/white_reentry_labels.json",
        "transfer_cut":ONLINE/"transfer/native_cuts_transfer.json",
        "native_cut":EXIT/"native_cut_evidence.json","small_qwen":ONLINE/"qwen_2b_comparison.json",
        "compact4":ONLINE/"qwen_4b_comparison.json","full_qwen":EXIT/"qwen_exit_predictions.json",
        "full_supplement":EXIT/"supplement_qwen_predictions.json","full_white":EXIT/"white_return_qwen.json",
     }.items()}
    d={k:read(v) for k,v in files.items()}
    cfg=d["protocol"]
    sources=qwen_sources([d["full_qwen"],d["full_supplement"],d["full_white"]],d["small_qwen"],d["compact4"])
    labels={s["id"]:s for s in d["annotations"]["cases"]+d["white"]["cases"]}
    for key,value in d["yolo"]["source_annotation_sha256"].items():
        assert any(p.name==key and sha(p)==value for p in files.values()),key
    flags=scene_flags(d["native_cut"])
    for case, item in d["transfer_cut"]["results"].items():
        assert not item["flags"],case
    cases={}
    for key,qwen_name in CASES.items():
        lab=labels[key]
        yolo=sizes_by_model(d["yolo"]["cases"][key])
        before=playback(lab,yolo,[],flags[key],cfg,"yolo")
        per={}
        available=set(l["frame"] for l in lab["labels"])
        # Matching request frames across configurations, not optimized per model.
        common=set.intersection(available,*(set(v[qwen_name]) for v in sources.values()))
        for runtime, rows in sources.items():
            work,skipped=queue(rows[qwen_name],lab["width"],lab["height"],cfg,common,lab["fps"],flags[key])
            policies={}
            for mode in POLICIES:
                seq=playback(lab,yolo,work,flags[key],cfg,mode)
                policies[mode]={"metrics":stats(seq,lab,cfg,before,work),"sampled_trace":seq}
            per[runtime]=dict(available_to_schedule=sorted(common),skipped_while_busy=skipped,
                              completed_or_inflight=work,as_captured_review=review_at_capture(lab,work,cfg),policies=policies)
        cases[key]={"cut_candidate_frames":flags[key],"replay":per}
    aggregated={}
    for runtime in sources:
        totals={}
        for mode in POLICIES:
            combined=[c["replay"][runtime]["policies"][mode]["metrics"] for c in cases.values()]
            totals[mode]={key:sum(m[key] for m in combined) for key in ("geometry_n","localized","absence_n","present_n","reported")}
            totals[mode].update({key:sum(len(m[key]) for m in combined) for key in ("false_positive_frames",
                "newly_lost_yolo_hits","regained_vs_yolo_hits","revised_frames","reviewed_frames")})
        archive=[a for c in cases.values() for a in c["replay"][runtime]["as_captured_review"]]
        aggregated[runtime]={"stream":totals,"historical_archive":{"started":len(archive),
             "found_source_geometry":sum(c["positive_geometry_verified_for_this_probe"] for c in archive),
             "negative_sources_with_box":sum(c["source_state"] in NEGATIVE and c["answer_type"]=="box" for c in archive)}}
    milliseconds=sorted(r["elapsed_ms"] for s in d["yolo"]["cases"].values() for r in s)
    wall={"n":len(milliseconds),"median_ms":median(milliseconds),
          "p90_ms_nearest_rank":milliseconds[(9*len(milliseconds)+9)//10-1],
          "within_200ms":sum(x<=200 for x in milliseconds)}
    out={"source_sha256":{k:sha(p) for k,p in files.items()},"yolo_latency":wall,"aggregate":aggregated,"cases":cases}
    (HERE/"asynchronous_replay.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(wall)
    for k,case in cases.items():
        for m,res in case["replay"].items():
            columns={key:(d["metrics"]["localized"],len(d["metrics"]["false_positive_frames"]),
                 len(d["metrics"]["revised_frames"]),len(d["metrics"]["reviewed_frames"]))
                     for key,d in res["policies"].items()}
            print(k,m,"requests",len(res["completed_or_inflight"]),columns)


if __name__=="__main__":
    main()
