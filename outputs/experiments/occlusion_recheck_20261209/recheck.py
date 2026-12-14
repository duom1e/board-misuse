"""Prepare and score a causal equal-budget recheck experiment."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import math
import sys

import cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACK = HERE.parent / "occlusion_foodtrack_20261209"
TRANS = HERE.parent / "occlusion_transition_20261209"
sys.path.insert(0, str(TRANS))
from run_transition import KNOWN, overlap, read, sha, write

PROTOCOL = HERE / "protocol.json"
MANIFEST = HERE / "recheck_manifest.json"
INFERENCE = HERE / "recheck_predictions.json"
SCORES = HERE / "recheck_scores.json"
ARMS = ("periodic", "triggered")


def select_grid(rows, count, minimum):
    """Both arms consume exactly one slot per bin. Trigger only sees past and present."""
    bins = [[g for g in rows[i*len(rows)//count:(i+1)*len(rows)//count]] for i in range(count)]
    assert all(bins)
    periodic, triggered = [], []
    for options in bins:
        base = options[len(options)//2]
        periodic.append({"frame": base["frame"], "reason": "midpoint"})
        fired = next((p for p in options if p["activity"]["reliable"] and p["activity"]["score"] >= minimum
                      and not p["activity"]["possible_cut"]), None)
        picked = fired if fired is not None else options[-1]
        triggered.append({"frame": picked["frame"], "reason": "motion" if fired is not None else "deadline"})
    return {"periodic": periodic, "triggered": triggered,
            "bounds": [[b[0]["frame"], b[-1]["frame"]] for b in bins]}


def seek(cap, f, size):
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, image = cap.read()
    assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == f+1 and list(image.shape[1::-1]) == size, f
    return image


def prepare():
    from activity import frame_activity
    cfg = read(PROTOCOL)
    assert cfg["trigger"]["require_reliable"] and cfg["trigger"]["use_possible_cut_to_reset"]
    source_file = TRACK / "tracking_inputs.json"
    data = read(source_file)
    sources = data["sources"]
    episodes = {e["id"]:e for e in data["episodes"]}
    windows, query_frames = [], {}
    cached = {}
    for camera in ("fixed","moving"):
        p = TRANS / f"{camera}_inference.json"
        old_inputs = TRANS / f"{camera}_input.json"
        references = read(old_inputs)["inputs"]
        block = read(p)
        assert block["stage"] == "complete" and block["manifest_sha256"] == sha(old_inputs)
        for row in block["boxes"]:
            reference = references[row["video"]][str(row["frame"])]
            cached[row["video"],row["frame"]] = {"frame":row["frame"], "video":row["video"], "source":p.name,
                     "seconds":row["seconds"], "raw":row["raw"], "boxes":row.get("boxes"),
                     "parse_error":row.get("parse_error"), "jpeg_sha256":reference["sha256"]}
    block = read(TRACK / "extra_box_predictions.json")
    assert block["stage"] == "complete" and block["input_sha256"] == sha(source_file)
    older_queries = {(q["video"],q["frame"]):q for q in data["queries"]}
    for row in block["rows"]:
        key = row["video"],row["frame"]
        cached[key] = {**row, "source":"extra_box_predictions.json", "jpeg_sha256":older_queries[key]["sha256"]}
    hashes = {}
    for w in cfg["windows"]:
        e = episodes[w["episode"]]
        video = e["source_id"]
        source = sources[video]
        file = ROOT / source["project_relative_path"]
        if file not in hashes:
            hashes[file] = sha(file)
        assert hashes[file] == source["source_sha256"]
        cap = cv2.VideoCapture(str(file))
        size, fps = source["native_wh"], source["fps"]
        assert cap.isOpened() and abs(fps-cap.get(cv2.CAP_PROP_FPS)) < .01
        stride = round(fps*cfg["stride_seconds"])
        grid = sorted(set(range(w["start"],w["end"]+1,stride)) | {w["end"]})
        controls = [r for r in e["controls"] if w["start"] <= r["frame"] <= w["end"]]
        anchors = [r for r in e["anchors"] if w["start"] <= r["frame"] <= w["end"]]
        assert anchors
        try:
            for anchor in [*anchors,*controls]:
                verify = seek(cap,anchor["frame"],size)
                assert hashlib.sha256(verify.tobytes()).hexdigest() == anchor["decoded_bgr_sha256"]
            previous, images, series = None, {}, []
            for f in grid:
                image = seek(cap,f,size)
                if previous is None:
                    prior = {"score":0.,"possible_cut":False,"reliable":False,"reason":"first_sample"}
                else:
                    prior = frame_activity(previous,image)
                assert math.isfinite(prior["score"])
                series.append({"frame":f, "activity":prior})
                images[f] = image
                previous = image
            schedules = select_grid(series, w["queries"], cfg["trigger"]["min_score"])
            for arm in ARMS:
                for item in schedules[arm]:
                    f = item["frame"]
                    key = video, f
                    if key in query_frames:
                        continue
                    name = HERE / "queries" / video / f"{f}.jpg"
                    name.parent.mkdir(parents=True, exist_ok=True)
                    bgr = images[f]
                    Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).save(name, quality=96,subsampling=0)
                    query_frames[key] = {"video":video, "frame":f, "image":name.relative_to(HERE).as_posix(),
                                         "jpeg_sha256":sha(name), "bgr_sha256":hashlib.sha256(bgr.tobytes()).hexdigest()}
                    if key in cached:
                        assert query_frames[key]["jpeg_sha256"] == cached[key]["jpeg_sha256"], key
        finally:
            cap.release()
        windows.append({**w, "video":video, "camera":source["camera"], "cohort":e["cohort"], "fps":fps,
                        "anchors":anchors,"controls":controls,"grid":series,"schedules":schedules})
        print(w["id"], {a:[(r["frame"],r["reason"]) for r in schedules[a]] for a in ARMS}, flush=True)
    write(MANIFEST, {"protocol_sha256":sha(PROTOCOL), "prior_truth_sha256":sha(source_file),
                     "activity_sha256":sha(HERE / "activity.py"), "windows":windows,
                     "queries":[{**q, "cached":cached.get(k)} for k,q in sorted(query_frames.items())]})
    print("Shared model inputs",len(query_frames),"cached",sum(k in cached for k in query_frames))


def jobs(window, arm, models, latency):
    records = []
    finish = window["start"] / window["fps"]
    for scheduled in window["schedules"][arm]:
        f = scheduled["frame"]
        out = models[window["video"],f]
        capture = f/window["fps"]
        if latency == "offline":
            completed = capture
        elif latency == "serial":
            finish = max(finish,capture) + out["seconds"]
            completed = finish
        else:
            completed = capture + latency
        records.append({**scheduled,"completed":completed,"seconds":out["seconds"],"boxes":out.get("boxes")})
    return records


def active_query(records, at, fps, cut_frames, age_limit):
    timestamps = [x for x in records if x["frame"] <= at and x["completed"] <= at/fps]
    if not timestamps:
        return None,"no_answer_yet"
    latest = max(timestamps,key=lambda x:x["frame"])
    if (at-latest["frame"])/fps > age_limit + 1e-9:
        return None,"expired"
    if any(latest["frame"] < c <= at for c in cut_frames):
        return None,"cut_reset"
    return latest, "usable" if latest["boxes"] is not None else "parse_failure"


def row_for(window, arm, mode, kind, ref, record, status):
    actual = ref.get("state")
    baseline_boxes = [] if record is None or record.get("boxes") is None else record["boxes"]["food"]
    diagnostic = ref.get("food_box") if kind == "anchor" else ref.get("control_seed",{}).get("food_box")
    ranked = [(overlap(b,diagnostic)[0],b) for b in baseline_boxes] if diagnostic else []
    iou, best = max(ranked,key=lambda item:item[0],default=(0.,None))
    return {"window":window["id"], "video":window["video"], "camera":window["camera"],"cohort":window["cohort"],
            "arm":arm,"mode":mode,"kind":kind,"frame":ref["frame"],"state":actual,"control":ref.get("kind"),
            "query_frame":record["frame"] if record else None, "query_status":status, "food_boxes":len(baseline_boxes),
            "match_iou":iou if diagnostic else None,"matched":iou >= .5 if kind == "anchor" and diagnostic else None,
            "spatial_residual":iou >= .5 if kind == "control" and diagnostic else None,
            "selected_food_box":best if iou >= .5 else None}


def summary(rows, mode, arm, cohort):
    use = [r for r in rows if r["mode"]==mode and r["arm"]==arm and (cohort=="all" or cohort in (r["camera"],r["cohort"]))]
    known = [r for r in use if r["kind"]=="anchor" and r["state"] in KNOWN]
    neg = [r for r in use if r["kind"]=="control" and r["control"] != "occluded_unknown"]
    return {"n":len(known),"matched":sum(r["matched"] is True for r in known),
            "per_state":{s:{"n":sum(r["state"]==s for r in known),
                           "matched":sum(r["state"]==s and r["matched"] is True for r in known)} for s in sorted(KNOWN)},
            "misses":dict(Counter(r["query_status"] if r["query_status"]!="usable"
                                  else ("no_food_boxes" if not r["food_boxes"] else "no_matching_food_proposal")
                                  for r in known if r["matched"] is not True)),
            "negatives":len(neg), "negative_with_proposals":sum(r["food_boxes"]>0 for r in neg),
            "negatives_with_prior_identity_region":sum(r["spatial_residual"] is not None for r in neg),
            "negative_spatial_residuals":sum(r["spatial_residual"] is True for r in neg)}


def score():
    m, predictions, cfg = read(MANIFEST), read(INFERENCE), read(PROTOCOL)
    assert m["protocol_sha256"] == sha(PROTOCOL) and predictions["manifest_sha256"] == sha(MANIFEST)
    assert m["activity_sha256"] == sha(HERE/"activity.py")
    assert predictions["stage"] == "complete"
    models = {(r["video"],r["frame"]):r for r in predictions["rows"]}
    assert len(models)==len(predictions["rows"]) and set(models)=={(q["video"],q["frame"]) for q in m["queries"]}
    rows, job_audit = [], []
    max_age = cfg["max_box_age_seconds"]
    modes = {"offline":("offline",True,max_age),"no_cut_reset":("offline",False,max_age),
             "serial_gpu":("serial",True,max_age),"same_delay_250ms":(.25,True,max_age),
             "sensitivity_age_050":("offline",True,.5),"sensitivity_age_100":("offline",True,1.)}
    for w in m["windows"]:
        for arm in ARMS:
            for mode, (latency, cut_enabled, max_age_seconds) in modes.items():
                pending = jobs(w,arm,models,latency)
                cut = [v["frame"] for v in w["grid"] if cut_enabled and v["activity"]["possible_cut"]]
                statuses = [active_query(pending,p["frame"],w["fps"],cut,max_age_seconds)[1] for p in w["grid"]]
                job_audit.append({"window":w["id"],"arm":arm,"mode":mode, "calls":len(pending),
                    "completed_in_window":sum(q["completed"] <= w["end"]/w["fps"] for q in pending),
                    "sampling_grid_answer_status":dict(Counter(statuses)),
                    "queued_calls":[{"frame":q["frame"],"elapsed_s":q["seconds"],
                                     "source_to_completion_s":q["completed"]-q["frame"]/w["fps"]} for q in pending]})
                for kind, data in (("anchor",w["anchors"]),("control",w["controls"])):
                    for ref in data:
                        rec, reason = active_query(pending,ref["frame"],w["fps"],cut,max_age_seconds)
                        rows.append(row_for(w,arm,mode,kind,ref,rec,reason))
    stats = {mode:{c:{a:summary(rows,mode,a,c) for a in ARMS}
                   for c in ("all","fixed","moving","development","different_source")} for mode in modes}
    negative_records = [{"window":w["id"], "camera":w["camera"], "frame":c["frame"],
                         "kind":c["kind"], "same_shot":c.get("same_shot")} for w in m["windows"] for c in w["controls"]]
    paired = {}
    for mode in modes:
        eligible = [r for r in rows if r["mode"]==mode and r["kind"]=="anchor" and r["state"] in KNOWN]
        arms = {a:{(r["window"],r["frame"]):r for r in eligible if r["arm"]==a} for a in ARMS}
        paired[mode] = [{"window":w,"frame":f,"camera":p["camera"],"truth":p["state"],
                         "periodic":p["matched"],"triggered":arms["triggered"][w,f]["matched"]}
                        for (w,f),p in arms["periodic"].items()]
    write(SCORES,{"manifest_sha256":sha(MANIFEST),"inference_sha256":sha(INFERENCE),"summary":stats,
                  "per_anchor":rows,"job_audit":job_audit,"paired_anchors":paired, "controls":negative_records})
    for m, results in stats.items():
        print(m,results["all"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare","score"))
    args=parser.parse_args()
    (prepare if args.phase=="prepare" else score)()


if __name__ == "__main__":
    main()
