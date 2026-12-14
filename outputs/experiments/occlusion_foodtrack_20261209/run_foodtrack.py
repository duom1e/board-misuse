"""Replay causal short-time box propagation and keep per-anchor provenance."""
from collections import Counter
import argparse
import hashlib
from pathlib import Path
import sys

import cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / "occlusion_transition_20261209"
sys.path.insert(0, str(PREVIOUS))
from run_transition import KNOWN, matched_proposals, overlap, read, sha, verify_box, write

PROTOCOL = HERE / "protocol.json"
PREPARED = HERE / "tracking_inputs.json"
EXTRA = HERE / "extra_box_predictions.json"
SCORES = HERE / "tracking_scores.json"
ARMS = ("qwen_anchor", "hold_075", "flow_075", "hold_200", "flow_200")
PROBE = ("probe_hold_075", "probe_flow_075", "probe_hold_200", "probe_flow_200")
DIAG = ("manual_hold_075", "manual_flow_075", "manual_hold_200", "manual_flow_200")


def episode_inputs(fresh_paths, observation_paths):
    sources, episodes, predictions, references = {}, {}, {}, {}
    for camera in ("fixed", "moving"):
        truth_file = PREVIOUS / f"{camera}_truth.json"
        manifest_file = PREVIOUS / f"{camera}_input.json"
        pred_file = PREVIOUS / f"{camera}_inference.json"
        truth, manifest, pred = [read(p) for p in (truth_file, manifest_file, pred_file)]
        assert manifest["truth_sha256"] == sha(truth_file)
        assert pred["manifest_sha256"] == sha(manifest_file) and pred["stage"] == "complete"
        sources.update(truth["sources"])
        episodes.update({e["id"]: {**e, "cohort": "development"} for e in truth["episodes"]})
        predictions.update({(p["video"], p["frame"]): p.get("boxes") for p in pred["boxes"]})
        references.update({str(p.relative_to(HERE.parent)): sha(p) for p in (truth_file, manifest_file, pred_file)})
    for file in fresh_paths:
        truth = read(file)
        assert set(truth["sources"]).isdisjoint(sources)
        sources.update(truth["sources"])
        for e in truth["episodes"]:
            assert e["id"] not in episodes
            episodes[e["id"]] = {**e, "cohort": "different_source"}
        references[file.resolve().relative_to(HERE).as_posix()] = sha(file)
    additions = {"controls": [], "seeds": []}
    for file in observation_paths:
        part = read(file)
        for category in additions:
            additions[category].extend(part.get(category, []))
        references[file.resolve().relative_to(HERE).as_posix()] = sha(file)
    for category, rows in additions.items():
        for r in rows:
            e = episodes[r["episode"]]
            anchors = e.setdefault(category, [])
            assert all(a["frame"] != r["frame"] for a in anchors), (category, e["id"], r["frame"])
            anchors.append(r)
    return sources, episodes, predictions, references


def check_frames(sources, episodes, visit):
    checked = {}
    for e in episodes.values():
        video = e["source_id"]
        s = sources[video]
        path = ROOT / s["project_relative_path"]
        if path not in checked:
            checked[path] = sha(path)
        assert checked[path] == s["source_sha256"]
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened()
        assert abs(cap.get(cv2.CAP_PROP_FPS) - s["fps"]) < .01
        try:
            visit(e, s, cap)
        finally:
            cap.release()


def at_frame(cap, f, size, digest=None):
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == f + 1 and list(img.shape[1::-1]) == size, f
    if digest:
        assert hashlib.sha256(img.tobytes()).hexdigest() == digest, f
    return img


def prepare(fresh, observations):
    sources, episodes, predictions, refs = episode_inputs(fresh, observations)
    extra = {}
    for e in episodes.values():
        indexes = [a["frame"] for a in e["anchors"]]
        assert indexes == sorted(set(indexes))
        assert len(indexes) >= 2
        assert e["same_shot_start_frame"] <= indexes[0]
        e["seeds"] = sorted(e.get("seeds", []), key=lambda a: a["frame"])
        e["controls"] = sorted(e.get("controls", []), key=lambda a: a["frame"])
        items = [*e["anchors"], *e["seeds"], *e["controls"]]
        assert len(items) == len({r["frame"] for r in items}), e["id"]
        assert all(e["same_shot_start_frame"] <= a["frame"] for a in items)
        assert all(a["kind"] in {"merged_or_unidentifiable", "out_of_view_or_removed", "occluded_unknown"}
                   for a in e["controls"])
        assert all(a.get("food_box") or a["state"] == "unknown" for a in e["anchors"])
        assert all(a.get("food_box") for a in e["seeds"])

    def visit(e, s, cap):
        video = e["source_id"]
        directory = HERE / "inputs" / video
        directory.mkdir(parents=True, exist_ok=True)
        for r in sorted([*e["anchors"], *e["seeds"], *e["controls"]], key=lambda a: a["frame"]):
            f = r["frame"]
            img = at_frame(cap, f, s["native_wh"], r["decoded_bgr_sha256"])
            if r.get("food_box"):
                assert verify_box(r["food_box"], *s["native_wh"]), (video, f)
            image = directory / f"{f}.jpg"
            Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(image, quality=96, subsampling=0)
            r["image"] = image.relative_to(HERE).as_posix()
            r["image_sha256"] = sha(image)
            if (video, f) not in predictions and ("state" in r or r in e["seeds"]):
                extra[video, f] = {"video": video, "frame": f, "image": r["image"], "sha256": r["image_sha256"]}

    check_frames(sources, episodes, visit)
    write(PREPARED, {"protocol_sha256": sha(PROTOCOL), "sources": sources, "episodes": list(episodes.values()),
                     "references": refs, "queries": [v for _, v in sorted(extra.items())],
                     "reused_boxes": [{"video": v, "frame": f, "boxes": b} for (v, f), b in sorted(predictions.items())]})
    print("Prepared", len(episodes), "episodes and", len(extra), "new box queries", flush=True)


def propagation(cap, start, frame, size, box):
    from food_flow import advance, initialize

    initial = at_frame(cap, start, size)
    state = initialize(initial, box)
    if state is None:
        return None, {"reason": "seed_not_trackable", "last_frame": start}
    steps, info = 0, {}
    for f in range(start + 1, frame + 1):
        ok, image = cap.read()
        assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == f + 1
        state, info = advance(state, image)
        if state is None:
            return None, {"reason": info.get("reason", "rejected"), "last_frame": f - 1,
                          "last_motion": info, "steps_completed": steps}
        steps += 1
    return list(state.box), {"reason": "propagated", "last_frame": frame, "steps_completed": steps, "last_motion": info}


def run():
    plan = read(PREPARED)
    assert plan["protocol_sha256"] == sha(PROTOCOL)
    cache = {(r["video"], r["frame"]): r["boxes"] for r in plan["reused_boxes"]}
    extra_file = None
    if plan["queries"]:
        extra_file = sha(EXTRA)
        extra = read(EXTRA)
        assert extra["input_sha256"] == sha(PREPARED) and extra["stage"] == "complete"
        additional = {(r["video"], r["frame"]): r.get("boxes") for r in extra["rows"]}
        assert len(additional) == len(extra["rows"]) and set(additional) == {(r["video"], r["frame"]) for r in plan["queries"]}
        assert not (set(cache) & set(additional))
        cache.update(additional)

    episodes = {r["id"]: r for r in plan["episodes"]}
    models = {"episodes":[{**e, "anchors": [*e["anchors"], *e["seeds"]]} for e in episodes.values()]}
    seeds = matched_proposals(models, cache)
    rows, intermediate = [], []

    def visit(e, source, cap):
        eid = e["id"]
        w, h = source["native_wh"]
        fps = source["fps"]
        scored = list(e["anchors"])
        manual_seed = {a["frame"]: a["food_box"] for a in [*scored, *e["seeds"]]
                       if a.get("food_box") and a.get("state", "board") in KNOWN}
        model_seed = {a["frame"]: seeds[(eid, a["frame"])]["box"] for a in scored
                      if (eid, a["frame"]) in seeds}
        probe_seed = {**model_seed,
                      **{a["frame"]: seeds[(eid, a["frame"])]["box"] for a in e["seeds"]
                         if (eid, a["frame"]) in seeds}}
        for q in e["seeds"]:
            intermediate.append({"episode": eid, "frame": q["frame"], "seed_match": seeds.get((eid, q["frame"]))})

        for q in sorted([*scored, *e["controls"]], key=lambda r: r["frame"]):
            frame = q["frame"]
            control = q.get("kind")
            known = q.get("state")
            ref = q.get("food_box")
            result = {arm: None for arm in (*ARMS, *PROBE, *DIAG)}
            reused = {}
            messages = {}
            current = model_seed.get(frame) if not control else None
            if current is not None:
                for arm in (*ARMS, *PROBE):
                    result[arm] = current
                    messages[arm] = {"reason": "matched_current_box", "seed_frame": frame}
            for seed_type, available, names in (("model", model_seed, ARMS[1:]), ("probe", probe_seed, PROBE),
                                                ("manual", manual_seed, DIAG)):
                if seed_type != "manual" and current is not None:
                    continue
                prev = max((f for f in available if f < frame), default=None)
                age = (frame-prev)/fps if prev is not None else None
                box, details = None, None
                if age is not None and age <= 2.0:
                    cache_key = prev, tuple(available[prev])
                    if cache_key not in reused:
                        reused[cache_key] = propagation(cap, prev, frame, [w,h], available[prev])
                    box, details = reused[cache_key]
                for arm in names:
                    horizon = .75 if arm.endswith("075") else 2.
                    if age is None or age > horizon:
                        messages[arm] = {"reason": "no_earlier_seed" if age is None else "expired", "seed_frame": prev,
                                         "age_s": age}
                        continue
                    tracked = "flow" in arm
                    result[arm] = box if tracked else available[prev]
                    messages[arm] = {"seed_frame": prev, "age_s": age, **(details if tracked else {"reason":"reused_coordinates"})}
            rows.append({"episode": eid, "video": e["source_id"], "camera": source["camera"], "cohort": e["cohort"],
                         "frame": frame, "state": known, "control": control, "same_shot_as_episode": q.get("same_shot"),
                         "food_box": ref, "decisions": {
                arm: {"box": value, "iou": overlap(value, ref)[0] if value is not None and ref is not None else None,
                      **messages.get(arm, {"reason": "no_matched_current_box"})} for arm, value in result.items()}})

    check_frames(plan["sources"], episodes, visit)
    result = {"input_sha256": sha(PREPARED), "protocol_sha256": sha(PROTOCOL), "extra_box_sha256": extra_file,
              "tracker_source_sha256": sha(HERE / "food_flow.py"), "opencv": cv2.__version__,
              "intermediate_seeds": intermediate, "rows": rows}
    result["summary"] = {cohort: {arm: summarize(rows, cohort, arm) for arm in (*ARMS, *PROBE, *DIAG)}
                         for cohort in ("development", "different_source")}
    write(SCORES, result)
    for cohort, stats in result["summary"].items():
        for arm, m in stats.items():
            print(cohort, arm, m, flush=True)


def summarize(rows, cohort, arm):
    rows = [r for r in rows if r["cohort"] == cohort]
    known = [r for r in rows if r["state"] in KNOWN]
    def outcome(r):
        d = r["decisions"][arm]
        return "missing" if d["box"] is None else ("hit" if d["iou"] >= .50 else "wrong_box")
    controls = [r for r in rows if r["control"] and r["control"] != "occluded_unknown"]
    unresolved = [r for r in rows if r["control"] == "occluded_unknown" or r["state"] == "unknown"]
    missing_baseline = [r for r in known if r["decisions"]["qwen_anchor"]["box"] is None]
    return {"n":len(known), "states": {state: dict(Counter(outcome(r) for r in known if r["state"] == state))
                                      for state in sorted(KNOWN)},
            "total":dict(Counter(map(outcome, known))),
            "baseline_miss_reasons": dict(Counter(r["decisions"][arm]["reason"] for r in missing_baseline)),
            "stale_box":sum(bool(r["decisions"][arm]["box"]) for r in controls), "negative_controls":len(controls),
            "negative_with_live_seed":sum(r["decisions"][arm]["reason"] not in
                                          {"no_matched_current_box","no_earlier_seed","expired"} for r in controls),
            "unknown_output":sum(bool(r["decisions"][arm]["box"]) for r in unresolved), "unknown_n":len(unresolved)}


def stress(near_exit_paths):
    """Force selected, previously valid seeds for loss and detector-dropout diagnostics."""
    plan, scores = read(PREPARED), read(SCORES)
    assert scores["input_sha256"] == sha(PREPARED)
    local = {r["id"]: r for r in plan["episodes"]}
    matched = {(r["episode"],r["frame"]):r["decisions"]["qwen_anchor"]["box"] for r in scores["rows"]
               if r["decisions"]["qwen_anchor"]["box"] is not None and r["state"] in KNOWN}
    replacements = {}
    for p in near_exit_paths:
        for row in read(p)["seeds"]:
            r = local[row["episode"]]
            cutoff = row.get("control_frame")
            if cutoff is None:
                cutoff = min(c["frame"] for c in r["controls"] if c["frame"] > row["frame"])
            replacements[r["id"],cutoff] = row
    attempts = []

    def visit(e, source, cap):
        eid = e["id"]
        w,h = source["native_wh"]
        fps = source["fps"]
        for control in e["controls"]:
            now = control["frame"]
            seed = replacements.get((eid,now),control.get("control_seed"))
            if seed is None:
                continue
            past, box = seed["frame"], seed["food_box"]
            age = (now-past)/fps
            if age <= 0 or age > 2.:
                continue
            at_frame(cap, past, [w,h], seed["decoded_bgr_sha256"])
            at_frame(cap, now, [w,h], control["decoded_bgr_sha256"])
            tracked, detail = propagation(cap,past,now,[w,h],box)
            attempts.append({"kind":"manual_seed_control","episode":eid, "camera":source["camera"],"frame":now,
                "actual":control["kind"], "same_shot":control.get("same_shot"), "seed_frame":past,"age_s":age,
                "hold_box":box,"flow_box":tracked,"flow":detail})
        prior = []
        for anchor in e["anchors"]:
            now = anchor["frame"]
            k = eid, now
            if k not in matched:
                continue
            if prior:
                past = prior[-1]
                age = (now-past)/fps
                if age <= 2.:
                    box = matched[eid,past]
                    tracked, detail = propagation(cap,past,now,[w,h],box)
                    target = anchor["food_box"]
                    attempts.append({"kind":"simulated_dropped_detection","episode":eid,"camera":source["camera"],
                        "frame":now,"actual":anchor["state"],"seed_frame":past,"age_s":age,"hold_box":box,"flow_box":tracked,
                        "hold_iou":overlap(box,target)[0], "flow_iou":overlap(tracked,target)[0] if tracked else None,"flow":detail})
            prior.append(now)

    check_frames(plan["sources"], local, visit)
    write(HERE/"tracking_stress.json", {"scope": "Manual control seed and deliberately withheld real detections. These are diagnostic only.",
        "inputs_sha256": sha(PREPARED), "scores_sha256": sha(SCORES),
        "near_exit_sha256": {p.name:sha(p) for p in near_exit_paths},"rows":attempts})
    print("Tracking stress attempts:",len(attempts))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare","score","stress"))
    cli.add_argument("--fresh", nargs="*", type=Path, default=[])
    cli.add_argument("--observations", nargs="*", type=Path, default=[])
    args = cli.parse_args()
    if args.phase == "prepare":
        prepare(args.fresh, args.observations)
    elif args.phase == "score":
        run()
    else:
        stress(args.observations)


if __name__ == "__main__":
    main()
