"""Frozen box and visual support replay on preannotated same-shot food transitions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SUPPORT = HERE.parent / "occlusion_support_20261208"
PILOT = HERE.parent / "occlusion_localize_20261208"
sys.path.insert(0, str(SUPPORT))
from run_support import match, overlap, read, sha, write
from support_rules import local_support, locate, usable

PROTOCOL = HERE / "protocol.json"
KNOWN = {"held", "board", "container"}
METHODS = ("whole_geometry", "local_geometry", "semantic_current", "semantic_history")


def key(episode, anchor):
    return episode["source_id"], anchor["frame"]


def verify_box(box, width, height):
    return len(box) == 4 and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height


def paths(batch):
    return tuple(HERE / f"{batch}_{name}.json" for name in ("truth", "input", "inference"))


def freeze(part, batch):
    truth_path, manifest_path, _ = paths(batch)
    d = read(part)
    cfg = read(PROTOCOL)
    assert len(set(x["id"] for x in d["episodes"])) == len(d["episodes"])
    assert d["episodes"] and d["sources"]
    for item in d["sources"].values():
        assert item["camera"] == batch
    required = defaultdict(set)
    checks = {}
    shot_ranges = {}
    for episode in d["episodes"]:
        video = episode["source_id"]
        s = d["sources"][video]
        width, height = s["native_wh"]
        frames = [r["frame"] for r in episode["anchors"]]
        assert frames == sorted(set(frames)) and len(frames) >= 2
        assert episode["identity"].strip()
        for a in episode["anchors"]:
            assert a["state"] in KNOWN | {"unknown"}
            assert a["food_box"] is not None or a["state"] == "unknown"
            assert a["food_box"] is None or verify_box(a["food_box"], width, height)
            assert a["observation"].strip()
            at = a["frame"]
            known_min = a.get("history_same_shot_min_frame", episode.get("same_shot_start_frame"))
            assert type(known_min) is int and 0 <= known_min <= at, (episode["id"], at, known_min)
            history = sorted({at-round(s["fps"] * lag) for lag in cfg["semantic"]["history_lags_seconds"]
                              if known_min <= at-round(s["fps"] * lag) < at})
            shot_ranges[episode["id"], at] = history
            required[video].update([*history, at])
            expected = a["decoded_bgr_sha256"]
            assert (video, at) not in checks or checks[video, at] == expected
            checks[video, at] = expected

    docs = {}
    for video, indexes in sorted(required.items()):
        s = d["sources"][video]
        path = ROOT / s["project_relative_path"]
        assert sha(path) == s["source_sha256"], video
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened()
        directory = HERE / "inputs" / video
        directory.mkdir(parents=True, exist_ok=True)
        docs[video] = {}
        try:
            for f in sorted(indexes):
                assert cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, bgr = cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == f+1
                assert list(bgr.shape[1::-1]) == s["native_wh"]
                digest = hashlib.sha256(bgr.tobytes()).hexdigest()
                assert (video, f) not in checks or checks[video, f] == digest, (video, f)
                image = directory / f"{f}.jpg"
                Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(image, quality=96, subsampling=0)
                docs[video][str(f)] = {"file": image.relative_to(HERE).as_posix(), "sha256": sha(image),
                                       "bgr_sha256": digest}
        finally:
            cap.release()
    write(truth_path, d)
    write(manifest_path, {"protocol_sha256": sha(PROTOCOL), "truth_sha256": sha(truth_path),
                          "initial_prelabel_sha256": sha(part), "inputs": docs,
                          "history_frames": {e: {str(f): shot_ranges[e, f] for ep, f in sorted(shot_ranges) if e == ep}
                                             for e in sorted({ep for ep, _ in shot_ranges})}})
    print(batch, "episodes", len(d["episodes"]), "anchors", len(checks), "native frames", sum(map(len, docs.values())))


def load_locked(batch):
    truth_path, manifest_path, inference_path = paths(batch)
    truth, manifest = read(truth_path), read(manifest_path)
    assert manifest["truth_sha256"] == sha(truth_path) and manifest["protocol_sha256"] == sha(PROTOCOL)
    return truth, manifest, manifest_path, inference_path


def stats(rows, transitions, cohorts):
    result = {}
    for c in cohorts:
        result[c] = {}
        for method in METHODS:
            arm = [r for r in rows if r["method"] == method and (c == "all" or r["camera"] == c)]
            known = [r for r in arm if r["truth"] in KNOWN]
            eligible = [r for r in known if r["matched"]]
            pairs = [r for r in transitions if r["method"] == method and (c == "all" or r["camera"] == c)]
            episode_ids = {r["episode"] for r in known}
            result[c][method] = {
                "known_n": len(known), "known_matched_n": len(eligible),
                "correct": sum(r["correct"] for r in known),
                "episode_n": len(episode_ids),
                "all_known_anchors_correct_episodes": sum(all(r["correct"] for r in known if r["episode"] == e)
                                                         for e in episode_ids),
                "wrong_non_abstaining": sum(r["prediction"] in KNOWN and not r["correct"] for r in known),
                "abstained_when_matched": sum(r["prediction"] == "unknown" for r in eligible),
                "missing_current_food": len(known)-len(eligible),
                "false_board_on_held_or_container": sum(r["prediction"] == "board" and r["truth"] in {"held","container"}
                                                        for r in known),
                "false_container_on_held_or_board": sum(r["prediction"] == "container" and r["truth"] in {"held","board"}
                                                        for r in known),
                "unknown_truth_predictions": dict(Counter(r["prediction"] for r in arm if r["truth"] == "unknown")),
                "by_state": {state: dict(Counter(r["prediction"] for r in known if r["truth"] == state))
                             for state in sorted(KNOWN)},
                "transition_correct": sum(r["correct"] for r in pairs), "transition_n": len(pairs),
                "transition_types": {"/".join(pair): {"n": sum(r["truth"] == list(pair) for r in pairs),
                    "correct": sum(r["truth"] == list(pair) and r["correct"] for r in pairs)}
                    for pair in sorted({tuple(r["truth"]) for r in pairs})},
            }
    return result


def matched_proposals(truth, regions, metric="strict_iou"):
    grouped = defaultdict(list)
    for e in truth["episodes"]:
        for a in e["anchors"]:
            if a["food_box"]:
                grouped[key(e, a)].append((e["id"], a))
    proposals = {}
    for frame, labels in grouped.items():
        food = (regions[frame] or {}).get("food", [])
        matches = match([{"target_food_roi_xyxy": a["food_box"]} for _, a in labels],
                        [{"box": b, "score": 1.} for b in food], metric)
        for (episode, a), entry in zip(labels, matches, strict=True):
            if entry is not None:
                proposals[(episode, a["frame"])] = {"box": food[entry[0]], "iou": entry[1]}
    return proposals


def explicit_label_diagnostic(raw):
    """Read exact enum tokens even when the model used the wrong JSON field."""
    import json

    enum_states = {"held": "held", "board": "board", "container": "container", "unknown": "unknown",
                   "visible_air_gap": "held", "board_contact": "board", "container_support": "container",
                   "unclear": "unknown"}
    clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(clean)
    except ValueError:
        return "unknown"
    if not isinstance(parsed, dict):
        return "unknown"
    tokens = {enum_states[s] for k in ("state", "cue") if isinstance(s := parsed.get(k), str) and s in enum_states}
    return next(iter(tokens)) if len(tokens) == 1 else "unknown"


def score():
    all_rows, changes, transitions, known_endpoint_pairs = [], [], [], []
    matching_misses, hashes, run_diagnostics, schema_diagnostics = [], {}, {}, []
    stand_cfg = read(SUPPORT / "protocol.json")
    semantic_cfg = read(PROTOCOL)["semantic"]
    archive = ("occlusion_localize_20261208/contact/source_contact_truth.json",
               "occlusion_contact_transfer_20261208/transfer_truth.json", "occlusion_support_20261208/support_truth.json")
    source_history = defaultdict(list)
    for file in archive:
        for source in read(HERE.parent / file)["sources"]:
            source_history[source].append(file)
    all_sources = set()
    for batch in ("fixed", "moving"):
        truth, manifest, manifest_path, inference_path = load_locked(batch)
        all_sources.update(truth["sources"])
        inf = read(inference_path)
        assert inf["stage"] == "complete" and inf["manifest_sha256"] == sha(manifest_path)
        from infer_transition import semantic_labels
        assert inf["semantic_runner_sha256"] == sha(HERE / "infer_transition.py")
        assert inf["box_runner_sha256"] == sha(PILOT / "contact_qwen.py")
        hashes[batch] = {"input": sha(manifest_path), "result": sha(inference_path)}
        regions = {(r["video"], r["frame"]): r.get("boxes") for r in inf["boxes"]}
        assert set(regions) == {key(e, a) for e in truth["episodes"] for a in e["anchors"]}
        proposals = matched_proposals(truth, regions)
        grouped = matched_proposals(truth, regions, "grouped_roi")
        semantic = {(r["episode"], r["frame"], r["arm"]): r for r in inf["semantics"]}
        run_diagnostics[batch] = {"box_queries": len(inf["boxes"]),
                                  "box_parse_failures": sum("parse_error" in r for r in inf["boxes"]),
                                  "box_median_s": median(r["seconds"] for r in inf["boxes"]),
                                  "semantics": {}}
        for name in METHODS[2:]:
            sub = [r for r in inf["semantics"] if r["arm"] == name]
            timings = [r["seconds"] for r in sub if r["seconds"] is not None]
            run_diagnostics[batch]["semantics"][name] = {"rows": len(sub), "queries": len(timings),
                "median_s": median(timings) if timings else None, "with_earlier_images": sum(bool(r["history_frames"]) for r in sub),
                "json_errors": sum("parse_error" in r for r in sub),
                "cue_rejections": sum(r.get("cue_rejected", False) for r in sub)}
        assert set(semantic) == {(*k, arm) for k in proposals for arm in METHODS[2:]}
        for episode in truth["episodes"]:
            seen = {}
            for a in episode["anchors"]:
                at = a["frame"]
                base = {"episode": episode["id"], "video": episode["source_id"], "camera": batch,
                        "frame": at, "truth": a["state"], "matched": (episode["id"], at) in proposals}
                roi = proposals.get((episode["id"], at))
                if roi is None and a["food_box"]:
                    region = regions[key(episode, a)]
                    food = region["food"] if region is not None else []
                    matching_misses.append({**base, "source_box_count": len(food),
                                            "max_iou": max((overlap(b, a["food_box"])[0] for b in food), default=0.),
                                            "grouped_match_possible": (episode["id"], at) in grouped,
                                            "food_box_quality": a.get("food_box_quality")})
                decisions = dict.fromkeys(METHODS, "missing_food")
                detail = {}
                if roi:
                    region = regions[key(episode, a)]
                    width, height = truth["sources"][episode["source_id"]]["native_wh"]
                    board = [b for b in region["boards"] if usable(b, width, height, stand_cfg["current"])]
                    whole = locate(roi["box"], board, region["containers"])
                    local = local_support(roi["box"], board, region["containers"], stand_cfg["local"])
                    for arm, value in zip(METHODS[:2], (whole, local), strict=True):
                        decisions[arm] = {"board_candidate":"board","container_candidate":"container","uncertain":"unknown"}[
                            value["location"]]
                        detail[arm] = value
                    for arm in METHODS[2:]:
                        r = semantic[episode["id"], at, arm]
                        assert r["auto_food_box"] == roi["box"]
                        assert r["history_frames"] == ([] if arm == "semantic_current" else manifest["history_frames"][episode["id"]][str(at)])
                        decisions[arm] = semantic_labels(r)[0]
                        detail[arm] = {"cue": r.get("cue"), "history_frames": r["history_frames"]}
                        schema_diagnostics.append({**base, "method": arm, "strict_prediction": decisions[arm],
                            "explicit_token_prediction": explicit_label_diagnostic(r["raw"]),
                            "strict_json_failure": "parse_error" in r,
                            "strict_cue_rejected": r.get("cue_rejected", False)})
                seen[at] = decisions
                for arm, prediction in decisions.items():
                    correct = prediction == a["state"] and a["state"] in KNOWN
                    all_rows.append({**base, "method": arm, "prediction": prediction, "correct": correct,
                                     "food_iou": roi["iou"] if roi else None, "detail": detail.get(arm)})
                if decisions["semantic_current"] != decisions["semantic_history"]:
                    changes.append({**base, "current": decisions["semantic_current"], "history": decisions["semantic_history"]})
            definite = [(i, a) for i, a in enumerate(episode["anchors"]) if a["state"] in KNOWN]
            for (idx_a, before), (idx_b, after) in zip(definite, definite[1:]):
                pair = [before["state"], after["state"]]
                if pair[0] != pair[1]:
                    for arm in METHODS:
                        observed = [seen[before["frame"]][arm], seen[after["frame"]][arm]]
                        result = {"episode": episode["id"], "camera": batch, "method": arm,
                                  "frames": [before["frame"], after["frame"]], "truth": pair,
                                  "prediction": observed, "correct": observed == pair,
                                  "intervening_unknown_anchors": idx_b-idx_a-1}
                        known_endpoint_pairs.append(result)
                        if idx_b == idx_a+1:
                            transitions.append(result)
    summary = stats(all_rows, transitions, ("all", "fixed", "moving"))
    common_history = {(r["episode"], r["frame"]) for r in all_rows
                      if r["method"] == "semantic_history" and (r.get("detail") or {}).get("history_frames")}
    paired_with_history = [r for r in all_rows if (r["episode"], r["frame"]) in common_history]
    write(HERE / "transition_scores.json", {"source_sha256": hashes, "protocol_sha256": sha(PROTOCOL),
          "previous_rules_sha256": sha(SUPPORT / "support_rules.py"),
          "history_lags_seconds": semantic_cfg["history_lags_seconds"],
          "previous_local_experiment_source_use": {s: source_history[s] for s in sorted(all_sources)},
          "summary": summary, "run_diagnostics": run_diagnostics,
          "matched_with_real_history": stats(paired_with_history, [], ("all", "fixed", "moving")),
          "endpoint_diagnostic": stats(all_rows, known_endpoint_pairs, ("all", "fixed", "moving")),
          "semantic_pair_changes": changes, "per_target": all_rows, "per_transition": transitions,
          "per_known_endpoint_pair": known_endpoint_pairs, "strict_matching_misses": matching_misses,
          "posthoc_explicit_enum_diagnostic": {
              "scope": "Diagnostic only. Exact state/cue enum tokens in either field; reject conflicts. This does not validate a cue.",
              "rows": schema_diagnostics}})
    for camera, arms in summary.items():
        for arm, results in arms.items():
            print(camera, arm, "target", results["correct"], "/", results["known_n"],
                  "transitions", results["transition_correct"], "/", results["transition_n"],
                  "false_board", results["false_board_on_held_or_container"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "infer", "score"))
    parser.add_argument("--batch", choices=("fixed", "moving"))
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    if args.phase == "score":
        score()
    elif args.phase == "prepare":
        if not args.annotations or not args.batch:
            parser.error("prepare requires --batch and --annotations")
        freeze(args.annotations, args.batch)
    else:
        if not args.batch:
            parser.error("infer requires --batch")
        from infer_transition import infer
        infer(args.batch)


if __name__ == "__main__":
    main()
