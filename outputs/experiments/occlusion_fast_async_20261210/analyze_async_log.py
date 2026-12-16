"""Replay observed Qwen durations on the completed-job subset of the live workload."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from async_policy import _iou, replay_async


HERE = Path(__file__).resolve().parent
LIVE = HERE / "live_concurrent.json"
MANIFEST = HERE.parent / "occlusion_recheck_20261209" / "recheck_manifest.json"
PROTOCOL = HERE / "protocol.json"
OUT = HERE / "async_policy_replay.json"


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def annotate_naive(row, max_age_s, iou_min):
    naive = row["naive"]
    if naive is None:
        return {}
    match_count = sum(_iou(b, naive["source_box"]) >= iou_min for b in row["boxes"])
    return {
        "naive_cross_cut": row["shot_epoch"] != naive["source_shot_epoch"],
        "naive_expired_by_source_clock": row["time_s"] - naive["source_time_s"] > max_age_s + 1e-9,
        "naive_without_current_iou_match": match_count == 0,
        "naive_ambiguous_current_iou_match": match_count > 1,
    }


def evaluate(work):
    captures = [row for win in work for row in win["replay"]["frames"]]
    audits = [row for win in work for row in win["replay"]["archive"]]
    pending = Counter()
    for win in work:
        pending.update(win["replay"]["counts"]["discard_reasons"])
    naive = [row for row in captures if row["naive"] is not None]
    guarded = [row for row in captures if row["guarded"] is not None]
    return {
        "capture_ticks": len(captures),
        "detector_with_proposals": sum(bool(row["boxes"]) for row in captures),
        "distinct_completed_live_jobs_in_input": sum(win["live_completed"] for win in work),
        "live_dropped_jobs_without_measured_duration": sum(win["live_discarded"] for win in work),
        "replay_completed_jobs": len(audits),
        "replay_completed_in_window": sum(row["arrived_in_window"] for row in audits),
        "fresh_same_shot_at_arrival": sum(row["arrival_fresh"] and row["arrival_same_shot"] for row in audits),
        "same_source_frame_at_arrival": sum(row["source_frame_still_current_at_arrival"] for row in audits),
        "median_source_to_completion_s": median(row["arrival_age_s"] for row in audits) if audits else None,
        "naive_labeled_ticks": len(naive),
        "naive_over_ttl_ticks": sum(row["naive_expired_by_source_clock"] for row in naive),
        "naive_cross_cut_ticks": sum(row["naive_cross_cut"] for row in naive),
        "naive_no_current_iou_match_ticks": sum(row["naive_without_current_iou_match"] for row in naive),
        "naive_multiple_current_iou_match_ticks": sum(row["naive_ambiguous_current_iou_match"] for row in naive),
        "naive_non_unknown_no_current_iou_match_ticks": sum(row["naive_without_current_iou_match"]
                      and row["naive"]["label"] != "unknown" for row in naive),
        "source_only_labeled_capture_ticks": sum(row["source_only"] is not None for row in captures),
        "guarded_labeled_ticks": len(guarded),
        "guarded_median_source_age_s": median(row["time_s"] - row["guarded"]["source_time_s"]
                                             for row in guarded) if guarded else None,
        "guard_reasons": dict(Counter(row["guard_reason"] for row in captures)),
        "replay_discard_reasons": dict(pending),
    }


def main():
    live, manifest, cfg = read(LIVE), read(MANIFEST), read(PROTOCOL)
    assert live["stage"] == "complete" and live["mode"] == "concurrent"
    assert live["protocol_sha256"] == sha(PROTOCOL) and live["reference_sha256"] == sha(MANIFEST)
    max_age_s = cfg["async"]["freshness_seconds"]
    assert max_age_s == .75
    iou_min = .5
    references = {win["id"]: win for win in manifest["windows"]}
    assert len(live["windows"]) == len(references)
    records = []
    for win in live["windows"]:
        ref = references[win["id"]]
        assert win["camera"] == ref["camera"]
        assert [(row["frame"]) for row in win["rows"]] == [(row["frame"]) for row in ref["grid"]]
        reviews = {reply["frame"]: reply for reply in win["completed"]}
        assert len(reviews) == len(win["completed"])
        captures, shot = [], 0
        for detector, grid in zip(win["rows"], ref["grid"], strict=True):
            if grid["activity"]["possible_cut"]:
                shot += 1
            at, frame = detector["scheduled_source_s"], detector["frame"]
            assert abs(at - (frame - ref["start"]) / ref["fps"]) < 1e-8
            boxes = [row["box"] for row in detector["proposals"]]
            item = {"frame":frame, "time_s":at, "shot":shot, "boxes":boxes}
            review = reviews.get(frame)
            if review is not None:
                assert review["box"] in boxes
                assert abs(at - review["scheduled_source_s"]) < 1e-8
                assert abs(detector["done_s"] - review["submitted_s"]) < 1e-8
                elapsed_s = review["runtime_ms"] / 1000
                assert abs(review["finished_s"] - review["started_s"] - elapsed_s) < 1e-8
                item["ready_s"] = detector["done_s"]
                item["job"] = {"label":review["answer"], "seconds":elapsed_s, "box":review["box"]}
            captures.append(item)
        replay = replay_async(captures, max_age_s=max_age_s, iou_min=iou_min, end_time_s=win["duration_s"])
        for row in replay["frames"]:
            row.update(annotate_naive(row, max_age_s, iou_min))
        assert all(row["boxes"] == captured["boxes"] for row,captured in zip(replay["frames"],captures,strict=True))
        records.append({"window":win["id"], "camera":win["camera"], "live_completed":len(reviews),
                        "live_discarded":len(win["discarded"]), "replay":replay})
    summary = {cam:evaluate([record for record in records if cam in {"all",record["camera"]}])
               for cam in ("all","fixed","moving")}
    flags = {
        "scope": "Counterfactual comparison on only jobs completed in the wall-clock run. "
                 "Jobs without measured Qwen duration are omitted. The replay is not a timing reproduction.",
        "naive": "Carry the latest completed label to subsequent captures without scene, source-age or IoU checks.",
        "guarded": "Require same shot, max .75 s from source and exactly one current detector box of IoU >= .50.",
        "source_only": "Keep every completed result with source provenance. Treat same-source live update as an arrival "
                       "while its source frame is still displayed, subject to clip, shot and age gates.",
        "interpretation": "IoU disagreement identifies unsafe attachment to current proposals, "
                          "not a manually verified false alarm or target identity swap. Frame ticks are correlated.",
        "window_end": "Pending jobs discarded and already running work archived on completion.",
        "sha256": {p.name:sha(p) for p in (LIVE,MANIFEST,PROTOCOL,HERE/"async_policy.py")},
        "summary": summary, "windows": records,
    }
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(flags, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT)
    for camera, result in summary.items():
        print(camera,result)


if __name__ == "__main__":
    main()
