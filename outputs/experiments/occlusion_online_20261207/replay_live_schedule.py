"""Quantify when a serialized offline board response can safely reach the live timeline."""
import json
from pathlib import Path

from score_qwen_comparison import OUT, PREV, read, sha

SAMPLE_RATE = 30
MAX_AGE_SECONDS = 1.0
CASES = ("green_pan","wood_hold_cut")


def compose_run(schedule, answers, native_cuts, first_frame, end_frame):
    busy_until = 0.0
    seen, skipped = [], []
    start = first_frame / SAMPLE_RATE
    end = end_frame / SAMPLE_RATE
    for frame in sorted(schedule):
        time = frame / SAMPLE_RATE
        r = answers[frame]
        if busy_until > time:
            skipped.append(frame)
            continue
        busy_until = time + r["elapsed_s"]
        arrivals = {
            "frame": frame,
            "start_relative_s": time-start,
            "finish_relative_s": busy_until-start,
            "in_clip": busy_until <= end,
            "late": r["elapsed_s"] > MAX_AGE_SECONDS,
            "cut_before_arrival": any(time < c/SAMPLE_RATE <= busy_until for c in native_cuts),
            "parse_ok": "parse_error" not in r,
            "has_board": bool(r.get("boards",r.get("pixel_boxes",{}).get("boards",[]))),
        }
        arrivals["not_after_deadline_or_cut"] = (arrivals["in_clip"] and not arrivals["late"]
                                                 and not arrivals["cut_before_arrival"] and arrivals["parse_ok"])
        seen.append(arrivals)
    return {
        "considered": len(schedule), "started":len(seen), "skipped_busy_count":len(skipped),
        "arrived_in_clip":sum(r["in_clip"] for r in seen),
        "deadline_and_cut_eligible":sum(r["not_after_deadline_or_cut"] for r in seen),
        "board_answer_on_time":sum(r["has_board"] and r["not_after_deadline_or_cut"] for r in seen),
        "abstained_cut_or_deadline_count":sum((r["late"] or r["cut_before_arrival"]) and r["in_clip"] for r in seen),
        "inflight": seen, "skipped_frames": skipped,
    }


def main():
    compact=OUT/"qwen_2b_comparison.json"
    archived=PREV/"qwen_exit_predictions.json"
    frames=PREV/"frame_manifest.json"
    schedule_path=PREV/"qwen_exit_keyframes.json"
    native=PREV/"native_cut_evidence.json"
    proto=OUT/"compact_protocol.json"
    b=read(archived)
    p=read(compact)
    assert b["stage"]==p["stage"]=="complete"
    data={
      "4b_archived_full": b["rows"],
      "2b_full": [r for r in p["rows"] if r["mode"]=="full"],
      "2b_compact": [r for r in p["rows"] if r["mode"]=="compact"],
    }
    compact_4b=OUT/"qwen_4b_comparison.json"
    if compact_4b.is_file():
        rerun=read(compact_4b)
        assert rerun["stage"]=="complete"
        data["4b_compact"]=[r for r in rerun["rows"] if r["mode"]=="compact"]
    score={}
    frame_sets=read(frames)["cases"]
    schedules=read(schedule_path)["sets"]
    native_cases=read(native)["cases"]
    for k in CASES:
        event=frame_sets[k]
        lo,hi=event["video_range"]
        assert event["fps"]==SAMPLE_RATE
        cuts=[r["frame"] for r in native_cases[k] if r["cut_candidate"]]
        summary={}
        for method, items in data.items():
            candidates={r["frame"]:r for r in items if r["case"]==k}
            common=read(proto)["cases"][k]
            summary[method]={"common_sample":compose_run(common,candidates,cuts,lo,hi)}
            if method=="4b_archived_full":
                summary[method].update({schedule:compose_run(fs,candidates,cuts,lo,hi)
                                         for schedule,fs in schedules[k]["schedules"].items()})
        score[k]=summary
    files=[compact,archived,frames,schedule_path,native,proto]
    if compact_4b.is_file():
        files.append(compact_4b)
    out={"policy":"Serial worker. Start only if idle at a selected original-frame time; discard if parse fails, age >1 s, crossing a native-cut candidate or after clip ends. Computation offline uses measured inference times and ignores model load, video decode and scheduling cost.",
         "input_sha256":{x.name:sha(x) for x in files},"cases":score}
    (OUT/"live_schedule_replay.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for k,c in score.items():
        for m,r in c.items():
            stats=r["common_sample"]
            print(k,m,"started",stats["started"],"arrived",stats["arrived_in_clip"],
                  "timely",stats["deadline_and_cut_eligible"],"board",stats["board_answer_on_time"])


if __name__=="__main__":
    main()
