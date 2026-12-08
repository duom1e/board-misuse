"""Counterexamples for merging an asynchronous snapshot with a live board estimate."""
from dataclasses import dataclass
from functools import cache
import hashlib
from math import floor
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parents[1] / "occlusion_online_20261207"
EXIT = ROOT.parents[1] / "occlusion_exit_20261206"


@dataclass(frozen=True)
class Answer:
    capture: float
    arrival: float
    shot: int
    track: str | None
    value: str
    stream: str = "camera-A"


@dataclass(frozen=True)
class Live:
    shot: int
    track: str | None
    source_bound_support: bool
    latest_accepted_capture: float = -1.0
    stream: str = "camera-A"


def merge_permissions(answer, live):
    age = answer.arrival - answer.capture
    parsed = answer.value in ("positive", "empty", "oversize")
    timestamp_ok = 0 <= age <= 1.0
    same_shot = answer.stream == live.stream and answer.shot == live.shot
    anchor_is_current = (answer.track is not None and answer.track == live.track
                         and live.source_bound_support)
    allowed = (parsed and answer.value == "positive" and timestamp_ok and same_shot and anchor_is_current
               and answer.capture > live.latest_accepted_capture)
    return {
        "naive_overwrites": parsed,
        "ttl_and_shot_overwrite": parsed and timestamp_ok and same_shot,
        "guarded_current_support_only": allowed,
        "snapshot_archive_only": not allowed,
    }


def fixtures():
    # Live already includes all frame/shot/track updates at the displayed arrival time.
    return [
        ("same_ids_different_stream", Answer(.0, .8, 1, "green#1", "positive"), Live(1, "green#1", True, stream="camera-B"), False),
        ("old_shot", Answer(.0, .8, 1, "old#1", "positive"), Live(2, None, False), False),
        ("cut_exactly_at_delivery", Answer(.0, .6, 1, "old#1", "positive"), Live(2, None, False), False),
        ("same_shot_panned_away", Answer(.1, .7, 1, "green#1", "positive"), Live(1, None, False), False),
        ("new_track_after_same_shot_reentry", Answer(.1, .7, 1, "green#1", "positive"), Live(1, "green#2", True), False),
        ("old_empty_after_same_shot_reentry", Answer(.1, .7, 1, None, "empty"), Live(1, "green#2", True), False),
        ("late_empty_after_occluder_leaves", Answer(.1, .8, 1, "wood#1", "empty"), Live(1, "wood#1", True), False),
        ("second_board_visible", Answer(.1, .7, 1, "left#1", "positive"), Live(1, "right#1", True), False),
        ("track_exists_but_current_unverified", Answer(.1, .7, 1, "green#1", "positive"), Live(1, "green#1", False), False),
        ("inference_quick_but_job_waited", Answer(.0, 1.10, 1, "green#1", "positive"), Live(1, "green#1", True), False),
        ("older_source_delivered_out_of_order", Answer(.1, .7, 1, "green#1", "positive"), Live(1, "green#1", True, .2), False),
        ("unparseable", Answer(.1, .7, 1, "green#1", "parse_failure"), Live(1, "green#1", True), False),
        ("oversize", Answer(.1, .7, 1, "green#1", "oversize"), Live(1, "green#1", True), False),
        ("stable_board_current_support", Answer(.1, .7, 1, "green#1", "positive"), Live(1, "green#1", True), True),
        ("exactly_one_second_and_same_track", Answer(.0, 1.0, 1, "green#1", "positive"), Live(1, "green#1", True), True),
    ]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@cache
def calibrated_spans():
    # Half-open boundaries; exclusions cover blurred/mixed transitions.
    cases = {case["id"]: case for case in read(EXIT / "annotations/exit_windows_labels.json")["cases"]}
    white_case = read(EXIT / "annotations/white_reentry_labels.json")["cases"][0]
    green = cases["mobile_pan"]["boundary"]
    wood = cases["mobile_hard_cut"]["boundary"]
    fish = cases["mobile_pan_return"]["boundary"]
    white = white_case["boundary"]
    spans = {
        "green_pan": [(2544, green["last_certain_present"]+1, "present"),
                      (green["first_certain_out_of_view"], green["verified_through"]+1, "out_of_view")],
        "wood_hold_cut": [(3954, wood["next_shot_first_frame"], "present"),
                          (wood["next_shot_first_frame"], 4195, "absent_after_cut")],
        "white_return": [(4212, white["last_certain_present"]+1, "present"),
                         (white["first_certain_out_of_view"], white["uncertain_return"][0], "out_of_view"),
                         (white["first_certain_reentry"], 4333, "present")],
        "fish_return_review": [(2274, fish["last_certain_present_before_pan"]+1, "present"),
                               (fish["first_certain_out_of_view"], fish["uncertain_return"][0], "out_of_view"),
                               (fish["first_certain_reentry"], 2419, "present")],
    }
    return spans


def state_span(case, f):
    return next((state for start, stop, state in calibrated_spans().get(case, []) if start <= f < stop), "unknown")


def real_scene_counterexamples():
    # Independent submission at each cached timestamp. Service durations are
    # from their original runs; no concurrency/run queue model in this check.
    late = []
    for mode, paths in (
        ("4B_complete", (EXIT / "qwen_exit_predictions.json", EXIT / "white_return_qwen.json",
                         EXIT / "supplement_qwen_predictions.json")),
        ("2B_compact", (PREVIOUS / "qwen_2b_comparison.json",)),
        ("4B_compact", (PREVIOUS / "qwen_4b_comparison.json",)),
    ):
        for source in paths:
            for row in read(source)["rows"]:
                if "parse_error" in row or (row.get("mode") and row["mode"] != "compact"):
                    continue
                boxes = row.get("boards", row.get("pixel_boxes", {}).get("boards", []))
                frame = row["frame"]
                finish_plot_frame = float(frame)+30.0*row["elapsed_s"]
                incoming = state_span(row["case"], frame)
                active = state_span(row["case"], floor(finish_plot_frame))
                if incoming == active or active == "unknown" or incoming == "unknown":
                    continue
                late.append({"method": mode, "case": row["case"], "source_frame": frame,
                             "completion_frame_on_30fps_timeline": finish_plot_frame, "seconds": row["elapsed_s"],
                             "source_truth": incoming, "truth_at_completion": active, "output_contains_board": bool(boxes),
                             "within_one_second": row["elapsed_s"] <= 1.0, "returned_boxes": boxes})
    return late


def serial_compact_white_reentry():
    source = PREVIOUS / "qwen_2b_comparison.json"
    rows = [row for row in read(source)["rows"] if row["mode"] == "compact" and row["case"] == "white_return"]
    last_completion = 0.0
    events = []
    for row in sorted(rows, key=lambda row: row["frame"]):
        frame = row["frame"]
        if frame < last_completion:
            events.append({"f": frame, "status": "skipped_busy"})
            continue
        last_completion = frame + 30.0 * row["elapsed_s"]
        state_source, state_arrival = state_span("white_return", frame), state_span("white_return", floor(last_completion))
        good = "parse_error" not in row
        events.append({"f": frame, "status": "admitted_for_inference", "latest_video_frame_at_completion": floor(last_completion),
                       "capture_truth": state_source, "arrival_truth": state_arrival,
                       "timely_valid": good and row["elapsed_s"] <= 1,
                       "contains_board": bool(row.get("boards", []))})
    assert any(r.get("f") == 4242 and r.get("timely_valid") and r.get("capture_truth") == "present"
               and r.get("arrival_truth") == "out_of_view" and r["contains_board"] for r in events)
    assert any(r.get("f") == 4284 and r.get("timely_valid") and r.get("capture_truth") == "out_of_view"
               and r.get("arrival_truth") == "present" and not r["contains_board"] for r in events)
    return events


def main():
    archived_inputs = [
        EXIT / "annotations/exit_windows_labels.json", EXIT / "annotations/white_reentry_labels.json",
        EXIT / "qwen_exit_predictions.json", EXIT / "white_return_qwen.json", EXIT / "supplement_qwen_predictions.json",
        PREVIOUS / "qwen_2b_comparison.json", PREVIOUS / "qwen_4b_comparison.json",
    ]
    verified = {}
    for name, answer, live, expected in fixtures():
        observed = merge_permissions(answer, live)
        if expected != observed["guarded_current_support_only"]:
            raise AssertionError((name, observed, expected))
        verified[name] = observed
    out = {"inputs_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in archived_inputs},
           "synthetic_cases": verified,
           "archived_independent_submissions_crossing_a_reviewed_boundary": real_scene_counterexamples(),
           "serial_compact_white_reentry": serial_compact_white_reentry(),
           "note": "Synthetic fixtures test predicted behavior of a reference policy, not the production pipeline. Archived replay uses independent immediate submissions at stored source frames, not a real streaming or serial-worker result."}
    (ROOT / "async_safety_invariants.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    print(f"{len(verified)} synthetic fixtures")
    for history in out["archived_independent_submissions_crossing_a_reviewed_boundary"]:
        if history["within_one_second"]:
            print(history)


if __name__ == "__main__":
    main()
