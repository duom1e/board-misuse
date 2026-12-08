"""Replay archived Qwen 2B compact timings with synthetic request and scene schedules."""
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256
from itertools import count
import heapq
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXPERIMENTS = OUT.parents[1]
ARCHIVE = EXPERIMENTS / "occlusion_online_20261207/qwen_2b_comparison.json"
LABELS = EXPERIMENTS / "occlusion_exit_20261206/annotations"
NATIVE = EXPERIMENTS / "occlusion_exit_20261206/native_cut_evidence.json"
DEADLINE_MS = 1000
HORIZON_MS = 90_000


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class Context:
    session: int
    shot: int
    instance: int


@dataclass(frozen=True)
class Request:
    stream: str
    frame: int
    capture_ms: int
    context: Context
    archive_case: str
    archive_frame: int
    duration_ms: int
    payload: str

    @property
    def key(self):
        return (self.stream, self.context.session, self.frame)


def context_flags(source, current):
    if source.session != current.session:
        return ["old_session"]
    if source.shot != current.shot:
        return ["cross_cut"]
    if source.instance != current.instance:
        return ["old_instance"]
    return []


def archive_response(request, received_ms, current, archive):
    age = received_ms - request.capture_ms
    assert age >= 0
    if request.key in archive:
        return "duplicate"
    flags = context_flags(request.context, current)
    if age > DEADLINE_MS:
        flags.append("expired")
    archive[request.key] = {
        "state": "historical" if flags else "current_context",
        "flags": flags,
        "payload": request.payload,
        "age_ms": age,
        "live_write": False,
    }
    return archive[request.key]


def payload(row):
    if row.get("parse_error"):
        return "invalid_json"
    return "board" if row["boards"] else "empty"


def make_request(stream, frame, t_ms, context, row):
    return Request(stream, frame, t_ms, context, row["case"], row["frame"],
                   round(row["elapsed_s"] * 1000), payload(row))


def schedule(rows, mobile_period_ms, mobile_phase_ms=0):
    # Changes precede ML completion and capture at exactly the same tick.
    # Mobile restarts and reuses frame numbers at 60 s.
    changes = {
        "fixed": {30_000: Context(1, 0, 1), 73_000: Context(1, 1, 0)},
        "mobile": {16_000: Context(1, 0, 1), 28_000: Context(1, 1, 0),
                   44_000: Context(1, 1, 1), 60_000: Context(2, 0, 0),
                   76_000: Context(2, 1, 0)},
    }
    events = []
    for i, (stream, period) in enumerate(
            (("fixed", 1500), ("mobile", mobile_period_ms))):
        contexts = changes[stream]
        events.extend((t_ms, 0, stream, context) for t_ms, context in contexts.items())
        context = Context(1, 0, 0)
        frame_origin_ms = 0
        phase = mobile_phase_ms if stream == "mobile" else 0
        for index, t_ms in enumerate(range(phase, HORIZON_MS, period)):
            nxt = [c for at_ms, c in contexts.items() if at_ms <= t_ms]
            if nxt and nxt[-1] != context:
                if nxt[-1].session != context.session:
                    frame_origin_ms = 60_000
                context = nxt[-1]
            row = rows[(index + 11 * i) % len(rows)]
            frame = (t_ms - frame_origin_ms) * 30 // 1000
            events.append((t_ms, 2, stream, make_request(stream, frame, t_ms, context, row)))
    return events


def run(policy, arrivals):
    events = []
    order = count()
    for t_ms, priority, stream, item in arrivals:
        heapq.heappush(events, (t_ms, priority, next(order), stream, item))
    pending = deque()
    current = {"fixed": Context(1, 0, 0), "mobile": Context(1, 0, 0)}
    terminal = {}
    archive = {}
    metric_names = (
        "submitted", "started", "completed", "timely_parse_valid", "timely_board",
        "dropped_busy", "dropped_superseded", "dropped_context_before_start",
        "dropped_expired_before_start", "expired", "cross_cut", "old_instance",
        "old_session", "board", "empty", "invalid_json", "after_capture_horizon",
    )
    stats = {stream: Counter(dict.fromkeys(metric_names, 0)) for stream in current}
    queue_max = 0
    max_wait = 0
    end_time = 0
    running = None
    last_served = None

    def mark(request, outcome):
        assert request.key not in terminal
        terminal[request.key] = outcome
        stats[request.stream][outcome] += 1

    def maybe_start(t_ms):
        nonlocal running, last_served, max_wait
        while running is None and pending:
            if policy == "latest_per_stream_rr" and len(pending) > 1:
                # At two concurrent streams, alternate when both have work.
                if pending[0].stream == last_served:
                    pending.rotate(-1)
            item = pending.popleft()
            age = t_ms - item.capture_ms
            if policy != "fifo_unbounded":
                if context_flags(item.context, current[item.stream]):
                    mark(item, "dropped_context_before_start")
                    continue
                if age > DEADLINE_MS:
                    mark(item, "dropped_expired_before_start")
                    continue
            max_wait = max(max_wait, age)
            stats[item.stream]["started"] += 1
            running = item
            last_served = item.stream
            heapq.heappush(events, (t_ms + item.duration_ms, 1, next(order), item.stream, item))

    while events:
        t_ms, priority, _, stream, item = heapq.heappop(events)
        end_time = t_ms
        if priority == 0:
            current[stream] = item
            if policy != "fifo_unbounded":
                keep = deque()
                for job in pending:
                    if job.stream == stream and context_flags(job.context, item):
                        mark(job, "dropped_context_before_start")
                    else:
                        keep.append(job)
                pending = keep
        elif priority == 1:
            assert item is running
            result = archive_response(item, t_ms, current[stream], archive)
            assert not result["live_write"]
            mark(item, "completed")
            s = stats[stream]
            s[result["payload"]] += 1
            for flag in result["flags"]:
                s[flag] += 1
            if result["state"] == "current_context" and result["payload"] != "invalid_json":
                s["timely_parse_valid"] += 1
                s["timely_board"] += int(result["payload"] == "board")
            if t_ms >= HORIZON_MS:
                s["after_capture_horizon"] += 1
            running = None
            # At the same timestamp, consume new captures before choosing pending work.
        else:
            stats[stream]["submitted"] += 1
            if policy == "drop_if_busy" and (running is not None or pending):
                mark(item, "dropped_busy")
            else:
                if policy in {"latest_global", "latest_per_stream_rr"}:
                    keep = deque()
                    for old in pending:
                        if policy == "latest_global" or old.stream == stream:
                            mark(old, "dropped_superseded")
                        else:
                            keep.append(old)
                    pending = keep
                pending.append(item)
        if not events or events[0][0] > t_ms:
            maybe_start(t_ms)
            queue_max = max(queue_max, len(pending))

    assert running is None and not pending
    assert len(terminal) == sum(s["submitted"] for s in stats.values())
    assert all(
        s["submitted"] == s["completed"] + sum(n for k, n in s.items() if k.startswith("dropped_"))
        for s in stats.values()
    )
    assert len(archive) == sum(s["completed"] for s in stats.values())
    if policy != "fifo_unbounded":
        assert queue_max <= {"drop_if_busy": 0, "latest_global": 1, "latest_per_stream_rr": 2}[policy]
    return {
        "max_waiting_excluding_inflight": queue_max,
        "peak_prestart_age_ms": max_wait,
        "last_completion_or_event_ms": end_time,
        "by_stream": stats,
    }


def native_boundary_replay(rows):
    indexed = {(r["case"], r["frame"]): r for r in rows}
    native = read(NATIVE)["cases"]
    white = read(LABELS / "white_reentry_labels.json")["cases"][0]
    by_id = {c["id"]: c for c in read(LABELS / "exit_windows_labels.json")["cases"]}
    wood = by_id["mobile_hard_cut"]
    green = by_id["mobile_pan"]
    out = []
    for name, case, frame, labels, boundary_name, reason, expected_payload in (
        ("positive_after_exit", "white_return", 4242, white,
         "first_certain_out_of_view", "old_instance", "board"),
        ("empty_after_reentry", "white_return", 4284, white,
         "first_certain_reentry", "old_instance", "empty"),
        ("positive_after_scene_cut", "wood_hold_cut", 4116, wood,
         "next_shot_first_frame", "cross_cut", "board"),
        ("expired_positive_after_pan", "green_pan", 2604, green,
         "first_certain_out_of_view", "old_instance", "board"),
    ):
        boundary = labels["boundary"][boundary_name]
        if reason == "cross_cut":
            assert any(r["cut_candidate"] and r["frame"] == boundary for r in native[case])
        row = indexed[case, frame]
        finish_frame = frame + row["elapsed_s"] * labels["fps"]
        assert frame < boundary < finish_frame
        req = make_request(name, frame, 0, Context(1, 0, 0), row)
        nxt = Context(1, 1, 0) if reason == "cross_cut" else Context(1, 0, 1)
        archive = {}
        first = archive_response(req, req.duration_ms, nxt, archive)
        assert reason in first["flags"] and first["payload"] == expected_payload
        assert ("expired" in first["flags"]) == (row["elapsed_s"] > 1)
        assert archive_response(req, req.duration_ms + 1, nxt, archive) == "duplicate"
        assert len(archive) == 1 and not first["live_write"]
        out.append({"check": name, "case": case, "source_frame": frame,
                    "boundary_frame": boundary, "video_id": labels["video_id"],
                    "finish_frame_at_native_fps": round(finish_frame, 3),
                    "archived_elapsed_s": row["elapsed_s"], "replay_result": first})
    return out


def dispatch_checks(rows):
    row = rows[0]
    fixed1 = make_request("fixed", 0, 0, Context(1, 0, 0), row)
    mobile1 = make_request("mobile", 0, 0, Context(1, 0, 0), row)
    mobile2 = make_request("mobile", 0, 50, Context(2, 0, 0), row)
    archive = {}
    first = archive_response(fixed1, 1000, fixed1.context, archive)
    assert first["state"] == "current_context" and first["flags"] == []
    second = archive_response(mobile1, 1001, mobile2.context, archive)
    assert second["flags"] == ["old_session", "expired"]
    third = archive_response(mobile2, 300, mobile2.context, archive)
    assert third["state"] == "current_context" and third["flags"] == []
    assert archive_response(fixed1, 1005, fixed1.context, archive) == "duplicate"
    assert len(archive) == 3
    tie_req = make_request("fixed", 5, 0, Context(1, 0, 0), row)
    tie_ms = tie_req.duration_ms
    tie = run("drop_if_busy", [
        (0, 2, "fixed", tie_req),
        (tie_ms, 0, "fixed", Context(1, 1, 0)),
    ])
    assert tie["by_stream"]["fixed"]["cross_cut"] == 1
    return {
        "source_change_at_same_tick_precedes_delivery": True,
        "each_of_three_identical_frame_numbers_keys_independently": len(archive) == 3,
        "different_stream_same_frame": first["state"] == third["state"],
        "old_session_reused_frame_same_shot": second["flags"],
        "age_1000ms_is_eligible_age_1001ms_is_expired": True,
        "duplicate_does_not_replace_original": archive[fixed1.key] == first,
    }


def main():
    data = read(ARCHIVE)
    assert data["stage"] == "complete"
    rows = [r for r in data["rows"] if r["mode"] == "compact"]
    assert len({(r["case"], r["frame"]) for r in rows}) == len(rows) == 25
    policies = ("fifo_unbounded", "drop_if_busy", "latest_global", "latest_per_stream_rr")
    rates = {"fixed_0.67_mobile_1_hz": 1000, "fixed_0.67_mobile_4_hz": 250}
    table = {case: {p: run(p, schedule(rows, period)) for p in policies}
             for case, period in rates.items()}
    phase_sweep = {}
    for mobile_phase_ms in (0, 25, 75, 125, 175, 225):
        phase_sweep[mobile_phase_ms] = {}
        for policy in ("drop_if_busy", "latest_global", "latest_per_stream_rr"):
            by_stream = run(policy, schedule(rows, 250, mobile_phase_ms))["by_stream"]
            phase_sweep[mobile_phase_ms][policy] = {
                stream: {m: s[m] for m in ("completed", "timely_parse_valid")}
                for stream, s in by_stream.items()
            }
    adver = native_boundary_replay(rows)
    result = {
        "scope": "Deterministic simulation; 90s synthetic arrivals/context, historical per-request times and payload categories.",
        "timing": {"capture_horizon_ms": HORIZON_MS, "archive_classification_deadline_ms": DEADLINE_MS,
                   "source_boundary_precedes_same_tick_completion": True,
                   "rounding": "1 ms in queue; original four decimals for independent boundary projection"},
        "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                         for p in (ARCHIVE, NATIVE, LABELS / "white_reentry_labels.json",
                                   LABELS / "exit_windows_labels.json")},
        "source_archive_model": data["model"],
        "exact_archived_boundary_checks_independent_immediate_start": adver,
        "source_id_dispatch_checks": dispatch_checks(rows),
        "synthetic_queue_load": table,
        "four_hz_mobile_capture_phase_sweep_ms": phase_sweep,
    }
    (OUT / "archive_queue_stress.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for case, choices in table.items():
        for p, run_stats in choices.items():
            print(case, p, run_stats["max_waiting_excluding_inflight"],
                  run_stats["last_completion_or_event_ms"],
                  *[(s["completed"], s["timely_parse_valid"], s["expired"]) for s in run_stats["by_stream"].values()])


if __name__ == "__main__":
    main()
