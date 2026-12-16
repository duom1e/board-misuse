"""Deterministic one-worker replay with source-frame provenance for every Qwen reply."""

from bisect import bisect_right
from collections import Counter
from itertools import groupby
from math import isfinite


EPSILON = 1e-9


def _valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isfinite(value) for value in box)
            and box[0] < box[2] and box[1] < box[3])


def _iou(first, second):
    width = max(0., min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0., min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def _inputs(frames, end_time_s):
    """Build capture-ordered frame records and an ordered shot/submission event stream."""
    captures, events = [], []
    for raw in frames:
        frame, at, shot, boxes = (raw[k] for k in ("frame", "time_s", "shot", "boxes"))
        if not isfinite(at) or (captures and (at <= captures[-1]["time_s"] or frame <= captures[-1]["frame"])):
            raise ValueError("Capture times and frame numbers must strictly increase")
        if not all(_valid_box(box) for box in boxes):
            raise ValueError(f"Invalid detector box on frame {frame}")
        epoch = captures[-1]["shot_epoch"] if captures else 0
        if captures and shot != captures[-1]["shot"]:
            epoch += 1
            events.append((at, 0, {"shot_epoch": epoch}))
        captures.append({"frame": frame, "time_s": at, "shot": shot, "shot_epoch": epoch,
                         "boxes": [list(box) for box in boxes]})
        payload = raw.get("job")
        if payload is None:
            continue
        ready = raw.get("ready_s", at)
        if (not isfinite(ready) or ready < at or not isfinite(payload["seconds"])
                or payload["seconds"] < 0 or not _valid_box(payload["box"])):
            raise ValueError(f"Invalid Qwen job on frame {frame}")
        events.append((ready, 1, {"source_frame": frame, "source_time_s": at, "source_shot": shot,
                                  "source_shot_epoch": epoch, "submitted_s": ready,
                                  "source_box": list(payload["box"]), "seconds": payload["seconds"],
                                  "label": payload.get("label"), "status": "submitted"}))
    end = end_time_s if end_time_s is not None else (captures[-1]["time_s"] if captures else 0.)
    if not isfinite(end) or (captures and end < captures[-1]["time_s"]):
        raise ValueError("Window end must be finite and at or after the final capture")
    events.sort(key=lambda item: (item[0], item[1]))
    return captures, events, end


def _queue(events, end):
    """Keep one active job and one latest pending job through the end of the window."""
    worker = pending = None
    completed, audit = [], []
    current_epoch, newest_frame = 0, None

    def launch(job, started):
        job.update(status="running", started_s=started, finished_s=started + job["seconds"])
        return job

    def advance(until, launch_at_bound):
        nonlocal worker, pending
        while worker is not None and worker["finished_s"] <= until:
            finished = worker["finished_s"]
            if finished == until and not launch_at_bound:
                return
            worker["status"] = "completed"
            completed.append(worker)
            worker = None
            if pending is not None:
                worker, pending = launch(pending, finished), None

    for at, batch in groupby(events, key=lambda item: item[0]):
        if at > end:
            for _, event, payload in batch:
                if event == 1:
                    payload["status"] = "submitted_after_window"
                    audit.append(payload)
            continue
        advance(at, launch_at_bound=False)
        for _, event, payload in batch:
            if event == 0:
                current_epoch = payload["shot_epoch"]
                if pending is not None:
                    pending.update(status="cut_reset", discarded_s=at)
                    pending = None
                continue

            audit.append(payload)
            if payload["source_shot_epoch"] != current_epoch:
                payload.update(status="stale_submission", discarded_s=at)
                continue
            if newest_frame is not None and payload["source_frame"] <= newest_frame:
                payload.update(status="superseded_submission", discarded_s=at)
                continue
            newest_frame = payload["source_frame"]
            if pending is not None:
                pending.update(status="replaced", discarded_s=at)
            pending = payload
        if worker is None and pending is not None:
            worker, pending = launch(pending, at), None
        advance(at, launch_at_bound=True)

    advance(end, launch_at_bound=False)
    if pending is not None:
        pending.update(status="window_ended", discarded_s=end)
    if worker is not None:
        worker["status"] = "completed"
        completed.append(worker)
    return completed, audit


def replay_async(frames, max_age_s=.75, iou_min=.5, *, end_time_s=None):
    """Return detector snapshots, naive and guarded review, and an offline archive.

    Each input capture has a frame number, video time in seconds, shot ID and detector
    boxes. An optional job carries a detector box, measured worker seconds and a
    classification label. Its submission defaults to capture time, or supply ready_s
    for a later detector-ready time. The policy only runs a submitted job or the
    freshest pending replacement and drops pending work at a cut or window end.
    Current records keep the original boxes. Source-only review requires the exact
    source frame, while guarded transfer also permits one unique current IoU match.
    """
    if not isfinite(max_age_s) or not isfinite(iou_min) or max_age_s < 0 or not 0 < iou_min <= 1:
        raise ValueError("Invalid source age or IoU threshold")
    captures, events, end = _inputs(frames, end_time_s)
    archive, jobs = _queue(events, end)
    capture_times = [row["time_s"] for row in captures]
    for reply in archive:
        arrived = reply["finished_s"]
        current = captures[bisect_right(capture_times, arrived + EPSILON) - 1]
        age = arrived - reply["source_time_s"]
        within = arrived <= end + EPSILON
        reply.update(
            arrival_age_s=age,
            arrived_in_window=within,
            arrival_fresh=age <= max_age_s + EPSILON,
            arrival_same_shot=within and reply["source_shot_epoch"] == current["shot_epoch"],
            source_frame_still_current_at_arrival=within and reply["source_frame"] == current["frame"],
        )

    rows, cursor, latest = [], 0, None
    for row in captures:
        while cursor < len(archive) and archive[cursor]["finished_s"] <= row["time_s"] + EPSILON:
            latest = archive[cursor]
            cursor += 1
        snapshot = {**row, "naive": None, "source_only": None, "guarded": None, "guard_reason": "no_reply"}
        if latest is not None:
            if latest["label"] is None:
                snapshot["guard_reason"] = "no_label"
            else:
                snapshot["naive"] = latest
                age = row["time_s"] - latest["source_time_s"]
                if latest["source_shot_epoch"] != row["shot_epoch"]:
                    snapshot["guard_reason"] = "crossed_cut"
                elif age > max_age_s + EPSILON:
                    snapshot["guard_reason"] = "source_expired"
                else:
                    if latest["source_frame"] == row["frame"]:
                        snapshot["source_only"] = latest
                    agrees = [box for box in row["boxes"] if _iou(box, latest["source_box"]) >= iou_min]
                    if len(agrees) == 1:
                        snapshot["guarded"] = {**latest, "current_box": agrees[0]}
                        snapshot["guard_reason"] = "unique_current_agreement"
                    else:
                        snapshot["guard_reason"] = "ambiguous_current_agreement" if agrees else "no_current_agreement"
        rows.append(snapshot)

    counts = {"submitted": len(jobs), "completed": len(archive),
              "completed_in_window": sum(reply["arrived_in_window"] for reply in archive),
              "fresh_same_shot_at_arrival": sum(reply["arrival_fresh"] and reply["arrival_same_shot"]
                                                for reply in archive),
              "same_source_frame_at_arrival": sum(reply["source_frame_still_current_at_arrival"]
                                                   for reply in archive),
              "naive_labeled_frames": sum(row["naive"] is not None for row in rows),
              "source_only_labeled_frames": sum(row["source_only"] is not None for row in rows),
              "guarded_labeled_frames": sum(row["guarded"] is not None for row in rows),
              "discard_reasons": dict(Counter(job["status"] for job in jobs if job["status"] != "completed"))}
    return {"frames": rows, "archive": archive, "jobs": jobs, "counts": counts}
