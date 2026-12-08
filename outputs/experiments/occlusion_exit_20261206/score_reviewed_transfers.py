"""Evaluate frozen framewise YOLO on the independent video reviews."""
import json

from prepare_exit_frames import OUT, digest, write
from replay_qwen_exit import area, iou
from scene_exit_evidence import read


def main():
    predictions = OUT/"frozen_yolo_exit.json"
    annotations = OUT/"annotations/exit_windows_labels.json"
    steel_labels = OUT/"transfer/steel_bowl_board_presence.json"
    inputs = read(predictions)
    labels = {row["id"]: row for row in read(annotations)["cases"]}
    steel = read(steel_labels)
    mapping = {"green": labels["mobile_pan"], "wood": labels["mobile_hard_cut"],
               "fish": labels["mobile_pan_return"], "steel": steel}
    results = {}
    for method, run in inputs["models"].items():
        by_case = {}
        for case, details in run["clips"].items():
            ref = mapping[case]
            assert ref["source_sha256"] == details["video_sha256"]
            predicted = {row["frame"]:row["boxes"] for row in details["rows"]}
            raw = []
            for row in ref["labels"]:
                f = row["frame"]
                if f not in predicted:
                    continue
                for conf in (.25, .05):
                    plausible = [b["xyxy"] for b in predicted[f]
                                 if b["score"] >= conf and area(b["xyxy"]) < .6*details["w"]*details["h"]]
                    box = row.get("visible_bounding_box_xyxy")
                    best = max((iou(b, box) for b in plausible), default=0) if box is not None else None
                    raw.append(dict(frame=f, state=row["state"], condition=row.get("condition"), conf=conf,
                                    any_ge_conf=any(b["score"]>=conf for b in predicted[f]),
                                    has_size_filtered_candidate=bool(plausible), iou=best))
            groups = {}
            for conf in (.25,.05):
                counts = {}
                for row in raw:
                    if row["conf"] != conf:
                        continue
                    key = row["condition"] or row["state"]
                    if case=="fish" and row["state"]=="present" and row["frame"]>=2409:
                        key = "present_after_reentry"
                    group = counts.setdefault(key, {"n":0,"any":0,"size_filtered":0,"gt_geometry_frames":0,"iou50":0})
                    group["n"] += 1
                    group["any"] += row["any_ge_conf"]
                    group["size_filtered"] += row["has_size_filtered_candidate"]
                    group["gt_geometry_frames"] += row["iou"] is not None
                    group["iou50"] += row["iou"] is not None and row["iou"]>=.5
                groups[str(conf)] = counts
            by_case[case] = {"groups":groups, "frames":raw}
        results[method] = by_case
    write(OUT/"reviewed_transfer_scores.json", {"input_sha256":{p.name:digest(p) for p in (predictions,annotations,steel_labels)},
          "notes":"Post-hoc .05 exploration; geometry excludes absent or boxes without sufficiently reliable visible references; steel is presence-only.",
          "results":results})
    for m, case in results.items():
        print(m)
        for key, value in case.items():
            print(key, value["groups"]["0.25"])


if __name__ == "__main__":
    main()
