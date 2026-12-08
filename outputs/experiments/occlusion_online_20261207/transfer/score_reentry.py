"""Join exact manual reentry labels to existing sparse Qwen and dense fish YOLO outputs."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path


OUTPUT = Path(__file__).resolve().parent
INPUT = OUTPUT.parents[1] / "occlusion_exit_20261206"
PROJECT = INPUT.parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    if b is None:
        return None
    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return common / (area(a) + area(b) - common)


def phase(label, boundary):
    if label["state"] != "present":
        return label["state"]
    if label["frame"] < boundary["first_certain_reentry"]:
        return "pre_exit_present"
    return "reentry_present"


def box_scores(box, reference, width, height):
    ratio = area(box) / (width * height)
    short = min(box[2] - box[0], box[3] - box[1]) / min(width, height)
    return dict(box=box, area_fraction=ratio, short_side_fraction=short, iou=iou(box, reference))


def counts(rows, boundary, fps):
    outcome = {}
    for name, selected in rows.items():
        by_group = defaultdict(list)
        for row in selected:
            by_group[row["phase"]].append(row)
        summary = {}
        for key, group in by_group.items():
            summary[key] = {
                "n": len(group),
                "output_frames": [row["frame"] for row in group if row["boxes"]],
                "localization_n": sum(row["label_box"] is not None for row in group),
                "iou50_frames": [row["frame"] for row in group if any(
                    b["iou"] is not None and b["iou"] >= .5 for b in row["boxes"])],
            }
        return_frames = summary.get("reentry_present", {}).get("iou50_frames", [])
        first = min(return_frames, default=None)
        summary["coverage"] = {"sampled_frames": len(selected)}
        summary["recovery"] = {"first_observed_valid_reentry_frame": first,
                               "after_first_certain_reentry_s": (first - boundary["first_certain_reentry"]) / fps if first else None,
                               "interpretation": "Discrete reviewed frames only. No result means no valid recovery observed in this scoring window."}
        outcome[name] = summary
    return outcome


def build_rows(outputs, labels, case):
    results = []
    for frame, raw in sorted(outputs.items()):
        label = labels[frame]
        ref = label["visible_bounding_box_xyxy"]
        boxes = [{**b, **box_scores(b["xyxy"], ref, case["width"], case["height"])} for b in raw]
        results.append(dict(frame=frame, phase=phase(label, case["boundary"]), label_box=ref,
                            truncated=label["edge_truncation"], boxes=boxes))
    return results


def verify_qwen(doc, manifest, manifest_path, manifest_key, source):
    assert doc["stage"] == "complete"
    assert doc["manifest_sha256"] == sha(manifest_path)
    group = manifest["sets"][manifest_key]
    assert group["source_sha256"] == source["source_sha256"]
    for item in group["keyframes"]:
        assert sha(INPUT / item["image"]) == item["image_sha256"]
    chosen = [row for row in doc["rows"] if row["case"] == manifest_key]
    assert [row["frame"] for row in chosen] == [item["frame"] for item in group["keyframes"]]
    assert all("parse_error" not in row for row in chosen)
    return {row["frame"]: [{"xyxy": b} for b in row["pixel_boxes"]["boards"]] for row in chosen}


def variant_rows(rows, gate):
    return [{**row, "boxes": [b for b in row["boxes"] if gate(b)]} for row in rows]


def main():
    labels_white = INPUT / "annotations/white_reentry_labels.json"
    labels_fish = INPUT / "annotations/exit_windows_labels.json"
    cases = {
        "white": read(labels_white)["cases"][0],
        "fish": next(x for x in read(labels_fish)["cases"] if x["id"] == "mobile_pan_return"),
    }
    qwen_files = {
        "white": ("white_return_qwen.json", "white_return_keyframes.json", "white_return"),
        "fish": ("supplement_qwen_predictions.json", "supplement_qwen_keyframes.json", "fish_return_review"),
    }
    paths = [labels_white, labels_fish, INPUT / "frozen_yolo_exit.json"]
    scored = {}
    for name, case in cases.items():
        assert case["source_sha256"] == sha(PROJECT / case["source"])
        labels = {row["frame"]: row for row in case["labels"]}
        prediction, manifest, key = qwen_files[name]
        prediction, manifest = INPUT / prediction, INPUT / manifest
        qwen = verify_qwen(read(prediction), read(manifest), manifest, key, case)
        paths += [prediction, manifest]
        raw_qwen = build_rows(qwen, labels, case)
        rows = {"qwen": raw_qwen, "qwen_area_under60": variant_rows(raw_qwen, lambda b: b["area_fraction"] < .6)}
        if name == "fish":
            for model, log in read(INPUT / "frozen_yolo_exit.json")["models"].items():
                clip = log["clips"]["fish"]
                assert clip["video_sha256"] == case["source_sha256"]
                raw_yolo = build_rows({row["frame"]: row["boxes"] for row in clip["rows"]}, labels, case)
                for conf in (.05, .25):
                    scope = f"yolo_{model}_{conf}"
                    rows[scope] = variant_rows(raw_yolo, lambda b: b["score"] >= conf)
                    rows[scope + "_area_under60"] = variant_rows(rows[scope], lambda b: b["area_fraction"] < .6)
                    rows[scope + "_short_side_under85"] = variant_rows(rows[scope], lambda b: b["short_side_fraction"] < .85)
        label_counts = defaultdict(list)
        for label in labels.values():
            label_counts[phase(label, case["boundary"])].append(label["frame"])
        scored[name] = {"source": case["source"], "source_sha256": case["source_sha256"],
                        "timing": case["boundary"], "labels_by_subtype": label_counts,
                        "metrics": counts(rows, case["boundary"], case["fps"]), "score_rows": rows}
    steel = [r for r in read(INPUT / "supplement_qwen_predictions.json")["rows"] if r["case"] == "real_steel_occluder_review"]
    scored["steel_area_sanity"] = [{"frame": r["frame"], "boxes": [box_scores(b, None, 1278, 720)
                                  for b in r["pixel_boxes"]["boards"]]} for r in steel]
    output = dict(provenance_sha256={p.relative_to(INPUT).as_posix(): sha(p) for p in paths},
                  scope="Development only. Use exact human labels; no interpolation of sparse VLM frames.",
                  results=scored)
    (OUTPUT / "reentry_review.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, case in scored.items():
        if "metrics" in case:
            print(key)
            for model, metrics in case["metrics"].items():
                print(model, {p: (m["n"], m["output_frames"], m["iou50_frames"]) for p, m in metrics.items()
                      if p not in ("coverage", "recovery")})


if __name__ == "__main__":
    main()
