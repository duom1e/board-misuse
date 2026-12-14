"""Replay current-only support on prior cached contact development data, with fixed matching."""
from collections import Counter, defaultdict
from run_support import HERE, PRIOR, PROTOCOL, QWEN, SCORED, match, outcome, read, sha, write
from support_rules import local_support, locate, usable


def replay(labels_path, boxes_path, cfg):
    truth, model = read(labels_path), read(boxes_path)
    model_rows = {(r["case"], r["frame"]): r.get("pixel_boxes") for r in model["rows"]}
    by_frame = defaultdict(list)
    for label in truth["labels"]:
        if label.get("target_food_roi_xyxy"):
            by_frame[label["source_id"], label["source_frame"]].append(label)
    changes, counts = [], {"whole": Counter(), "local": Counter()}
    for key, labels in sorted(by_frame.items()):
        width, height = truth["sources"][key[0]]["native_wh"]
        regions = model_rows.get(key) or {"food": [], "boards": [], "containers": []}
        boards = [b for b in regions["boards"] if usable(b, width, height, cfg["current"])]
        containers = regions["containers"]
        foods = [{"box": b, "score": 1.} for b in regions["food"]]
        for label, assigned in zip(labels, match(labels, foods, "strict_iou"), strict=True):
            a = b = {"location": "missing_food"}
            if assigned:
                food = foods[assigned[0]]["box"]
                a, b = locate(food, boards, containers), local_support(food, boards, containers, cfg["local"])
            comparison = {"whole": outcome(label, a["location"]), "local": outcome(label, b["location"])}
            for method, value in comparison.items():
                counts[method][label["relation"] + ":" + value] += 1
                if label["relation"] in SCORED and label["relation"] != "container_board_out_of_view":
                    counts[method]["known_in_view:" + value] += 1
            if comparison["whole"] != comparison["local"]:
                changes.append({"source": key[0], "frame": key[1], "label_id": label["label_id"],
                                "relation": label["relation"], "old": a, "new": b, **comparison})
    return {"sources": sorted(truth["sources"]), "truth_sha256": sha(labels_path), "prediction_sha256": sha(boxes_path),
            "counts": counts, "changes": changes}


def main():
    cfg = read(PROTOCOL)
    previous = PRIOR.parent / "occlusion_contact_transfer_20261208"
    sets = {"first_contact": (QWEN / "contact/source_contact_truth.json", QWEN / "contact_qwen_predictions.json"),
            "transfer": (previous / "transfer_truth.json", previous / "transfer_qwen_predictions.json")}
    results = {group: replay(truth, model, cfg) for group, (truth, model) in sets.items()}
    write(HERE / "development_current_replay.json", {"protocol_sha256": sha(PROTOCOL),
          "scope": "Previously reviewed development sets; do not merge them into the held-away metrics.",
          "results": results})
    for group, result in results.items():
        for arm, value in result["counts"].items():
            print(group, arm, {k: v for k, v in value.items() if k.startswith("known_in_view:")})
        for row in result["changes"]:
            print("changed", row["label_id"], row["relation"], row["whole"], row["local"])


if __name__ == "__main__":
    main()
