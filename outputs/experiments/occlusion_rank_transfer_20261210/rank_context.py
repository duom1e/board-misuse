"""Order an equal-budget queue and flag extent-matched non-food regions."""

from itertools import zip_longest
from math import isfinite

CONFIDENCE_MINIMUM = 0.05
PER_MODEL_LIMIT = 3
DEDUP_IOU = 0.50
CONTEXT_IOU = 0.72
CONTEXT_MUTUAL_COVERAGE = 0.80
MAX_CONTEXT_AREA_FRACTION = 0.60
MAX_CONTEXT_SHORT_SIDE_FRACTION = 0.85
MODEL_PRIORITY = ("foodseg", "vegetable", "food_type")


def measure_overlap(first, second):
    """Return IoU and fractions of each box covered by their intersection."""
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    shared = width * height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return shared / (first_area + second_area - shared), shared / first_area, shared / second_area


def valid_box(box):
    return (
        isinstance(box, (tuple, list))
        and len(box) == 4
        and all(isinstance(value, (int, float)) and isfinite(value) for value in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def detector_queues(pools):
    priority = [model for model in MODEL_PRIORITY if model in pools]
    priority.extend(sorted(set(pools) - set(priority)))
    queues = []
    for model in priority:
        ranked = sorted(
            (row for row in pools[model]
             if isfinite(row["score"]) and row["score"] >= CONFIDENCE_MINIMUM and valid_box(row["box"])),
            key=lambda row: row["score"],
            reverse=True,
        )
        queues.append([
            {**row, "box": list(row["box"]), "model": model, "within_model_rank": rank}
            for rank, row in enumerate(ranked[:PER_MODEL_LIMIT], start=1)
        ])
    return queues


def merge_candidates(queues):
    """Keep interleaved representatives and record distinct corroborating detectors."""
    groups = []
    for alternatives in zip_longest(*queues):
        for proposal in alternatives:
            if proposal is None:
                continue
            compatible = [
                (measure_overlap(proposal["box"], group["proposal"]["box"])[0], group)
                for group in groups
            ]
            iou, representative = max(compatible, key=lambda edge: edge[0], default=(0.0, None))
            support = {
                "model": proposal["model"],
                "score": proposal["score"],
                "within_model_rank": proposal["within_model_rank"],
            }
            if representative is not None and iou >= DEDUP_IOU:
                representative["support"].setdefault(proposal["model"], {**support, "iou": iou})
            else:
                groups.append({
                    "proposal": proposal,
                    "support": {proposal["model"]: {**support, "iou": 1.0}},
                })
    return groups


def eligible_context(contexts):
    if not contexts:
        return []
    image_size = contexts.get("image_size")
    if image_size is not None:
        width, height = image_size
        if width <= 0 or height <= 0:
            raise ValueError("Expected positive width and height for image_size")

    regions = []
    for category in ("boards", "containers"):
        for index, box in enumerate(contexts.get(category, ()) or ()):
            if not valid_box(box):
                continue
            if image_size is not None:
                bw, bh = box[2] - box[0], box[3] - box[1]
                if bw * bh >= MAX_CONTEXT_AREA_FRACTION * width * height:
                    continue
                if min(bw, bh) >= MAX_CONTEXT_SHORT_SIDE_FRACTION * min(width, height):
                    continue
            regions.append((category, index, box))
    return regions


def shape_flags(candidate, context_regions):
    matches = []
    for category, index, region in context_regions:
        iou, candidate_covered, region_covered = measure_overlap(candidate, region)
        if iou >= CONTEXT_IOU and min(candidate_covered, region_covered) >= CONTEXT_MUTUAL_COVERAGE:
            matches.append({
                "region": category,
                "context_index": index,
                "iou": iou,
                "candidate_covered": candidate_covered,
                "context_covered": region_covered,
            })
    return matches


def rank_candidates(pools, contexts=None, *, mode="context"):
    """Return all bounded, deduplicated candidates in audit order.

    Confidence interleaves each model's top three. Agreement gives deduplicated
    candidates supported by more detector types priority and preserves original
    interleave order for ties. Context adds conservative extent-match veto flags
    without altering agreement order. To preserve the budget, choose top K
    before vetoing any flagged candidates.
    """
    if mode not in {"confidence", "agreement", "context"}:
        raise ValueError(f"Unknown ranking mode: {mode!r}")
    groups = merge_candidates(detector_queues(pools))
    if mode != "confidence":
        groups.sort(key=lambda group: -len(group["support"]))
    context_regions = eligible_context(contexts) if mode == "context" else []
    selected = []
    for group in groups:
        proposal = group["proposal"]
        matches = shape_flags(proposal["box"], context_regions)
        selected.append({
            **proposal,
            "filtered": bool(matches),
            "trace": {
                "support": list(group["support"].values()),
                "support_count": len(group["support"]),
                "extent_matches": matches,
            },
        })
    return selected
