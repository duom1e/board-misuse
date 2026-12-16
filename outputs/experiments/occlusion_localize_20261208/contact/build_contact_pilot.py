"""Build read-only, human-reviewed food contact labels and geometric baselines."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import cv2
from PIL import Image, ImageDraw

# Candidate thumbnails were reviewed from the native video with model outputs hidden.
# Boxes below are manually estimated in the top-left-relative thumbnail coordinates.
# The builder maps them back to zero-based, half-open native-frame xyxy coordinates.
SOURCES = {
    "BV14W4y1T7LC": (
        "fixed", [1200, 1440, 1680, 1740, 1800],
        "outputs/experiments/occlusion_sustained_20261208/label_review/sustained_anchor_labels.json",
    ),
    "BV1UALG6XEPE": (
        "moving_egocentric", [3720, 3840, 3960, 4080, 4098],
        "outputs/experiments/occlusion_sustained_20261208/label_review/sustained_anchor_labels.json",
    ),
    "BV1hK411u73L": (
        "nearly_fixed_closeup", [10140, 10176, 10380, 10464],
        "outputs/experiments/occlusion_exit_20261206/transfer/steel_bowl_board_presence.json",
    ),
    "BV1wS4y1T78o": (
        "moving_closeup", [2280, 2325, 2340, 2400],
        "outputs/experiments/occlusion_exit_20261206/annotations/exit_windows_labels.json",
    ),
    "BV1nm4y1Z7qs": (
        "reframed_closeup", [2550, 2586, 2622, 2652, 2670],
        "outputs/experiments/occlusion_exit_20261206/frame_manifest.json",
    ),
}

FIXED_BOARD = (176, 138, 407, 261)
STEEL_BOARD = (0, 0, 610, 343)
POTATO_BOARD = (213, 101, 546, 343)

DIRECT = "direct"
ON_BOARD_CONTAINER = "container_over_board"
ADJACENT_CONTAINER = "container_beside_board"
OUTSIDE_VIEW = "container_board_out_of_view"
UNKNOWN = "unknown"
NO_TARGET = "no_target"

# source, frame, numeric target, food group, relation, board ROI, target ROI, observation
REVIEW = [
    ("BV14W4y1T7LC", 1200, 1, "案板中右侧的一组青椒", DIRECT, FIXED_BOARD, (280, 203, 381, 270),
     "青椒沿木板表面散开，持刀手和另一只手正在案板上切配。"),
    ("BV14W4y1T7LC", 1440, 1, "刀刃左边的红椒碎", DIRECT, FIXED_BOARD, (279, 157, 319, 201),
     "红椒碎贴着可见的板面，左侧另外一个食物盒不属于本对象。"),
    ("BV14W4y1T7LC", 1680, 1, "红篮内的青椒", ON_BOARD_CONTAINER, FIXED_BOARD, (270, 135, 383, 198),
     "红篮位于木板上，篮壁和底部隔开案板与篮内青椒。"),
    ("BV14W4y1T7LC", 1740, 1, "红篮内的青椒", ON_BOARD_CONTAINER, FIXED_BOARD, (264, 136, 376, 198),
     "篮沿仍可见，目标指篮内青椒，人物手中的白篮另计。"),
    ("BV14W4y1T7LC", 1800, 1, "未定义", NO_TARGET, FIXED_BOARD, None,
     "红篮已移开，剩余碎屑没有单独标对象。"),
    ("BV1UALG6XEPE", 3720, 1, "板中心偏左的切块", DIRECT, (52, 69, 419, 342), (92, 134, 258, 211),
     "数块猪肉与板面相接，手持刀刃旁的食材不属于本对象。"),
    ("BV1UALG6XEPE", 3720, 2, "左侧白篮里的整段肉", ADJACENT_CONTAINER, (52, 69, 419, 342), (0, 92, 74, 245),
     "与直接接触的切块同一帧，左侧肉段由案板旁的白篮承托。"),
    ("BV1UALG6XEPE", 3840, 1, "左手托住的中央肉块", UNKNOWN, (165, 68, 466, 323), (217, 124, 377, 221),
     "手掌和案板重叠，肉块底面被手挡住，单帧无法确认是否接触。"),
    ("BV1UALG6XEPE", 3960, 1, "案板左上方的肉块", DIRECT, (164, 31, 455, 286), (184, 62, 267, 131),
     "切块由板面直接支撑，手和刀局部遮住中部。"),
    ("BV1UALG6XEPE", 3960, 2, "右侧白篮里的肉块", ADJACENT_CONTAINER, (164, 31, 455, 286), (429, 54, 606, 221),
     "同帧同类食材分在板面和右侧白篮两处，此对象仅选篮内部分。"),
    ("BV1UALG6XEPE", 4080, 1, "手掌与刀刃间的中央肉块", UNKNOWN, (157, 50, 465, 322), (247, 91, 311, 173),
     "接触界面被手和刀挡住，不能根据案板框重叠确定。"),
    ("BV1hK411u73L", 10140, 1, "未定义", NO_TARGET, STEEL_BOARD, None,
     "钢盆入镜前的同镜头木案板画面。"),
    ("BV1hK411u73L", 10176, 1, "钢盆中的鸡块", ON_BOARD_CONTAINER, STEEL_BOARD, (146, 5, 460, 256),
     "鸡块由盆隔开，盆在案板上方，底部是否已放平不改变此标签。"),
    ("BV1hK411u73L", 10380, 1, "钢盆中的鸡块", ON_BOARD_CONTAINER, STEEL_BOARD, (135, 10, 454, 287),
     "手在盆口挑动鸡块，目标限定为盆内鸡块群，案板边缘出画。"),
    ("BV1hK411u73L", 10464, 1, "钢盆中的鸡块", ON_BOARD_CONTAINER, STEEL_BOARD, (124, 0, 509, 310),
     "盆壁清楚可见，两手握盆沿，目标鸡块仍由钢盆隔开。"),
    ("BV1wS4y1T78o", 2280, 1, "右侧钢盘中的鱼片", ADJACENT_CONTAINER, (0, 2, 193, 341), (264, 129, 485, 272),
     "左侧木板与承托鱼片的钢盘之间有可见边界。"),
    ("BV1wS4y1T78o", 2325, 1, "近景钢盘中的鱼片", OUTSIDE_VIEW, None, (79, 16, 535, 306),
     "近景显示鱼片处于盘内，画面没有可定位的案板。"),
    ("BV1nm4y1Z7qs", 2550, 1, "绿色案板中部的土豆丝", DIRECT, POTATO_BOARD, (247, 147, 502, 276),
     "目标是已经落在绿色板面上的土豆丝，手和刀边上的食材不参与标签。"),
    ("BV1nm4y1Z7qs", 2586, 1, "绿色案板右侧的土豆丝", DIRECT, POTATO_BOARD, (319, 147, 499, 258),
     "手和刀集中于左边，右侧目标土豆丝与板面接触清楚。"),
    ("BV1nm4y1Z7qs", 2622, 1, "手内正被收拢的土豆丝束", UNKNOWN, (93, 0, 610, 343), (187, 26, 433, 272),
     "束的底部被手和运动模糊遮住，散落土豆丝没有并入此对象。"),
    ("BV1nm4y1Z7qs", 2670, 1, "透明周转盒内的土豆丝", OUTSIDE_VIEW, None, (171, 22, 610, 343),
     "土豆丝浸在盒内，案板出画，不能用于同画面接触判断对照。"),
]


def digest_file(path):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def to_native(box, thumbnail_size, native_size):
    if box is None:
        return None
    result = []
    for i, pixel in enumerate(box):
        axis = i % 2
        native = native_size[axis]
        result.append(min(native, max(0, round(pixel * native / thumbnail_size[axis]))))
    x1, y1, x2, y2 = result
    assert x1 < x2 and y1 < y2
    return result


def capture_source(root, output, source_id, camera, sampled_frames, prior_review):
    source, = (root / "待导入视频").glob(f"*{source_id}*.mp4")
    capture = cv2.VideoCapture(str(source))
    media_sha = digest_file(source)
    fps = capture.get(cv2.CAP_PROP_FPS)
    assert capture.isOpened() and fps > 0, source
    page = Image.new("RGB", (1240, ((len(sampled_frames) + 1) // 2) * 380), color=(25, 28, 33))
    draw = ImageDraw.Draw(page)
    frames = {}
    for index, frame in enumerate(sampled_frames):
        assert capture.set(cv2.CAP_PROP_POS_FRAMES, frame), (source_id, frame)
        ok, pixels = capture.read()
        assert ok and int(capture.get(cv2.CAP_PROP_POS_FRAMES)) == frame + 1
        bgr_sha = sha256(pixels.tobytes()).hexdigest()
        image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        dimensions = image.size
        image.thumbnail((610, 351))
        frames[frame] = (bgr_sha, dimensions, image.size)
        x = (index % 2) * 620 + 4
        y = (index // 2) * 380 + 4
        page.paste(image, (x, y))
        draw.text((x + 8, y + 354), f"{source_id} | F{frame} | {frame / fps:.3f}s", fill="white")
    capture.release()
    evidence = f"review_{source_id}.jpg"
    page.save(output / evidence, quality=90)
    provenance = {
        "source_id": source_id,
        "source_url": f"https://www.bilibili.com/video/{source_id}/",
        "project_relative_path": source.relative_to(root).as_posix(),
        "source_sha256": media_sha,
        "camera_in_reviewed_interval": camera,
        "fps": fps,
        "native_wh": dimensions,
        "candidate_frames_reviewed": sampled_frames,
        "prior_candidate_provenance": prior_review,
        "evidence": evidence,
    }
    return provenance, frames


def fraction_over_board(board, food):
    x1, y1, x2, y2 = food
    intersection = max(0, min(board[2], x2) - max(board[0], x1)) * max(
        0, min(board[3], y2) - max(board[1], y1)
    )
    return intersection / ((x2 - x1) * (y2 - y1))


def food_center_in_board(board, food):
    x = (food[0] + food[2]) / 2
    y = (food[1] + food[3]) / 2
    return board[0] <= x < board[2] and board[1] <= y < board[3]


def geometric_baseline(labels):
    cases = []
    for label in labels:
        if label["relation"] not in {DIRECT, ON_BOARD_CONTAINER, ADJACENT_CONTAINER}:
            continue
        board = label["visible_board_roi_xyxy"]
        food = label["target_food_roi_xyxy"]
        area_ratio = fraction_over_board(board, food)
        cases.append({
            "label_id": label["label_id"],
            "source_id": label["source_id"],
            "relation": label["relation"],
            "ground_truth_contact": label["relation"] == DIRECT,
            "food_center_in_board_roi": food_center_in_board(board, food),
            "food_box_fraction_in_board_roi": round(area_ratio, 6),
            "at_least_half_food_box_in_board_roi": area_ratio >= 0.5,
        })
    rules = ("food_center_in_board_roi", "at_least_half_food_box_in_board_roi")
    scopes = {"all_sources": cases}
    scopes.update({
        source_id: [case for case in cases if case["source_id"] == source_id]
        for source_id in SOURCES
    })
    metrics = {}
    for scope, items in scopes.items():
        metrics[scope] = {}
        for rule in rules:
            counts = {field: 0 for field in ("tp", "fp", "tn", "fn")}
            for case in items:
                actual = case["ground_truth_contact"]
                predicted = case[rule]
                field = ("tp" if predicted else "fn") if actual else ("fp" if predicted else "tn")
                counts[field] += 1
            metrics[scope][rule] = counts
    return {
        "format": "board-misuse/contact-geometric-baseline-v1",
        "protocol": (
            "Spatial proxy test using manually estimated rectangles, not detector output. "
            "The 50% rule refers to fraction of the food box and is not IoU. "
            "No-target, unknown, and no-board-in-view cases are excluded. No tuning."
        ),
        "metrics": metrics,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--root", type=Path, default=here.parents[3])
    parser.add_argument("--output", type=Path, default=here)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source_records = {}
    native_frames = {}
    for source_id, (camera, frames, prior_review) in SOURCES.items():
        provenance, native = capture_source(
            args.root, args.output, source_id, camera, frames, prior_review
        )
        source_records[source_id] = provenance
        native_frames[source_id] = native

    labels = []
    for source_id, frame, target, group, relation, board, food, observation in REVIEW:
        record = source_records[source_id]
        bgr_sha, dimensions, thumbnail_size = native_frames[source_id][frame]
        labels.append({
            "label_id": f"{source_id}-f{frame}-t{target}",
            "source_id": source_id,
            "source_frame": frame,
            "seconds_from_frame_over_nominal_fps": round(frame / record["fps"], 6),
            "decoded_bgr_sha256": bgr_sha,
            "target_food_group": group,
            "relation": relation,
            "visible_board_roi_xyxy": to_native(board, thumbnail_size, dimensions),
            "target_food_roi_xyxy": to_native(food, thumbnail_size, dimensions),
            "evidence": record["evidence"],
            "observation": observation,
        })

    label_ids = {label["label_id"] for label in labels}
    assert len(label_ids) == len(labels)
    sources_with_labels = {label["source_id"] for label in labels}
    output = {
        "format": "board-misuse/source-contact-truth-pilot-v1",
        "protocol": {
            "unit": "A visually identified food group and same-frame board, or a marked control.",
            "review": "Purposive manually reviewed project footage, with model predictions hidden.",
            "frame_numbering": "Zero-based decoded frame number. Time is an approximate display aid.",
            "coordinate_convention": "Approximate visible xyxy ROI in native pixels, half-open right and bottom.",
            "limitations": (
                "A single visual review of known project sources. Exact frames only. "
                "No training label or independent evaluation claim. No site-specific misuse labels."
            ),
            "relations": {
                DIRECT: "The selected food directly touches the cutting board.",
                ON_BOARD_CONTAINER: "A visible container separates the selected food from the board below it.",
                ADJACENT_CONTAINER: "A visible container holds the selected food next to the board.",
                OUTSIDE_VIEW: "The target is clearly in a container. No annotatable board is in view.",
                UNKNOWN: "The visual evidence is insufficient to decide the selected group's contact.",
                NO_TARGET: "No food group was selected on the marked control frame.",
            },
        },
        "sources": source_records,
        "counts": {
            "sources": len(sources_with_labels),
            "reviewed_candidates": sum(
                len(record["candidate_frames_reviewed"]) for record in source_records.values()
            ),
            "annotated_native_frames": len({(label["source_id"], label["source_frame"]) for label in labels}),
            "annotated_target_rows_including_controls": len(labels),
            "relation_counts": dict(Counter(label["relation"] for label in labels)),
        },
        "labels": labels,
    }
    baseline = geometric_baseline(labels)
    for file_name, data in {
        "source_contact_truth.json": output,
        "spatial_baseline.json": baseline,
    }.items():
        (args.output / file_name).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(output["counts"], ensure_ascii=False, indent=2))
    print(json.dumps(baseline["metrics"]["all_sources"], indent=2))


if __name__ == "__main__":
    main()
