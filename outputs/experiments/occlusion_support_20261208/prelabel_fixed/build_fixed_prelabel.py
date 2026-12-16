"""Rebuild visually preselected and annotated fixed-camera examples from the original media."""
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CASES = {
    "BV1ux411g7tW": {
        "camera": "F8616–F8631、F9006–F9021、F9335–F9360 各对中目测固定物位置不变。F9590 是固定广角，F9620 是切换后的固定特写，板的原坐标失效。",
        "cases": [
            {"frame": 8631, "history_frame": 8616, "case_type": "knife_occluded_direct",
             "relation": "direct", "food": "刀下同一堆正在切的碎蒜",
             "board": [0, 225, 852, 480], "target": [421, 351, 648, 419],
             "support": [488, 394, 582, 418], "prior_board": [0, 223, 852, 480],
             "same_shot": True, "same_board": True,
             "observation": "板面上可见的同一堆碎蒜被刀刃挡住一部分，余下部分在木板面。独立粘在刀上且高于蒜堆的碎屑未作为目标。",
             "prior_observation": "同一工作台特写，先前碎蒜堆露出较多，刀沿更高。案板左边缘和背景柜把手不移动。"},
            {"frame": 9021, "history_frame": 9006, "case_type": "shallow_dish_over_board",
             "relation": "container_over_board", "food": "木案板上的白色浅碟内的碎蒜",
             "board": [0, 107, 852, 480], "target": [456, 302, 678, 358],
             "support": [510, 327, 638, 357], "container": [445, 251, 770, 430],
             "prior_board": [0, 108, 852, 480], "same_shot": True, "same_board": True,
             "observation": "左侧裸板有少量另一组蒜屑。目标蒜堆明确位于浅碟内部，碟底接触木板，碟沿和板表面皆可见。",
             "prior_observation": "同一浅碟与木板位置保持一致。刀正在递送少量碎蒜，入镜目标取碟里已有食材。"},
            {"frame": 9360, "history_frame": 9335, "case_type": "shallow_dish_beside_board",
             "relation": "container_beside_board", "food": "板前浅碟内近底部的淡黄碎蒜",
             "board": [260, 395, 497, 465], "target": [331, 461, 353, 471],
             "support": [333, 467, 351, 472], "container": [319, 453, 371, 479],
             "prior_board": [260, 395, 497, 465], "same_shot": True, "same_board": True,
             "observation": "广角下木板前方可见白色浅碟和其中少量浅黄碎蒜。原帧下沿处的浅碟底接触台面，与木板前侧有间隙。左边小陶碗中的蒜皮另计。",
             "prior_observation": "同一固定广角，浅碟已在木板前的台面。手经过板面，柜体、板角、碟和其下方投影位置一致。"},
            {"frame": 9620, "history_frame": 9590, "case_type": "direct_after_edited_cut",
             "relation": "direct", "food": "固定特写中的整个深绿甜椒",
             "board": [0, 96, 852, 480], "target": [264, 71, 623, 399],
             "support": [340, 374, 520, 399], "prior_board": [260, 395, 497, 465],
             "same_shot": False, "same_board": False,
             "observation": "案板上绿椒底部贴板。投影上部延伸到案板后缘以上。剪辑前的绿椒由手举着，不能沿用旧镜头位置。",
             "prior_observation": "前一固定广角。F9610 附近出现双画面叠化，F9620 切到特写。历史板与当前板很可能是同一实体，但旧框图像位置和旧支撑状态均不适用。"},
        ],
    },
    "BV1pq4y147jk": {
        "camera": "固定俯拍构图。F2535–F2565 和 F2895–F2928 内不锈钢边缘、白盘、案板划痕与板角一致。人手与刀移动。",
        "cases": [
            {"frame": 2565, "history_frame": 2535, "case_type": "cleaver_partial_occlusion",
             "relation": "direct", "food": "大刀前方的单块棱柱状胡萝卜",
             "board": [215, 136, 1280, 720], "target": [699, 291, 950, 488],
             "support": [755, 408, 912, 483], "prior_board": [214, 138, 1280, 720],
             "same_shot": True, "same_board": True,
             "observation": "刀身紧贴胡萝卜后侧，遮住菜块后下方，但前下棱和案板连续接触可见，右侧独立菜块群不计入。",
             "prior_observation": "相同钢台前沿、案板边角和划痕，刀遮挡形状略变。同一胡萝卜仍平放于板上。"},
            {"frame": 2928, "history_frame": 2895, "case_type": "hand_held_over_board",
             "relation": "off_board", "food": "左侧画面中心手持悬空的棱柱状胡萝卜",
             "board": [242, 126, 1280, 720], "target": [641, 192, 914, 416],
             "support": None, "prior_board": [242, 126, 1280, 720],
             "same_shot": True, "same_board": True,
             "observation": "手握目标一端，胡萝卜全体离板，下方沿连续帧可见分离影子。右侧另有贴板胡萝卜块，与本条目标分开。目标框和案板框重叠并不能证明触板。",
             "prior_observation": "目标由手在 F2924 起从上方递入。F2895 可清楚看到同一张板以及稳定白盘和划痕。本条 same_board_support 只表示旧板仍处于同一工作区，不表示手持食材仍由它承托。"},
        ],
    }
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def consume(cap, frame):
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, pixels = cap.read()
    assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == frame + 1
    return pixels, hashlib.sha256(pixels.tobytes()).hexdigest()


def mark_image(pixels, boxes):
    image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for roi, color in boxes:
        if roi is not None:
            draw.rectangle(roi, outline=color, width=3)
    return ImageOps.contain(image, (525, 300), Image.Resampling.LANCZOS)


def build():
    sources, labels = {}, []
    for video_id, spec in CASES.items():
        path = next((ROOT / "待导入视频").glob(f"*{video_id}*.mp4"))
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened()
        width, height = int(cap.get(3)), int(cap.get(4))
        fps = cap.get(cv2.CAP_PROP_FPS)
        assert fps > 0
        evidence = f"{video_id}_fixed_pairs.jpg"
        sources[video_id] = {
            "source_id": video_id,
            "source_url": f"https://www.bilibili.com/video/{video_id}/",
            "project_relative_path": path.relative_to(ROOT).as_posix(),
            "source_sha256": sha(path),
            "camera_in_reviewed_interval": "fixed",
            "camera_evidence": spec["camera"],
            "fps": fps,
            "native_wh": [width, height],
            "candidate_frames_reviewed": sorted({case[k] for case in spec["cases"] for k in ("frame", "history_frame")}),
            "evidence": evidence,
        }
        panel = Image.new("RGB", (1070, len(spec["cases"]) * 331), "#20262e")
        draw = ImageDraw.Draw(panel)
        try:
            for index, case in enumerate(spec["cases"]):
                frame, prior = case["frame"], case["history_frame"]
                age = (frame - prior) / fps
                assert 0.3 <= age <= 1.5
                for name in ("board", "target", "support", "prior_board", "container"):
                    box = case.get(name)
                    if box is not None:
                        assert 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height, (video_id, frame, name)
                pixels_current, hash_current = consume(cap, frame)
                pixels_prior, hash_prior = consume(cap, prior)
                label = {
                    "label_id": f"{video_id}-f{frame}-t1",
                    "source_id": video_id,
                    "source_frame": frame,
                    "seconds_from_frame_over_nominal_fps": round(frame / fps, 6),
                    "decoded_bgr_sha256": hash_current,
                    "camera_in_reviewed_interval": "fixed",
                    "target_food_group": case["food"],
                    "relation": case["relation"],
                    "case_type": case["case_type"],
                    "visible_board_roi_xyxy": case["board"],
                    "target_food_roi_xyxy": case["target"],
                    "manual_support_roi_xyxy": case["support"],
                    "manual_container_roi_xyxy": case.get("container"),
                    "evidence": evidence,
                    "observation": case["observation"],
                    "history": {"source_frame": prior, "decoded_bgr_sha256": hash_prior,
                                "same_shot": case["same_shot"], "same_board_support": case["same_board"],
                                "visible_board_roi_xyxy": case["prior_board"],
                                "observation": case["prior_observation"]},
                }
                labels.append(label)
                position = index * 331
                mark_current = mark_image(pixels_current, (
                    (case["board"], "#64b9ff"), (case["target"], "#ffd553"),
                    (case.get("container"), "#c893ff"), (case["support"], "#27db93")
                ))
                mark_prior = mark_image(pixels_prior, ((case["prior_board"], "#64b9ff"),))
                panel.paste(mark_prior, (4, position + 27))
                panel.paste(mark_current, (538, position + 27))
                draw.text((5, position + 5), f"{video_id}  PRIOR F{prior}  {age:.3f}s ago", fill="white")
                draw.text((538, position + 5), f"CURRENT F{frame}   {case['relation']}   (blue board, yellow food, mint support, violet container)", fill="white")
        finally:
            cap.release()
        panel.save(HERE / evidence, quality=91)
    artifact = {
        "format": "board-misuse/contact-support-prelabel-v1",
        "protocol": {
            "annotation_order": "Selected and annotated visually before inspecting model predictions.",
            "scope": "Purposive fixed-shot sample. One group marked per frame; same-source shots may share the same cooking procedure.",
            "frame_numbering": "Zero-based OpenCV frame numbers; BGR SHA256.",
            "history": "same_board_support means the historical board is still the same stationary support in current image coordinates; it does not imply the target food touches it.",
            "geometry": "Native XYXY boxes tightly containing visible food group, visible board, and directly visible portion of the food/support interface. The latter is null on suspended food.",
        },
        "sources": sources,
        "counts": {"frames": len(labels), "labels": len(labels), "sources": len(sources)},
        "labels": labels,
    }
    path = HERE / "source_contact_truth.json"
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path.name}: {len(labels)} locked fixed-camera anchors from {len(sources)} videos")


if __name__ == "__main__":
    build()
