"""视频级入口：逐帧判案板状态（present / uncertain / absent），并给出事件段。

为什么需要它：单帧工具（review_combined.analyze）只看一张图，
而"板什么时候在、什么时候不在"必须按时间轴看，且要能看出哪些帧是**降级**的（不确定）。

用法：
    python run_video_guard.py <视频路径> [--weights 权重] [--interval 1.0]
                               [--out 输出目录] [--imgsz 960]
                               [--smooth 3] [--min-segment 3]

输出：
    timeline.json   每帧：时间、是否有检测、短边比例、状态（含平滑前后）
    segments.json   连续状态合并后的段（起止时间、帧数、状态）
    summary.json    各状态帧数（原始/平滑后）、降级数、段数
    timeline.jpg    时间轴缩略图（绿=present、黄=uncertain、灰=absent）
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from board_food_review import file_sha256

BASE = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = BASE / 'training_runs' / 'board_neg15_v1' / 'weights' / 'last.pt'
SHORT_SIDE = 0.85
CONF = 0.25
ORDER = {'absent': 0, 'uncertain': 1, 'present': 2}


def frame_status(boxes, width, height):
    """单帧状态：无框=absent；框短边比例全部≥0.85=uncertain（整幅框，无法验证）；否则 present。"""
    if not boxes:
        return 'absent', None, False
    ratios = [min(b[2] - b[0], b[3] - b[1]) / float(min(width, height)) for b in boxes]
    fills = all(r >= SHORT_SIDE for r in ratios)
    return ('uncertain' if fills else 'present'), round(max(ratios), 3), fills


def smooth_status(rows, window):
    """窗口众数平滑：不改变单帧证据，只改"段"的划分。"""
    if not window or window <= 1:
        return [row | {'status_raw': row['status']} for row in rows]
    half = window // 2
    smoothed = []
    for index, row in enumerate(rows):
        votes = {}
        for item in rows[max(0, index - half): index + half + 1]:
            votes[item['status']] = votes.get(item['status'], 0) + 1
        best = max(votes.items(), key=lambda kv: (kv[1], ORDER[kv[0]]))[0]
        smoothed.append(row | {'status_raw': row['status'], 'status': best})
    return smoothed


def runs_of(rows):
    runs, start = [], 0
    for index in range(1, len(rows) + 1):
        if index == len(rows) or rows[index]['status'] != rows[start]['status']:
            runs.append({'status': rows[start]['status'], 'start_index': start,
                         'end_index': index - 1, 'length': index - start})
            start = index
    return runs


def merge_short(rows, min_segment):
    """滞回：长度 < min_segment 的段并入相邻段（优先并入前一邻段）。"""
    if not min_segment or min_segment <= 1:
        return rows
    guard = 0
    while guard < 50:
        guard += 1
        runs = runs_of(rows)
        if len(runs) <= 1:
            break
        shortest = min(runs, key=lambda run: run['length'])
        if shortest['length'] >= min_segment:
            break
        position = runs.index(shortest)
        target = runs[position - 1]['status'] if position > 0 else runs[position + 1]['status']
        for row in rows[shortest['start_index']: shortest['end_index'] + 1]:
            row['status'] = target
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--smooth', type=int, default=3)
    parser.add_argument('--min-segment', type=int, default=3)
    parser.add_argument('--conf', type=float, default=CONF)
    args = parser.parse_args()

    out = args.out or (BASE / 'experiments' / 'video_guard_runs' / args.video.stem)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    video_sha256 = file_sha256(args.video)

    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps * args.interval)))

    rows, thumbs = [], []
    index = 0
    while index < total:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            break
        result = model.predict(frame, imgsz=args.imgsz, rect=True, conf=args.conf, device=0, verbose=False)[0]
        height, width = result.orig_shape
        boxes = result.boxes.xyxy.cpu().tolist()
        status, ratio, downgraded = frame_status(boxes, width, height)
        rows.append({'frame': index, 'seconds': round(index / fps, 2), 'status': status,
                     'pixel_sha256': hashlib.sha256(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()).hexdigest(),
                     'detected': bool(boxes), 'max_short_side_ratio': ratio,
                     'downgraded': downgraded})
        if index % step == 0:
            small = cv2.resize(frame, (240, 135))
            thumbs.append((index / fps, small.copy(), status))
        index += step
    capture.release()

    raw_counts = {name: sum(1 for r in rows if r['status'] == name) for name in ORDER}
    rows = smooth_status(rows, args.smooth)
    rows = merge_short(rows, args.min_segment)
    merged_counts = {name: sum(1 for r in rows if r['status'] == name) for name in ORDER}

    runs = runs_of(rows)
    segments = [{'status': run['status'],
                 'start': rows[run['start_index']]['seconds'],
                 'end': rows[run['end_index']]['seconds'],
                 'frames': run['length']} for run in runs]

    # 缩略图按"最终状态"着色
    final_by_time = {}
    for row in rows:
        final_by_time[row['seconds']] = row['status']
    coloured = []
    for seconds, small, status in thumbs:
        key = min(final_by_time, key=lambda t: abs(t - seconds)) if final_by_time else None
        final_status = final_by_time.get(key, status)
        colour = {'present': (0, 200, 0), 'uncertain': (0, 200, 255), 'absent': (120, 120, 120)}[final_status]
        cv2.rectangle(small, (0, 0), (239, 134), colour, 3)
        coloured.append((seconds, small, final_status))

    summary = {
        'video': str(args.video.resolve()), 'video_sha256': video_sha256,
        'weights': str(args.weights), 'imgsz': args.imgsz,
        'interval_seconds': args.interval, 'sampled': len(rows),
        'counts_raw': raw_counts, 'counts': merged_counts,
        'smooth_window': args.smooth, 'min_segment': args.min_segment,
        'downgraded_frames': sum(1 for r in rows if r['downgraded']),
        'segments': len(segments), 'short_side_threshold': SHORT_SIDE, 'conf': args.conf,
    }
    (out / 'timeline.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'segments.json').write_text(json.dumps(segments, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')

    if coloured:
        per_row = 12
        rows_n = (len(coloured) + per_row - 1) // per_row
        sheet = 255 * np.ones((rows_n * 155, per_row * 245, 3), dtype='uint8')
        for slot, (seconds, small, status) in enumerate(coloured):
            y, x = (slot // per_row) * 155, (slot % per_row) * 245
            sheet[y:y + 135, x:x + 240] = small
            cv2.putText(sheet, f'{seconds:.0f}s {status}', (x + 4, y + 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / 'timeline.jpg'), sheet)

    print(json.dumps(summary, ensure_ascii=False))
    print('segments:', json.dumps(segments, ensure_ascii=False))


if __name__ == '__main__':
    main()
