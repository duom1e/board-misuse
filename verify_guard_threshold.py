"""护栏阈值稳健性：同一批帧在不同预处理下，框面积是否跨过 0.6 这个门槛？

背景（2026-12-06）：同一张盆特写，直连 predict(imgsz=640) 面积 0.955，走 analyze(imgsz=960, rect=True) 面积 0.636。
两者都 ≥0.6，但差距说明面积对预处理敏感；若某些帧在 640 时 ≥0.6、960 时 <0.6（或反之），
护栏就会"换个尺寸结论就变"，这必须先量清楚。

做法：取遮挡盲测集里 16 帧（12 有板 + 4 无板，覆盖特写与中景），
在 (640/960/1280) × (rect True/False) 六种组合下取"置信度 ≥0.25 的最高分框"的面积，
统计每帧的面积范围与是否出现跨 0.6 的翻转。

只读推理，不训练、不改阈值。
"""
import json
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
OUT = BASE / 'experiments' / 'presence_guard_threshold_20261206'
WEIGHTS = BASE / 'training_runs' / 'board_neg15_v1' / 'weights' / 'last.pt'
PHASE0 = BASE / 'experiments' / 'occlusion_phase0'
GRID = [(640, True), (640, False), (960, True), (960, False), (1280, True), (1280, False)]
THRESHOLD = 0.6
CONF = 0.25


def pick_frames():
    labels = json.loads((PHASE0 / 'labels_blind.json').read_text(encoding='utf-8'))['labels']
    by_source = {}
    for name, entry in labels.items():
        by_source.setdefault((entry['source_bvid'], entry['board_present']), []).append(name)
    picked = []
    for key in sorted(by_source):
        names = sorted(by_source[key])
        picked.append(names[0])
        if len(names) > 3:
            picked.append(names[len(names) // 2])
    board = [n for n in picked if labels[n]['board_present'] == 'yes'][:12]
    none_board = [n for n in picked if labels[n]['board_present'] == 'no'][:4]
    return [(n, labels[n]) for n in board + none_board]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    rows = []
    for name, entry in pick_frames():
        path = PHASE0 / 'frames' / name
        if not path.exists():
            continue
        areas = {}
        for size, rect in GRID:
            result = model.predict(str(path), imgsz=size, rect=rect, conf=CONF, device=0, verbose=False)[0]
            height, width = result.orig_shape
            boxes = list(zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()))
            if not boxes:
                areas[f'{size}_{"rect" if rect else "pad"}'] = None
                continue
            box, _ = max(boxes, key=lambda item: item[1])
            areas[f'{size}_{"rect" if rect else "pad"}'] = round(
                ((box[2] - box[0]) * (box[3] - box[1])) / float(width * height), 3)
        values = [v for v in areas.values() if v is not None]
        flags = [v >= THRESHOLD for v in values]
        rows.append({'frame': name, 'label': entry['board_present'], 'level': entry['occlusion_level'],
                     'areas': areas, 'min': min(values) if values else None,
                     'max': max(values) if values else None,
                     'flip': (len(set(flags)) > 1) if flags else False})
        print('%-30s %-6s %-6s %s flip=%s' % (name, entry['board_present'], entry['occlusion_level'],
                                              areas, rows[-1]['flip']))

    flips = [r for r in rows if r['flip']]
    summary = {
        'frames': len(rows),
        'threshold': THRESHOLD,
        'grid': [f'{s}_{"rect" if r else "pad"}' for s, r in GRID],
        'flip_frames': len(flips),
        'flip_list': [{'frame': r['frame'], 'areas': r['areas']} for r in flips],
        'note': '翻转=同一帧在六种预处理下"面积是否≥0.6"结论不一致；这直接影响护栏是否降级',
    }
    (OUT / 'threshold_robustness.json').write_text(json.dumps({'summary': summary, 'rows': rows},
                                                              ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
