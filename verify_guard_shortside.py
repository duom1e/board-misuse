"""用短边比例替代面积占比：同一批帧在六种预处理下是否还翻转？

对比对象（2026-12-06 面积口径的结果）：16 帧里 8 帧翻转，最大跨度 0.473 → 0.986。
本脚本对同一批帧、同一模型、同一 conf，只换度量方式（短边/图像短边），看翻转是否消失。
"""
import json
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
OUT = BASE / 'experiments' / 'presence_guard_threshold_20261206'
WEIGHTS = BASE / 'training_runs' / 'board_neg15_v1' / 'weights' / 'last.pt'
PHASE0 = BASE / 'experiments' / 'occlusion_phase0'
GRID = [(640, True), (640, False), (960, True), (960, False), (1280, True), (1280, False)]
THRESHOLD = 0.85
CONF = 0.25


def frames():
    prev = json.loads((OUT / 'threshold_robustness.json').read_text(encoding='utf-8'))
    return [r['frame'] for r in prev['rows']]


def main():
    model = YOLO(str(WEIGHTS))
    rows = []
    for name in frames():
        path = PHASE0 / 'frames' / name
        if not path.exists():
            continue
        ratios = {}
        for size, rect in GRID:
            result = model.predict(str(path), imgsz=size, rect=rect, conf=CONF, device=0, verbose=False)[0]
            height, width = result.orig_shape
            boxes = list(zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()))
            key = f'{size}_{"rect" if rect else "pad"}'
            if not boxes:
                ratios[key] = None
                continue
            box, _ = max(boxes, key=lambda item: item[1])
            w, h = box[2] - box[0], box[3] - box[1]
            ratios[key] = round(min(w, h) / float(min(width, height)), 3)
        values = [v for v in ratios.values() if v is not None]
        flags = [v >= THRESHOLD for v in values]
        rows.append({'frame': name, 'ratios': ratios,
                     'min': min(values) if values else None,
                     'max': max(values) if values else None,
                     'flip': (len(set(flags)) > 1) if flags else False})
        print('%-30s min%-6s max%-6s flip=%s' % (name, rows[-1]['min'], rows[-1]['max'], rows[-1]['flip']))

    flips = [r for r in rows if r['flip']]
    summary = {'metric': 'short_side_ratio', 'threshold': THRESHOLD,
               'frames': len(rows), 'flip_frames': len(flips),
               'flip_list': flips,
               'compare_area_metric': {'flip_frames': 8, 'frames': 16}}
    (OUT / 'shortside_robustness.json').write_text(json.dumps({'summary': summary, 'rows': rows},
                                                              ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'flip_frames': len(flips), 'frames': len(rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
