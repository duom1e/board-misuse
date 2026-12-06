"""在真实数据上量出"短边比例护栏"的收益：遮挡盲测集 120 帧 + fish 20 帧。

口径与 `analyze()` 一致：imgsz=960、rect=True、conf=0.25。
对每帧记录：是否有检测、最大短边比例、以及"按 0.85 是否降级"。
"""
import json
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
OUT = BASE / 'experiments' / 'presence_guard_threshold_20261206'
WEIGHTS = BASE / 'training_runs' / 'board_neg15_v1' / 'weights' / 'last.pt'
PHASE0 = BASE / 'experiments' / 'occlusion_phase0'
FISH = BASE / 'experiments' / 'occlusion_exit_20261206' / 'fish_outofview_review'
THRESHOLD = 0.85
CONF = 0.25


def score(model, path):
    result = model.predict(str(path), imgsz=960, rect=True, conf=CONF, device=0, verbose=False)[0]
    height, width = result.orig_shape
    boxes = list(zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()))
    if not boxes:
        return {'detected': False, 'max_ratio': None, 'downgraded': False}
    ratios = [min(b[2] - b[0], b[3] - b[1]) / float(min(width, height)) for b, _ in boxes]
    return {'detected': True, 'max_ratio': round(max(ratios), 3),
            'downgraded': all(r >= THRESHOLD for r in ratios)}


def main():
    model = YOLO(str(WEIGHTS))
    labels = json.loads((PHASE0 / 'labels_blind.json').read_text(encoding='utf-8'))['labels']

    board = []
    for name, entry in sorted(labels.items()):
        if entry['board_present'] != 'yes':
            continue
        path = PHASE0 / 'frames' / name
        if path.exists():
            board.append({'frame': name, **score(model, path)})
    absent = []
    for name, entry in sorted(labels.items()):
        if entry['board_present'] != 'no':
            continue
        path = PHASE0 / 'frames' / name
        if path.exists():
            absent.append({'frame': name, **score(model, path)})

    fish_present = [{'frame': p.name, **score(model, p)} for p in sorted(FISH.glob('p*.jpg'))]
    fish_absent = [{'frame': p.name, **score(model, p)} for p in sorted(FISH.glob('f*.jpg'))]

    def tally(group):
        return {'frames': len(group),
                'detected': sum(1 for r in group['rows'] if r['detected']),
                'downgraded': sum(1 for r in group['rows'] if r['downgraded'])}

    result = {
        'metric': 'short_side_ratio', 'threshold': THRESHOLD, 'imgsz': 960, 'rect': True, 'conf': CONF,
        'blind_board': {'frames': len(board), 'detected': sum(r['detected'] for r in board),
                        'kept_present': sum(1 for r in board if r['detected'] and not r['downgraded']),
                        'downgraded': sum(1 for r in board if r['downgraded'])},
        'blind_absent': {'frames': len(absent), 'detected': sum(r['detected'] for r in absent),
                         'kept_present': sum(1 for r in absent if r['detected'] and not r['downgraded']),
                         'downgraded': sum(1 for r in absent if r['downgraded'])},
        'fish_board': {'frames': len(fish_present), 'detected': sum(r['detected'] for r in fish_present),
                       'kept_present': sum(1 for r in fish_present if r['detected'] and not r['downgraded']),
                       'downgraded': sum(1 for r in fish_present if r['downgraded'])},
        'fish_absent': {'frames': len(fish_absent), 'detected': sum(r['detected'] for r in fish_absent),
                        'kept_present': sum(1 for r in fish_absent if r['detected'] and not r['downgraded']),
                        'downgraded': sum(1 for r in fish_absent if r['downgraded'])},
    }
    (OUT / 'shortside_effect.json').write_text(
        json.dumps({'summary': result, 'blind_board': board, 'blind_absent': absent,
                    'fish_board': fish_present, 'fish_absent': fish_absent}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
