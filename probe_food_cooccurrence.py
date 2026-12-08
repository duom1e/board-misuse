"""规则层探针：要求"板框里/附近有食材"才判 present，能否压掉"白纸/记录本"误报？

动机（2026-12-06 实测）：24 分钟食堂巡检里 6 个 present 全是监管人员的记录本/白纸。
这些画面里既没有食材也没有刀，用"食材共现"做一条规则应该能挡住；代价是"空板切配/刚擦干净的板"会被降级。

做法：对三类数据各跑一次 board + food 两个检测器（960/rect/conf .25），
算"板框与任一食材框的交集 / 板框面积"（overlap），并按不同门槛统计：
  · 盲测集 108 帧有板：overlap ≥ 门槛 的比例（保留率）
  · 白纸 6 帧：overlap ≥ 门槛 的比例（误报残留率）
  · fish 装盆 14 帧：作为对照（那里是"盆里有鱼丝"，食材会命中，说明这条规则治不了它）
只读推理，不训练、不改默认。
"""
import json
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
OUT = BASE / 'experiments' / 'food_cooccurrence_rule_20261208'
BOARD = BASE / 'training_runs' / 'board_neg15_v1' / 'weights' / 'last.pt'
PHASE0 = BASE / 'experiments' / 'occlusion_phase0'
CLIP = BASE / 'experiments' / 'video_guard_runs' / 'canteen_checked'
FISH = BASE / 'experiments' / 'occlusion_exit_20261206' / 'fish_outofview_review'
CONF = 0.25
SHORT_SIDE = 0.85
THRESHOLDS = (0.0, 0.02, 0.05, 0.10)


def overlap_fraction(board_box, food_boxes):
    bx1, by1, bx2, by2 = board_box
    area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area <= 0:
        return 0.0
    best = 0.0
    for fx1, fy1, fx2, fy2 in food_boxes:
        iw = max(0.0, min(bx2, fx2) - max(bx1, fx1))
        ih = max(0.0, min(by2, fy2) - max(by1, fy1))
        best = max(best, (iw * ih) / area)
    return best


def scan(board_model, food_model, paths, kind):
    rows = []
    for path in paths:
        b = board_model.predict(str(path), imgsz=960, rect=True, conf=CONF, device=0, verbose=False)[0]
        f = food_model.predict(str(path), imgsz=960, rect=True, conf=CONF, device=0, verbose=False)[0]
        height, width = b.orig_shape
        boxes = b.boxes.xyxy.cpu().tolist()
        if not boxes:
            rows.append({'frame': Path(path).name, 'kind': kind, 'status': 'absent'})
            continue
        ratios = [min(x[2] - x[0], x[3] - x[1]) / float(min(width, height)) for x in boxes]
        status = 'uncertain' if all(r >= SHORT_SIDE for r in ratios) else 'present'
        biggest = max(boxes, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]))
        food_boxes = f.boxes.xyxy.cpu().tolist() if f.boxes is not None else []
        rows.append({'frame': Path(path).name, 'kind': kind, 'status': status,
                     'overlap': round(overlap_fraction(biggest, food_boxes), 3),
                     'food_boxes': len(food_boxes)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    board_model = YOLO(str(BOARD))
    registry = json.loads((BASE / 'active_models.json').read_text(encoding='utf-8'))
    food_model = YOLO(registry['foodseg']['weights'])

    labels = json.loads((PHASE0 / 'labels_blind.json').read_text(encoding='utf-8'))['labels']
    board_paths = [PHASE0 / 'frames' / n for n, e in sorted(labels.items())
                   if e['board_present'] == 'yes' and (PHASE0 / 'frames' / n).exists()]
    clip_paths = sorted(CLIP.glob('f*.jpg'))
    fish_paths = sorted(FISH.glob('f*.jpg'))

    rows = scan(board_model, food_model, board_paths, 'blind_board')
    rows += scan(board_model, food_model, clip_paths, 'clipboard')
    rows += scan(board_model, food_model, fish_paths, 'fish_absent')

    summary = {}
    for threshold in THRESHOLDS:
        stats = {}
        for kind in ('blind_board', 'clipboard', 'fish_absent'):
            subset = [r for r in rows if r['kind'] == kind and r['status'] == 'present']
            kept = [r for r in subset if r['overlap'] >= threshold]
            stats[kind] = {'present': len(subset), 'kept_with_rule': len(kept)}
        summary[f'overlap>={threshold}'] = stats

    (OUT / 'results.json').write_text(json.dumps({'summary': summary, 'rows': rows}, ensure_ascii=False, indent=2),
                                      encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print('--- clipboard rows ---')
    for row in rows:
        if row['kind'] == 'clipboard':
            print(row)


if __name__ == '__main__':
    main()
