"""针对性负例实验：把"白纸/记录本"当成案的误报压下去，同时看会不会伤到真板召回。

背景（2026-12-06）：24 分钟食堂巡检视频里，工具只报了 6 个 present 采样（36/39s、1209/1212/1215/1218s），
导出后全是**监管人员手持的记录本/白纸**——6/6 全是误报。所以补 6 张"白纸/记录本"负例再训一轮。

设计（跑之前固定）：
  · 训练：候选配方（yolo11n·COCO 起点、270 基线 + 15 张厨房负例、15 轮、seed 11）**再加 6 张白纸负例**
  · 评估（960/rect/conf .25，短边 0.85 护栏）：
      ① 遮挡盲测集 120 帧：有板保留数、无板误报数
      ② 白纸 6 帧：应全部判 absent
      ③ fish 装盆 14 帧：回归检查（不应变差）
  · 判据：白纸误报必须清零，且盲测集有板保留数不得低于本轮基线（70）
"""
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
OUT = BASE / 'experiments' / 'clipboard_negative_20261206'
BASE_LIST = BASE / 'experiments' / 'pool4_positive15_seed73_20261115' / 'train.txt'
KITCHEN_NEG = BASE / 'experiments' / 'kitchen_neg2_20261115' / 'images'
CLIP_DIR = BASE / 'experiments' / 'video_guard_runs' / 'canteen_checked'
PHASE0 = BASE / 'experiments' / 'occlusion_phase0'
FISH = BASE / 'experiments' / 'occlusion_exit_20261206' / 'fish_outofview_review'
SHORT_SIDE, CONF = 0.85, 0.25


def stage_clipboards():
    images = OUT / 'neg' / 'images'
    labels = OUT / 'neg' / 'labels'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    staged = []
    for path in sorted(CLIP_DIR.glob('f*.jpg')):
        target = images / path.name
        shutil.copyfile(path, target)
        (labels / (path.stem + '.txt')).write_text('', encoding='utf-8')
        staged.append(str(target))
    return staged


def evaluate(model, frames):
    rows = []
    for path, kind in frames:
        result = model.predict(str(path), imgsz=960, rect=True, conf=CONF, device=0, verbose=False)[0]
        height, width = result.orig_shape
        boxes = result.boxes.xyxy.cpu().tolist()
        if not boxes:
            status = 'absent'
        else:
            ratios = [min(b[2] - b[0], b[3] - b[1]) / float(min(width, height)) for b in boxes]
            status = 'uncertain' if all(r >= SHORT_SIDE for r in ratios) else 'present'
        rows.append({'frame': Path(path).name, 'kind': kind, 'status': status})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clipboards = stage_clipboards()
    base = [line for line in BASE_LIST.read_text().splitlines() if line.strip()]
    kitchen = [str(p) for p in sorted(KITCHEN_NEG.glob('*.jpg'))]
    train = base + kitchen + clipboards
    (OUT / 'train.txt').write_text('\n'.join(train) + '\n', encoding='utf-8')
    (OUT / 'data.yaml').write_text(
        'path: %s\ntrain: train.txt\nval: %s\nnames: [cutting_board]\n'
        % (OUT.as_posix(), (BASE / 'board_dataset/validation.txt').as_posix()), encoding='utf-8')
    (OUT / 'plan.json').write_text(json.dumps({
        'entries': len(train), 'clipboard_negatives': clipboards,
        'baseline': 'board_neg15_v1（270 + 15 厨房负例，seed 11）',
        'criterion': '白纸 6 帧必须全 absent；盲测集有板保留 ≥70（基线）',
        'epochs': 15, 'imgsz': 640, 'seed': 11,
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    model = YOLO('yolo11n.pt')
    model.train(data=str(OUT / 'data.yaml'), epochs=15, batch=8, nbs=8, imgsz=640, workers=0, device=0,
                seed=11, optimizer='AdamW', lr0=.0001, warmup_epochs=0, amp=False, mosaic=0,
                plots=False, project=str(OUT), name='run')
    tuned = YOLO(str(OUT / 'run' / 'weights' / 'last.pt'))

    labels = json.loads((PHASE0 / 'labels_blind.json').read_text(encoding='utf-8'))['labels']
    frames = []
    for name, entry in sorted(labels.items()):
        path = PHASE0 / 'frames' / name
        if path.exists() and entry['board_present'] in ('yes', 'no'):
            frames.append((path, entry['board_present']))
    frames += [(p, 'clipboard') for p in sorted(CLIP_DIR.glob('f*.jpg'))]
    frames += [(p, 'fish_absent') for p in sorted(FISH.glob('f*.jpg'))]

    rows = evaluate(tuned, frames)
    summary = {}
    for kind in ('yes', 'no', 'clipboard', 'fish_absent'):
        subset = [r for r in rows if r['kind'] == kind]
        summary[kind] = {'frames': len(subset),
                         'present': sum(1 for r in subset if r['status'] == 'present'),
                         'uncertain': sum(1 for r in subset if r['status'] == 'uncertain'),
                         'absent': sum(1 for r in subset if r['status'] == 'absent')}
    baseline = {'yes': {'frames': 108, 'present': 70}, 'no': {'frames': 10, 'present': 0},
                'clipboard': {'frames': 6, 'present': 6}, 'fish_absent': {'frames': 14, 'present': 1}}
    payload = {'summary': summary, 'baseline_board_neg15_v1': baseline, 'criterion': '见 plan.json'}
    (OUT / 'results.json').write_text(json.dumps({'summary': payload, 'rows': rows}, ensure_ascii=False, indent=2),
                                      encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
