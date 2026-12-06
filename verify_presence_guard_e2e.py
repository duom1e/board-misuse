"""端到端验证：真实推理路径上，存在性护栏是否生效。

用候选模型 board_neg15_v1 替换 registry 里的 board 权重（只在本进程内，不改 active_models.json），
对两类真实图片各跑一次 `review_combined.analyze`：

  · 盆特写（无板、候选会给出整幅框）→ 期望 presence_guard 生效、降级为 uncertain_frame_filling
  · 普通中景有板（框面积 <0.6）→ 期望护栏不生效、保持 present*

显式传 `no_vlm=True`，只验证检测器路径（避免加载 4B 模型）。
"""
import hashlib
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
CANDIDATE = BASE / 'training_runs' / 'board_neg15_v1' / 'weights' / 'last.pt'
CASES = [
    ('bowl_full_frame', BASE / 'experiments' / 'occlusion_exit_20261206' / 'fish_outofview_review' / 'f2334.jpg'),
    ('board_midshot', BASE / 'experiments' / 'occlusion_phase0' / 'frames' / 'BV1ux411g7tW_0115.5s.jpg'),
]


def main():
    from ultralytics import YOLO
    import ultralytics
    import review_combined as rc

    registry = json.loads((BASE / 'active_models.json').read_text(encoding='utf-8'))
    provenance = {'ultralytics_version': ultralytics.__version__,
                  'weights': {'board': {'path': str(CANDIDATE),
                                        'sha256': hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
                                        'note': 'candidate board_neg15_v1 injected for this probe only'},
                              'foodseg': {'path': registry['foodseg']['weights'],
                                          'sha256': hashlib.sha256(Path(registry['foodseg']['weights']).read_bytes()).hexdigest()}}}
    detectors = {'board': YOLO(str(CANDIDATE)), 'food': YOLO(registry['foodseg']['weights']),
                 'registry': registry, 'provenance': provenance}

    rows = []
    for name, image in CASES:
        if not image.exists():
            print('missing', image)
            continue
        result, _ = rc.analyze(image, detectors, no_vlm=True, draw_overlay=False)
        rows.append({'case': name, 'image': str(image),
                     'board_presence': result['board_presence'],
                     'board_presence_raw': result.get('board_presence_raw'),
                     'presence_guard': result.get('presence_guard'),
                     'position_usable': result['position_usable'],
                     'position_reason': result['position_reason'],
                     'board_boxes': result['board_boxes']})
        print(name, '->', result['board_presence'], '| raw', result.get('board_presence_raw'),
              '| guard', result.get('presence_guard'), '| pos', result['position_usable'])

    (BASE / 'experiments' / 'occlusion_exit_20261206' / 'presence_guard_e2e.json').write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print('saved presence_guard_e2e.json')


if __name__ == '__main__':
    main()
