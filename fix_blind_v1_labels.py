"""检修：根据并行工作线的原图复核结论，修正盲测 v1 的两处标签错误并重算指标。

两处修正（均已用放大原图本人复核确认）：
  1. BV1Mg411U7SV_042.2s：原标 unclear → 实为**有板**（左下角深色圆木墩，刀在其上）
  2. BV1Zq4y1j7mm_121.6s：原标 yes（误认「切大红番茄」）→ 实为**金属托盘里的酱汁与面片**，无板

重算只用 results.json 里已保存的预测框，不重新推理、不改阈值。
"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
D = BASE / 'experiments' / 'blind_test_v1'
REV = {
    'BV1Mg411U7SV_042.2s.jpg': ('yes', '左下角为深色圆木墩（菜墩），刀在其上；原判 unclear 过保守',
                                'experiments/blind_test_v1/recheck_two.jpg'),
    'BV1Zq4y1j7mm_121.6s.jpg': ('no', '金属托盘中的酱汁与面片，并非切番茄/砧板',
                                'experiments/blind_test_v1/recheck_two.jpg'),
}


def main():
    labels_path = D / 'labels_blind.json'
    data = json.loads(labels_path.read_text(encoding='utf-8'))
    for name, (new_label, reason, evidence) in REV.items():
        entry = data['labels'][name]
        entry['label_original_blind'] = entry['board_present']
        entry['board_present'] = new_label
        entry['revision_reason'] = reason
        entry['revision_evidence'] = evidence
        entry['revision_source'] = ('并行工作线 experiments/paired_support_20261116/geometry 原图复核 + 本人放大复核')
    data.setdefault('revision_log', []).append({
        'at': '2026-11-21T16:40:00+08:00',
        'what': '盲测 v1 两处标签修正（1 处由 unclear 改 yes，1 处由 yes 改 no）',
        'why': '与并行的 paired_support_20261116 几何复核结论交叉核对，放大原图后确认我方标注有误',
        'impact': '有板 4→5，无板 15→14；误报 1→2',
    })
    labels_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    results = json.loads((D / 'results.json').read_text(encoding='utf-8'))
    rows = {row['frame']: row for row in results['rows']}
    summary = []
    for threshold in (0.25, 0.5):
        present = [n for n, e in data['labels'].items() if e['board_present'] == 'yes']
        absent = [n for n, e in data['labels'].items() if e['board_present'] == 'no']
        hits = sum(1 for n in present if any(p['score'] >= threshold for p in rows[n]['boxes']))
        false_alarms = sum(1 for n in absent if any(p['score'] >= threshold for p in rows[n]['boxes']))
        usable = sum(1 for n in present
                     if any(p['score'] >= threshold and p['area'] < 0.6 for p in rows[n]['boxes']))
        fa_frames = [n for n in absent if any(p['score'] >= threshold for p in rows[n]['boxes'])]
        summary.append({'threshold': threshold, 'board_frames': len(present), 'hits': hits,
                        'position_usable': usable, 'no_board_frames': len(absent),
                        'false_alarms': false_alarms, 'false_alarm_frames': fa_frames})
    payload = {'note': '盲测 v1 修正后重算（不重新推理）', 'summary': summary}
    (D / 'results_corrected.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
