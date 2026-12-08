"""接棒：把 occlusion_exit_20261206 已有产物汇总成可写报告的指标。

只读已有 JSON，不重新推理、不改阈值。
"""
import ast
import json
from pathlib import Path

D = Path(__file__).resolve().parent


def boxes(value):
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def area_fraction(box, width, height):
    return ((box[2] - box[0]) * (box[3] - box[1])) / float(width * height)


def main():
    protocol = json.loads((D / 'exit_protocol.json').read_text(encoding='utf-8'))
    review = protocol['visual_review']

    rows = json.loads((D / 'qwen_exit_predictions.json').read_text(encoding='utf-8'))['rows']
    print('=== Qwen 退出实验（每个 case：退出前 / 退出后）===')
    for case, spec in review.items():
        present_end = spec['confirmed_present_sample_span'][1]
        absent_start = spec['confirmed_absent_sample_span'][0]
        case_rows = [r for r in rows if r['case'] == case]
        before = [r for r in case_rows if int(r['frame']) <= present_end]
        after = [r for r in case_rows if int(r['frame']) >= absent_start]
        print('--', case, spec['event'], '| present_end', present_end, 'absent_start', absent_start)
        for label, group in (('before', before), ('after', after)):
            reported = []
            usable = []
            for r in group:
                parsed = boxes(r.get('pixel_boxes'))
                boards = parsed.get('boards') or []
                if boards:
                    reported.append(r['frame'])
                    biggest = max(boards, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                    # 帧分辨率取 pixel_boxes 里出现的最大坐标 + 由 answer 的归一化 0-1000 反推
                    usable.append({'frame': r['frame'],
                                   'area': round(area_fraction(biggest, 640, 360), 3)})
            print('   %-6s frames %2d  报板 %2d  %s' % (label, len(group), len(reported), reported))
            if usable:
                print('         面积(<0.6 才算可用位置):', usable)

    print()
    print('=== YOLO 策略回放（exit_replay.json）===')
    replay = json.loads((D / 'exit_replay.json').read_text(encoding='utf-8'))
    for case, cd in replay['cases'].items():
        print('--', case, cd['event_truth']['event'])
        for schedule, sd in cd['schedules'].items():
            line = []
            for policy, pd in sd['policies'].items():
                m = pd['metrics']
                line.append('%s 现%s/%s 几%s/%s 退%s/%s' % (
                    policy, m['present_frame_reported'], m['present_frames'],
                    m['geometry_iou50_hits'], m['visible_geometry_labels'],
                    len(m['absent_reported_frames']), m['absent_frames']))
            print('   [%s]' % schedule)
            for item in line:
                print('      ', item)

    print()
    print('=== 原生切镜检测（native_cut_evidence.json）===')
    native = json.loads((D / 'native_cut_evidence.json').read_text(encoding='utf-8'))
    print('status', native.get('status'), 'params', native.get('parameters'))
    for case, data in native['cases'].items():
        if isinstance(data, dict):
            print(' ', case, {k: (len(v) if isinstance(v, list) else v) for k, v in list(data.items())[:8]})
        else:
            print(' ', case, type(data).__name__, len(data) if hasattr(data, '__len__') else '')

    print()
    print('=== 复核转移打分（reviewed_transfer_scores.json）===')
    scores = json.loads((D / 'reviewed_transfer_scores.json').read_text(encoding='utf-8'))
    print('notes:', scores['notes'])
    for model, payload in scores['results'].items():
        print(' --', model, type(payload).__name__)
        if isinstance(payload, dict):
            for key, value in list(payload.items())[:8]:
                if isinstance(value, list):
                    print('     ', key, 'len', len(value), value[:3])
                else:
                    print('     ', key, value)


if __name__ == '__main__':
    main()
