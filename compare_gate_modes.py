"""同一份源帧复核离线比较两种筛选，无重复推理，不把无效答复当无食材。"""
import argparse
import json
from pathlib import Path

from board_food_review import gated_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timeline_gated', type=Path)
    args = parser.parse_args()
    rows = json.loads(args.timeline_gated.read_text(encoding='utf-8'))
    candidates = [r for r in rows if r['status'] == 'present']
    if any('vlm_review' not in r for r in candidates):
        parser.error('需要新版带逐帧原始答复的 timeline_gated，旧计数不能恢复解析状态')
    result = {'candidates': len(candidates),
              'invalid': sum(not r['vlm_review']['valid'] for r in candidates)}
    for name, require_food in (('board_only', False), ('board_and_food', True)):
        result[name] = sum(gated_status('present', r['vlm_review'], require_food=require_food) == 'present'
                           for r in candidates)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
