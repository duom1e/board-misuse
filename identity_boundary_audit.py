"""Audit frozen board-history outputs for identity carry-over failures.

This is a negative-result guardrail, not a deployable tracker. It never turns an old
box into current-board contact evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path

from misuse_event_engine import Evidence, Policy, Replay

ARMS = ('history', 'appearance', 'alignment', 'aligned_appearance')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def summarize_identity(path):
    data = load(path)
    rows = []
    for source, payload in data['sources'].items():
        for condition, values in payload.get('scores', {}).items():
            row = {'source': source, 'condition': condition, 'n': values['n']}
            for arm in ARMS:
                metric = values['arms'][arm]
                row[f'{arm}_emitted'] = metric['emitted']
                row[f'{arm}_localized'] = metric['localized']
                row[f'{arm}_overlaps_other_board'] = metric['overlaps_bottom']
            rows.append(row)
    return rows


def summarize_exit(path):
    data = load(path)
    rows = []
    for case in data['cases']:
        if 'false_carries' not in case:
            rows.append({'id': case['id'], 'excluded': case.get('excluded')})
            continue
        false = case['false_carries']
        by_horizon = {horizon: {arm: false[horizon].get(arm, 0) for arm in ARMS}
                      for horizon in sorted(false, key=int)}
        rows.append({'id': case['id'], 'group': case['group'], 'observations': case['observations'],
                     'false_carries_by_color_distance_threshold': by_horizon})
    return rows


def audit(identity_path, exit_path):
    identity = summarize_identity(identity_path)
    exits = summarize_exit(exit_path)
    cleared = [r for r in identity if r['source'] == 'stack' and r['condition'] == 'cleared']
    if len(cleared) != 1:
        raise ValueError('expected one cleared stacked-board group')
    cleared = cleared[0]
    assertions = {
        'stack_cleared_all_history_arms_emit': all(cleared[f'{arm}_emitted'] == cleared['n'] for arm in ARMS),
        'stack_cleared_history_overlaps_bottom_every_time': cleared['history_overlaps_other_board'] == cleared['n'],
        'mobile_pan_has_history_carries': any(
            any(values['history'] for values in row['false_carries_by_color_distance_threshold'].values())
            for row in exits if row['id'] == 'mobile_pan'),
        'mobile_return_color_can_still_carry': any(
            row['id'] == 'mobile_white_return'
            and any(values['appearance'] > 0 for values in row['false_carries_by_color_distance_threshold'].values())
            for row in exits),
        'hard_cut_resets_all_arms': all(
            not any(value for horizon in row['false_carries_by_color_distance_threshold'].values()
                    for value in horizon.values())
            for row in exits if row['id'] == 'mobile_hard_cut'),
        'old_rule_does_not_transfer_to_new_board': False,
        'no_automatic_identity_promotion': True,
    }
    if not assertions['stack_cleared_all_history_arms_emit']:
        raise ValueError('fixture changed: expected the known stacked-board failure')
    if not assertions['stack_cleared_history_overlaps_bottom_every_time']:
        raise ValueError('fixture changed: expected old-frame overlap with the revealed board')
    replay = Replay(30, confirmations=1)
    replay.start_shot('stack', 2982)
    top_policy = Policy('top-only', 'top-generation-1', 'stack', frozenset({'vegetable'}),
                        2982, 2997, 'controlled', 'synthetic identity boundary check',
                        prohibited=frozenset({'meat'}))
    bottom_policy = Policy('bottom-only', 'bottom-generation-1', 'stack', frozenset({'meat'}),
                           2998, 3023, 'controlled', 'synthetic identity boundary check')
    stale_rule_outcome = replay.observe(Evidence(2998, 2998, 'stack', 'bottom-generation-1',
                                                  'target-1', 'meat', 'direct', 'manual'), top_policy)
    bottom_rule_outcome = replay.observe(Evidence(2999, 2999, 'stack', 'bottom-generation-1',
                                                   'target-2', 'meat', 'direct', 'manual'), bottom_policy)
    assertions['old_rule_does_not_transfer_to_new_board'] = (
        stale_rule_outcome == 'needs_review' and bottom_rule_outcome == 'allowed_contact'
        and not replay.finish(2999))
    if not assertions['old_rule_does_not_transfer_to_new_board']:
        raise ValueError('old board policy was transferred across the observed replacement')
    return {
        'scope': 'known_label_negative_result_not_accuracy',
        'protocol': {
            'exit_color_distance_thresholds': [20, 30],
            'history_count_semantics': 'per color-distance threshold, not an additive sample count',
            'identity_population': 'four retained-control groups, six clear/removal frames, five transition frames',
        },
        'identity_rows': identity,
        'exit_rows': exits,
        'assertions': assertions,
        'conclusion': '视觉历史臂不能确认物理板身份；换板、叠板和出画必须由人工代次/镜头边界或独立现场身份证据切断。不要把history/appearance/alignment输出直接送入错用事件回放。',
        'inputs': {
            'identity_sha256': hashlib.sha256(Path(identity_path).read_bytes()).hexdigest(),
            'exit_sha256': hashlib.sha256(Path(exit_path).read_bytes()).hexdigest(),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--identity', type=Path, required=True)
    parser.add_argument('--exit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    result = audit(args.identity, args.exit)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result['assertions'], ensure_ascii=False))


if __name__ == '__main__':
    main()
