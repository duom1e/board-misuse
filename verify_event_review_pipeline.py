"""Exercise the public event-review pipeline on two historical, controlled video fixtures.

Contact annotations are reused, not newly certified. Food labels and use rules are controlled
experimental groups, not verified site categories or rules. Source frames are re-decoded.
"""
import argparse
import copy
import hashlib
from pathlib import Path

from PIL import Image

from board_food_review import file_sha256
from review_misuse_events import load_package, prepare_package, read_json, replay_package, write_json, write_report

BASE = Path(__file__).resolve().parent
FIXTURES = BASE / 'experiments' / 'occlusion_event_replay_20261214'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('choose a new output directory')
    summaries = {}
    expected = {'fixed': (3290, 3355, 3362), 'moving': (4065, 4072, 4073)}
    for camera, category in (('fixed', 'pepper_group'), ('moving', 'pale_batch')):
        annotation_path = FIXTURES / f'prelabel_{camera}.json'
        annotation = read_json(annotation_path)
        videos = list((BASE.parent / '待导入视频').glob(f'*{annotation["source"]}*.mp4'))
        if len(videos) != 1 or file_sha256(videos[0]) != annotation['video_sha256']:
            raise ValueError('historical fixture source video mismatch')
        output = args.output_dir / camera
        evidence, review = prepare_package(videos[0], [r['frame'] for r in annotation['rows']], output)
        evidence['source']['id'] = annotation['source']
        evidence['annotation_reference'] = {'path': 'historical_annotation.json',
                                             'sha256': file_sha256(annotation_path),
                                             'scope': 'historical_single_visual_review_not_site_truth'}
        (output / 'historical_annotation.json').write_bytes(annotation_path.read_bytes())
        write_json(output / 'evidence.json', evidence)
        review['evidence_sha256'] = file_sha256(output / 'evidence.json')
        # Fixed labels already had decoded BGR hashes; preserve that independent comparison.
        samples = {s['frame']: s for s in evidence['samples']}
        for row in annotation['rows']:
            if row.get('decoded_bgr_sha256'):
                image = Image.open(output / samples[row['frame']]['image']).convert('RGB')
                rgb = image.tobytes()
                bgr = bytearray(rgb)
                bgr[0::3], bgr[2::3] = rgb[2::3], rgb[0::3]
                if hashlib.sha256(bgr).hexdigest() != row['decoded_bgr_sha256']:
                    raise ValueError('historical decoded BGR hash mismatch')
        start, end = evidence['range_inclusive']
        cuts = [r['frame'] for r in annotation['rows'] if r.get('cut')]
        shot_end = cuts[0] - 1 if cuts else end
        provenance = {'reviewed_by': 'imported_historical_visual_annotation_reviewer_name_unrecorded',
                      'note': '沿用已归档单人视觉预标，只作受控回归；不认证现场规则或独立真值。'}
        review.update(scope='controlled',
                      taxonomy={category: '受控目标组：红椒堆' if camera == 'fixed' else
                                '受控目标组：浅色切块；不认证具体食材类别或生熟',
                                'other_controlled_group': '人为设定的另一允许组，不是现场规定'},
                      shots=[{'id': 's1', 'start_frame': start, 'end_frame': shot_end, **provenance}],
                      board_bindings=[{'id': 'board-generation-1', 'shot_id': 's1',
                                       'start_frame': start, 'end_frame': shot_end, **provenance}])
        if cuts:
            review['shots'].append({'id': 's2', 'start_frame': cuts[0], 'end_frame': end, **provenance})
        for target, source in zip(review['observations'], annotation['rows']):
            target.update(approved=source['frame'] <= shot_end, shot_id='s1', board_id='board-generation-1',
                          target_id='reviewed-target-1', food=category,
                          contact='identity_lost' if source.get('identity_lost') else source['contact'],
                          reviewed_by=provenance['reviewed_by'], note=source['observation'])
            if source.get('cut') or source['frame'] > shot_end:
                target.update(shot_id='s2', board_id='', contact='out_of_view')
                target['note'] += ' 新镜头未绑定旧板，原组不续接，只归档。'
        (output / 'policies').mkdir()
        cases = {}
        for mode in ('controlled_mismatch', 'controlled_allowed', 'no_policy', 'unapproved_only'):
            edited = copy.deepcopy(review)
            if mode != 'no_policy':
                rule = {'id': 'hypothetical-' + mode, 'board_id': 'board-generation-1', 'shot_id': 's1',
                        'start_frame': start, 'end_frame': shot_end, 'scope': 'controlled',
                        'allowed_foods': [category] if mode == 'controlled_allowed' else ['other_controlled_group'],
                        'prohibited_foods': ['other_controlled_group'] if mode == 'controlled_allowed' else [category],
                        'reviewed_by': 'explicit_controlled_fixture',
                        'note': '程序注入假设规则，只检验事件链路，不能认定源视频人员违规。'}
                rule_path = output / 'policies' / (mode + '.json')
                write_json(rule_path, rule)
                rule['evidence'] = {'path': 'policies/' + rule_path.name, 'sha256': file_sha256(rule_path)}
                edited['policies'] = [rule]
            else:
                edited['policies'] = []
            if mode == 'unapproved_only':
                for row in edited['observations']:
                    row['approved'] = False
            review_path = output / (mode + '.review.json')
            write_json(review_path, edited)
            result = replay_package(*load_package(output / 'evidence.json', review_path))
            result['inputs'] = {'evidence_file': str((output / 'evidence.json').resolve()),
                                'review_file': str(review_path.resolve()),
                                'evidence_sha256': file_sha256(output / 'evidence.json'),
                                'review_sha256': file_sha256(review_path)}
            if mode == 'controlled_mismatch':
                event, = result['events']
                assert (event['first_supported_frame'], event['last_supported_frame'], event['closed_at']) == expected[camera]
                assert event['kind'] == 'controlled_conflict'
            else:
                assert result['events'] == []
            assert result['summary']['events_by_kind'].get('site_rule_conflict', 0) == 0
            write_report(result, output / mode)
            cases[mode] = result['summary']
        summaries[camera] = {'source': annotation['source'], 'frames': len(evidence['samples']), 'cases': cases}
        print(camera, {k: v['events'] for k, v in cases.items()}, flush=True)
    write_json(args.output_dir / 'verification.json', {
        'scope': 'controlled_regression_not_automatic_recognition_accuracy', 'cameras': summaries})


if __name__ == '__main__':
    main()
