"""Prepare source-frame review packages and replay explicitly reviewed board-use evidence.

No model answer certifies contact. Replay time is the source-video clock, not review latency.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path

from board_food_review import file_sha256, image_identity
from misuse_event_engine import Evidence, Policy, Replay

CONTACTS = {'direct', 'held', 'container', 'unknown', 'out_of_view', 'identity_lost'}
SCOPES = {'unconfigured', 'controlled', 'verified_site'}


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'duplicate key: {key}')
            result[key] = value
        return result

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            fail('non-finite JSON number')
        return number

    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=pairs, parse_float=finite_float,
                      parse_constant=lambda value: fail(f'non-finite JSON: {value}'))


def fail(message):
    raise ValueError(message)


def mapping(value, name):
    if not isinstance(value, dict):
        fail(f'{name}: object required')
    return value


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        fail(f'{name}: nonempty text required')
    return value


def integer(value, name):
    if type(value) is not int or value < 0:
        fail(f'{name}: nonnegative integer required')
    return value


def digest(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        fail(f'{name}: SHA256 required')
    return value


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def indexed(rows, name):
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        fail(f'{name}: list of objects required')
    result = {}
    for row in rows:
        key = text(row.get('id'), name + '.id')
        if key in result:
            fail(f'{name}: duplicate id {key}')
        result[key] = row
    return result


def attached_file(root, relative):
    path = Path(text(relative, 'attachment.path'))
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        fail('attachment must be an existing file inside the package')
    return resolved


def reviewed(row, name):
    text(row.get('reviewed_by'), name + '.reviewed_by')
    text(row.get('note'), name + '.note')


def interval(row, low, high, name):
    start, end = integer(row.get('start_frame'), name), integer(row.get('end_frame'), name)
    if not low <= start <= end <= high:
        fail(f'{name}: invalid interval')
    return start, end


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def prepare_package(video, frames, output, model_rows=None):
    """Extract exact source frames, with every review left unapproved by default."""
    import cv2
    from PIL import Image

    video, output = Path(video).resolve(), Path(output)
    if output.exists() or not video.is_file():
        fail('use an existing video and a new output directory')
    if not frames or len(frames) != len(set(frames)):
        fail('frame list must be nonempty and unique')
    frames = sorted(integer(f, 'frame') for f in frames)
    video_hash = file_sha256(video)
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not finite_number(fps) or fps <= 0 or frames[-1] >= total:
            fail('video metadata or frame range invalid')
        # Validate all requested model identities before writing a package.
        for frame, row in (model_rows or {}).items():
            binding = row.get('source', {})
            if frame not in frames or binding.get('frame') != frame or binding.get('video_sha256') != video_hash:
                fail('model archive source video/frame mismatch')
        output.mkdir(parents=True)
        (output / 'frames').mkdir()
        write_json(output / 'package_status.json', {'state': 'preparing'})
        samples = []
        for frame in frames:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame):
                fail(f'cannot seek frame {frame}')
            ok, pixels = capture.read()
            actual = capture.get(cv2.CAP_PROP_POS_FRAMES) - 1
            if not ok or not finite_number(actual) or abs(actual - frame) > .5:
                fail(f'cannot decode exact frame {frame}')
            image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
            identity = image_identity(image)
            model = (model_rows or {}).get(frame)
            if model and any(model['source'].get(key) != identity[key] for key in identity):
                fail(f'model archive pixels mismatch at {frame}')
            relative = f'frames/f{frame:08d}.png'
            image.save(output / relative)
            samples.append({'id': f'f{frame}', 'frame': frame, 'seconds': frame / fps,
                            'image': relative, 'image_sha256': file_sha256(output / relative),
                            **identity, 'model_review': model})
        evidence = {'schema_version': 1,
                    'source': {'id': video.stem, 'video': str(video), 'video_sha256': video_hash,
                               'fps': fps, 'frame_count': total},
                    'range_inclusive': [frames[0], frames[-1]], 'samples': samples}
        write_json(output / 'evidence.json', evidence)
        review = {'schema_version': 1, 'evidence_sha256': file_sha256(output / 'evidence.json'),
                  'scope': 'unconfigured', 'taxonomy': {'meat': '肉类；不推断生熟', 'vegetable': '植物食材'},
                  'shots': [], 'board_bindings': [], 'policies': [],
                  'settings': {'confirmations': 2, 'max_gap_seconds': .3},
                  'observations': [
                      {'id': sample['id'], 'sample_id': sample['id'], 'approved': False,
                       'shot_id': '', 'board_id': '', 'target_id': '', 'food': 'unknown',
                       'contact': 'unknown', 'reviewed_by': '', 'note': ''} for sample in samples]}
        write_json(output / 'review.json', review)
        write_json(output / 'package_status.json', {'state': 'complete', 'frames': len(samples)})
        return evidence, review
    except Exception as exc:
        if output.exists():
            write_json(output / 'package_status.json', {'state': 'failed', 'error': str(exc)})
        raise
    finally:
        capture.release()


def verify_source_video(source, samples, video_override=None):
    import cv2
    from PIL import Image

    video = Path(video_override or text(source.get('video'), 'source.video')).resolve()
    if not video.is_file() or file_sha256(video) != source['video_sha256']:
        fail('source video file hash mismatch or unavailable')
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if (not capture.isOpened() or not finite_number(fps) or abs(fps - source['fps']) > 1e-6
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != source['frame_count']):
            fail('source video metadata mismatch')
        for sample in samples.values():
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, sample['frame']):
                fail('source video seek failed')
            ok, pixels = capture.read()
            actual = capture.get(cv2.CAP_PROP_POS_FRAMES) - 1
            if not ok or not finite_number(actual) or abs(actual - sample['frame']) > .5:
                fail('source video exact frame unavailable')
            identity = image_identity(Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)))
            if any(sample.get(key) != identity[key] for key in identity):
                fail(f'source video pixels mismatch at frame {sample["frame"]}')
    finally:
        capture.release()
    return {'source_video_verified': True, 'video': str(video), 'decoded_samples': len(samples)}


def load_package(evidence_path, review_path, *, video_override=None, verify_video=True):
    """Validate the entire package before creating a replay or output files."""
    from PIL import Image

    evidence_path, review_path = Path(evidence_path), Path(review_path)
    evidence, review = read_json(evidence_path), read_json(review_path)
    if not isinstance(evidence, dict) or not isinstance(review, dict):
        fail('evidence and review must be objects')
    if evidence.get('schema_version') != 1 or review.get('schema_version') != 1:
        fail('unsupported schema_version')
    if review.get('evidence_sha256') != file_sha256(evidence_path):
        fail('review is bound to different evidence')
    source = mapping(evidence['source'], 'source')
    text(source['id'], 'source.id')
    digest(source['video_sha256'], 'source.video_sha256')
    fps, total = source['fps'], integer(source['frame_count'], 'frame_count')
    if not finite_number(fps) or fps <= 0 or not total:
        fail('invalid fps/frame_count')
    samples = indexed(evidence.get('samples'), 'samples')
    if not samples:
        fail('empty evidence')
    seen_frames = set()
    for sample in samples.values():
        frame = integer(sample.get('frame'), 'sample.frame')
        if frame >= total or frame in seen_frames:
            fail('invalid or duplicate source frame')
        seen_frames.add(frame)
        image_path = attached_file(evidence_path.parent, sample['image'])
        if file_sha256(image_path) != digest(sample['image_sha256'], 'image_sha256'):
            fail('source image file hash mismatch')
        with Image.open(image_path) as image:
            identity = image_identity(image)
        if any(sample.get(key) != identity[key] for key in identity):
            fail('source image pixels/dimensions mismatch')
        model = sample.get('model_review')
        if model is not None:
            model = mapping(model, 'model_review')
            binding = mapping(model.get('source'), 'model_review.source')
            if (binding.get('video_sha256') != source['video_sha256'] or binding.get('frame') != frame
                    or any(binding.get(key) != identity[key] for key in identity)):
                fail('model archive is bound to different source pixels')
    if evidence.get('range_inclusive') != [min(seen_frames), max(seen_frames)]:
        fail('sample range mismatch')
    if review.get('scope') not in SCOPES:
        fail('invalid review scope')
    taxonomy = review.get('taxonomy')
    if not isinstance(taxonomy, dict) or not taxonomy or 'unknown' in taxonomy:
        fail('declare a taxonomy without the reserved unknown category')
    for key, description in taxonomy.items():
        text(key, 'taxonomy.code')
        text(description, 'taxonomy.description')
    shots = indexed(review.get('shots'), 'shots')
    for shot in shots.values():
        interval(shot, 0, total - 1, 'shot')
        reviewed(shot, 'shot')
    ordered = sorted(shots.values(), key=lambda r: r['start_frame'])
    if any(a['end_frame'] >= b['start_frame'] for a, b in zip(ordered, ordered[1:])):
        fail('shot intervals overlap')
    boards = indexed(review.get('board_bindings'), 'board_bindings')
    for board in boards.values():
        shot = shots.get(board.get('shot_id'))
        if shot is None:
            fail('board binding has no reviewed shot')
        interval(board, shot['start_frame'], shot['end_frame'], 'board binding')
        reviewed(board, 'board binding')
    policies = indexed(review.get('policies'), 'policies')
    for rule in policies.values():
        board = boards.get(rule.get('board_id'))
        if board is None or board['shot_id'] != rule.get('shot_id'):
            fail('policy has no matching board/shot binding')
        interval(rule, board['start_frame'], board['end_frame'], 'policy')
        reviewed(rule, 'policy')
        if rule.get('scope') != review['scope'] or review['scope'] == 'unconfigured':
            fail('mixed or unconfigured policy scope')
        for key in ('allowed_foods', 'prohibited_foods'):
            values = rule.get(key)
            if (not isinstance(values, list) or any(not isinstance(v, str) or v not in taxonomy for v in values)
                    or len(values) != len(set(values))):
                fail(f'policy.{key}: unique declared food codes required')
        if set(rule['allowed_foods']) & set(rule['prohibited_foods']) or not (rule['allowed_foods'] or rule['prohibited_foods']):
            fail('policy allowed/prohibited lists conflict or are empty')
        artifact = mapping(rule['evidence'], 'policy.evidence')
        artifact_path = attached_file(review_path.parent, artifact['path'])
        if file_sha256(artifact_path) != digest(artifact['sha256'], 'policy evidence SHA256'):
            fail('policy evidence hash mismatch')
    rules = list(policies.values())
    for i, rule in enumerate(rules):
        for other in rules[i + 1:]:
            if (rule['board_id'] == other['board_id'] and rule['shot_id'] == other['shot_id']
                    and max(rule['start_frame'], other['start_frame']) <= min(rule['end_frame'], other['end_frame'])):
                fail('overlapping board-use policies')
    observations = indexed(review.get('observations'), 'observations')
    identities, reviewed_captures = {}, set()
    for row in observations.values():
        if row.get('sample_id') not in samples or type(row.get('approved')) is not bool:
            fail('observation requires an existing sample and boolean approval')
        if row.get('food') not in set(taxonomy) | {'unknown'} or row.get('contact') not in CONTACTS:
            fail('observation has unknown food/contact code')
        if not row['approved']:
            continue
        reviewed(row, 'observation')
        sample = samples[row['sample_id']]
        board = boards.get(row.get('board_id'))
        if (board is None or board['shot_id'] != row.get('shot_id') or
                not board['start_frame'] <= sample['frame'] <= board['end_frame']):
            fail('approved observation has no matching board generation/shot interval')
        target = text(row.get('target_id'), 'target_id')
        key = row['shot_id'], row['board_id'], target
        capture_key = (*key, sample['frame'])
        if capture_key in reviewed_captures:
            fail('duplicate reviewed capture/target')
        reviewed_captures.add(capture_key)
        if row['food'] != 'unknown':
            if key in identities and identities[key] != row['food']:
                fail('target food changes without a new identity')
            identities[key] = row['food']
    settings = mapping(review.get('settings', {}), 'settings')
    confirmations, gap = settings.get('confirmations', 2), settings.get('max_gap_seconds', .3)
    if type(confirmations) is not int or confirmations < 1 or not finite_number(gap) or gap < 0:
        fail('invalid event confirmation/gap settings: finite gap required')
    evidence['verification'] = (verify_source_video(source, samples, video_override) if verify_video
                                else {'source_video_verified': False, 'decoded_samples': 0,
                                      'note': 'Explicit archive-only validation; not a verified video binding.'})
    return evidence, review


def replay_package(evidence, review):
    source = evidence['source']
    if review['scope'] == 'verified_site' and not evidence.get('verification', {}).get('source_video_verified'):
        fail('site replay requires verified source video binding')
    samples = {r['id']: r for r in evidence['samples']}
    policies = {r['id']: r for r in review['policies']}
    settings = review.get('settings', {})
    replay = Replay(source['fps'], confirmations=settings.get('confirmations', 2),
                    max_gap_seconds=settings.get('max_gap_seconds', .3))
    audit, schedule = [], []
    for shot in review['shots']:
        schedule.append((shot['start_frame'], 0, 'shot', shot))
    for board in review['board_bindings']:
        schedule.append((board['end_frame'] + 1, 1, 'retire_board', board))
    for row in review['observations']:
        sample = samples[row['sample_id']]
        if not row['approved']:
            audit.append({'observation_id': row['id'], 'sample_id': sample['id'], 'frame': sample['frame'],
                          'outcome': 'needs_review', 'reason': 'unapproved_observation'})
        else:
            schedule.append((sample['frame'], 2, 'observation', row))
    # Model payloads are not a source of actions or clock advances.
    evidence_refs = {}
    end = evidence['range_inclusive'][1]
    for frame, _, action, item in sorted(schedule, key=lambda event: event[:2]):
        if frame > end:
            continue
        if action == 'shot':
            replay.start_shot(item['id'], frame)
        elif action == 'retire_board':
            replay.replace_board(item['id'], frame)
        else:
            matching = [p for p in policies.values() if p['board_id'] == item['board_id']
                        and p['shot_id'] == item['shot_id'] and p['start_frame'] <= frame <= p['end_frame']]
            rule = matching[0] if matching else None
            policy = None if rule is None else Policy(
                rule['id'], rule['board_id'], rule['shot_id'], frozenset(rule['allowed_foods']),
                rule['start_frame'], rule['end_frame'], rule['scope'], rule['evidence']['sha256'],
                prohibited=frozenset(rule['prohibited_foods']))
            food = '' if item['food'] == 'unknown' else item['food']
            observation = Evidence(frame, frame, item['shot_id'], item['board_id'], item['target_id'],
                                   food, item['contact'], 'validated_review')
            replay.observe(observation, policy)
            audit.append({'observation_id': item['id'], 'sample_id': item['sample_id'],
                          **replay.log[-1], 'policy_id': rule['id'] if rule else None})
            evidence_refs[(item['shot_id'], item['board_id'], item['target_id'], frame)] = item['id']
    events = []
    for index, episode in enumerate(replay.finish(end)):
        event = asdict(episode)
        event['kind'] = 'site_rule_conflict' if episode.kind == 'site_misuse' else episode.kind
        event.update({'id': f'event-{index + 1}', 'source_id': source['id'], 'video_sha256': source['video_sha256'],
                      'scope': review['scope'], 'first_supported_frame': episode.frames[0],
                      'last_supported_frame': episode.frames[-1],
                      'first_supported_seconds': episode.frames[0] / source['fps'],
                      'last_supported_seconds': episode.frames[-1] / source['fps'],
                      'confirmation_delay_source_seconds': (episode.confirmed_at - episode.frames[0]) / source['fps'],
                      'observation_ids': [evidence_refs[(episode.shot, episode.board, episode.target, frame)]
                                          for frame in episode.frames],
                      'evidence_frames': [{key: sample[key] for key in
                                           ('id', 'frame', 'image', 'image_sha256', 'pixel_sha256', 'pixel_hash_kind')}
                                          for sample in samples.values() if sample['frame'] in episode.frames],
                      'policy': policies[episode.policy_id], 'status': 'needs_review',
                      'compliance_determined': False,
                      'boundary_note': '稀疏证据帧范围；关闭帧不是物理离板时刻，不外推未采样帧。'})
        events.append(event)
    return {'schema_version': 1, 'source': source, 'scope': review['scope'],
            'source_verification': evidence.get('verification', {'source_video_verified': False}),
            'implementation': {'entry_sha256': file_sha256(__file__),
                               'engine_sha256': file_sha256(Path(__file__).with_name('misuse_event_engine.py'))},
            'replay_clock': 'offline_source_frames', 'online_latency_measured': False,
            'summary': {'samples': len(samples), 'observations': len(audit), 'events': len(events),
                        'events_by_kind': dict(Counter(e['kind'] for e in events)),
                        'outcomes': dict(Counter(r['outcome'] for r in audit)),
                        'model_records_archived': sum(s.get('model_review') is not None for s in samples.values())},
            'events': events, 'observations': sorted(audit, key=lambda r: (r['frame'], r['observation_id'])),
            'compliance_determined': False,
            'limitations': '按提交的人工核验及用途文档回放，不自动验证记录真实性，不评价全景合规或在线准确率。'}


def write_report(result, output):
    output = Path(output)
    if output.exists():
        fail('output directory already exists')
    output.mkdir(parents=True)
    write_json(output / 'events.json', result)
    lines = ['# 案板用途与接触事件回放', '', f"范围：{result['scope']}；源片：{result['source']['id']}",
             '', '这是按源视频时间的离线回放。事件为所提供证据与规则的冲突，不代表自动认定现场违规。',
             '', '| 事件 | 类型 | 首个支持帧 | 最后支持帧 | 关闭帧 | 关闭原因 |',
             '| --- | --- | ---: | ---: | ---: | --- |']
    for event in result['events']:
        lines.append(f"| {event['id']} | {event['kind']} | {event['first_supported_frame']} | "
                     f"{event['last_supported_frame']} | {event['closed_at']} | {event['close_reason']} |")
    if not result['events']:
        lines += ['', '没有形成已确认的规则冲突事件；不能据此证明合规。']
    lines += ['', '逐条状态：', '', '```json', json.dumps(result['summary'], ensure_ascii=False, indent=2),
              '```', '', result['limitations']]
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='导出待填写的证据包；不自动批准模型意见')
    prepare.add_argument('--video', type=Path, required=True)
    selection = prepare.add_mutually_exclusive_group(required=True)
    selection.add_argument('--frames', help='逗号分隔的从零开始的帧号')
    selection.add_argument('--timeline', type=Path, help='上一阶段 timeline_gated.json，仅导出其中已复核源帧')
    prepare.add_argument('--output-dir', type=Path, required=True)
    replay = commands.add_parser('replay', help='验证完整证据包后，按源时间输出去重事件')
    replay.add_argument('--evidence', type=Path, required=True)
    replay.add_argument('--review', type=Path, required=True)
    replay.add_argument('--output-dir', type=Path, required=True)
    replay.add_argument('--video', type=Path, help='原片移动后的路径；仍必须通过原SHA和帧像素核验')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            model_rows = None
            if args.timeline:
                timeline = read_json(args.timeline)
                model_rows = {}
                for row in timeline:
                    if 'vlm_review' not in row:
                        continue
                    frame = integer(row['frame'], 'timeline.frame')
                    if frame in model_rows:
                        fail('duplicate model capture')
                    model_rows[frame] = row['vlm_review']
                frames = list(model_rows)
            else:
                frames = [int(value) for value in args.frames.split(',')]
            prepare_package(args.video, frames, args.output_dir, model_rows)
            print(args.output_dir / 'review.json')
        else:
            evidence, review = load_package(args.evidence, args.review, video_override=args.video)
            result = replay_package(evidence, review)
            result['inputs'] = {'evidence_sha256': file_sha256(args.evidence), 'review_sha256': file_sha256(args.review),
                                'evidence_file': str(args.evidence.resolve()), 'review_file': str(args.review.resolve()),
                                'code_sha256': file_sha256(__file__)}
            write_report(result, args.output_dir)
            print(json.dumps(result['summary'], ensure_ascii=False))
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
