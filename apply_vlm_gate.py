"""离线源帧复核；默认允许空板，--require-food 仅加同帧共现筛选（不证明接触）。

python apply_vlm_gate.py <视频> <检测输出目录> --output-dir <新复核目录>
只复核 timeline 的 present 采样点；不更新实时状态或确认错用事件。
"""
import argparse
import json
import math
from pathlib import Path

from board_food_review import file_sha256, gated_status, image_identity, make_review


def decide(boards, food, allow_empty_board=False):
    """Legacy boolean helper for already validated boxes; CLI uses gated_status instead."""
    if not boards:
        return False
    if allow_empty_board:
        return True
    return bool(food)


def runs_of(rows, key='status'):
    runs, start = [], 0
    for index in range(1, len(rows) + 1):
        if index == len(rows) or rows[index][key] != rows[start][key]:
            runs.append({'status': rows[start][key], 'start': rows[start]['seconds'],
                         'end': rows[index - 1]['seconds'], 'frames': index - start})
            start = index
    return runs


def review_timeline(timeline, capture, reviewer, source, *, require_food=False):
    """Bind each independent answer to its extracted frame; never carry answers forward."""
    import cv2
    from PIL import Image
    rows, calls = [], 0
    for original in timeline:
        row = dict(original)
        rows.append(row)
        if row['status'] != 'present':
            row['status_gated'] = row['status']
            continue
        binding = dict(source) | {'frame': row['frame'], 'seconds': row['seconds']}
        if 'shot_id' in row:
            binding['shot_id'] = row['shot_id']
        seek_ok = capture.set(cv2.CAP_PROP_POS_FRAMES, row['frame'])
        ok, frame = capture.read() if seek_ok else (False, None)
        if not ok:
            review = make_review('', binding, error='frame_read_failed')
        else:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            binding.update(image_identity(image))
            actual_frame = capture.get(cv2.CAP_PROP_POS_FRAMES) - 1
            binding['decoded_frame'] = actual_frame if math.isfinite(actual_frame) else None
            if (not math.isfinite(actual_frame) or abs(actual_frame - row['frame']) > 0.5 or
                    ('pixel_sha256' in row and row['pixel_sha256'] != binding['pixel_sha256'])):
                review = make_review('', binding, error='source_frame_mismatch')
                review['performed'] = False
            else:
                review = reviewer(image, dict(binding))
                calls += 1
                if review.get('source') != binding:
                    review = make_review('', binding, error='source_frame_mismatch')
        row['vlm_review'] = review
        row['vlm_boards'] = len(review['boards']) if review['valid'] else None
        row['vlm_food'] = len(review['food']) if review['valid'] else None
        row['status_gated'] = gated_status(row['status'], review, require_food=require_food)
    return rows, calls


def validate_source(video, metadata):
    """Legacy runs can only be path-bound; new runs verify the original video hash."""
    if not video.is_file():
        raise ValueError('视频不存在')
    if not metadata.get('video') or Path(metadata['video']).resolve() != video.resolve():
        raise ValueError('视频与检测输出的源路径不匹配')
    digest = file_sha256(video)
    if 'video_sha256' in metadata and metadata['video_sha256'] != digest:
        raise ValueError('视频 SHA256 与检测时不匹配')
    return {'video': str(video.resolve()), 'video_sha256': digest,
            'video_hash_kind': 'file_bytes',
            'detector_binding': 'sha256' if metadata.get('video_sha256') else 'legacy_path_only'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--require-food', action='store_true', help='附加同帧共现筛选，不证明板上接触')
    mode.add_argument('--allow-empty-board', action='store_true', help='兼容旧参数；现在已默认允许空板')
    args = parser.parse_args()
    out = args.output_dir or args.run_dir
    outputs = [out / name for name in ('timeline_gated.json', 'segments_gated.json', 'summary_gated.json')]
    if any(path.exists() for path in outputs):
        parser.error('复核结果已存在，请用 --output-dir 指定新目录')
    try:
        metadata = json.loads((args.run_dir / 'summary.json').read_text(encoding='utf-8'))
        source = validate_source(args.video, metadata)
        timeline_path = args.run_dir / 'timeline.json'
        timeline = json.loads(timeline_path.read_text(encoding='utf-8'))
        if not isinstance(timeline, list):
            raise ValueError('timeline 必须是列表')
        for row in timeline:
            if (not isinstance(row, dict) or type(row.get('frame')) is not int or row['frame'] < 0
                    or row.get('status') not in ('present', 'absent', 'uncertain')
                    or type(row.get('seconds')) not in (int, float)
                    or not math.isfinite(row['seconds']) or row['seconds'] < 0):
                raise ValueError('timeline 包含非法采样记录')
        source['timeline_sha256'] = file_sha256(timeline_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    import cv2
    from review_combined import load_vlm, review_board_food
    capture = cv2.VideoCapture(str(args.video))
    try:
        if not capture.isOpened():
            parser.error('无法打开视频')
        vlm = load_vlm() if any(r['status'] == 'present' for r in timeline) else None
        rows, calls = review_timeline(timeline, capture,
            lambda image, binding: review_board_food(image, vlm, binding), source,
            require_food=args.require_food)
    finally:
        capture.release()

    runs = runs_of(rows, key='status_gated')
    summary = {'video': str(args.video), 'samples': len(rows), 'source': source,
               'present_before': sum(1 for r in timeline if r['status'] == 'present'),
               'present_after': sum(1 for r in rows if r['status_gated'] == 'present'),
               'downgraded': sum(r['status'] == 'present' and r['status_gated'] != 'present' for r in rows),
               'vlm_calls': calls,
               'invalid_reviews': sum(not r['vlm_review']['valid'] for r in rows if 'vlm_review' in r),
               'segments_before': len(runs_of(timeline)), 'segments_after': len(runs),
               'allow_empty_board': not args.require_food,
               'scope': 'offline_source_frames_only', 'compliance_determined': False,
               'note': '只复核原 present 点；共现不证明接触；legacy_path_only 无检测时视频哈希可核验'}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'timeline_gated.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'segments_gated.json').write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'summary_gated.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
