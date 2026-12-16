"""Run source-frame integration smoke checks with real registered detectors and a local VLM."""
import argparse
import json
from pathlib import Path

import review_combined as rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path, nargs='+')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() or any(not p.is_file() for p in args.images):
        parser.error('Use existing images and a new output directory')
    args.output_dir.mkdir(parents=True)
    detectors, vlm = rc.load_detectors(), rc.load_vlm()
    rows = []
    for index, image in enumerate(args.images):
        result, overlay = rc.analyze(image, detectors, vlm, vlm_review='board-food', draw_overlay=True)
        out = args.output_dir / str(index)
        out.mkdir()
        (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        (out / 'review_report.md').write_text(rc.report_text(result), encoding='utf-8')
        overlay.save(out / 'review.jpg')
        joint = result['vlm_joint_review']
        assert joint['source']['image_sha256'] == result['sha256']
        assert not result['compliance_determined'] and not joint['physical_contact_verified']
        assert not result['presence_guard']['applied'] or not result['position_usable']
        row = {'image': str(image), 'presence': result['board_presence'],
               'position_usable': result['position_usable'], 'valid': joint['valid'],
               'food': joint['food_observation'], 'elapsed_seconds': joint['elapsed_seconds']}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (args.output_dir / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
