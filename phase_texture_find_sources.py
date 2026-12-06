"""为"纹理自参照"找更多机位：需要固定机位，且有"板离开"与"板在但外观变化"两类段落。

检索思路：清洗/更换砧板、固定机位备菜、案板拿走又放回。
只检索+下载+抽帧+出联系表，不做特征评估（下一步再算）。
"""
import json
import re
import subprocess
from pathlib import Path

import cv2
import requests

BASE = Path(__file__).resolve().parent
INBOX = BASE / '待导入视频'
OUT = BASE / 'experiments' / 'occlusion_texture_sources_20261206'
PY = BASE.parent / 'work' / 'board-env' / 'Scripts' / 'python.exe'
UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/126.0 Safari/537.36')
BV = re.compile(r'BV[0-9A-Za-z]{10}')
KEYWORDS = ['砧板 清洗 拿开', '换菜板 厨房', '固定机位 备菜 全程', '厨房 台面 洗砧板']
BAD = ['游戏', '动画', '测评', '开箱', '装修', '推荐', '神器', '避坑', '探店', '直播', '广告', '教程']
WANT = ['砧板', '菜板', '案板', '备菜', '厨房', '清洗']


def seen():
    found = set()
    for path in BASE.rglob('*'):
        if path.is_dir() or path.suffix.lower() not in {'.json', '.txt', '.md', '.py'}:
            continue
        try:
            found.update(m.group(0) for m in BV.finditer(path.read_text(encoding='utf-8', errors='ignore')))
        except Exception:
            continue
    return found


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    used = seen()
    candidates = {}
    for keyword in KEYWORDS:
        try:
            rows = (requests.get('https://api.bilibili.com/x/web-interface/search/type',
                                 params={'search_type': 'video', 'keyword': keyword},
                                 headers={'User-Agent': UA, 'Referer': 'https://www.bilibili.com/'},
                                 timeout=25).json().get('data') or {}).get('result') or []
        except Exception as exc:
            print('search failed', keyword, exc)
            continue
        for row in rows:
            bvid = row.get('bvid')
            title = re.sub('<[^>]+>', '', row.get('title', ''))
            if not bvid or bvid in used or bvid in candidates:
                continue
            if not any(word in title for word in WANT):
                continue
            if any(word in title for word in BAD):
                continue
            candidates[bvid] = {'title': title, 'duration': row.get('duration'), 'play': row.get('play')}
    picks = sorted(candidates.items(), key=lambda kv: -(kv[1]['play'] or 0))[:4]
    print('picked', [(b, v['title'][:24]) for b, v in picks])

    records = []
    for bvid, info in picks:
        subprocess.run([str(PY), '-m', 'yt_dlp', '--no-warnings', '-f', '30032/30016/30064/best',
                        '-o', str(INBOX / '%(title).40s [%(id)s].%(ext)s'),
                        f'https://www.bilibili.com/video/{bvid}'], capture_output=True)
        video = next(INBOX.glob(f'*{bvid}*.mp4'), None)
        if video is None:
            print('download failed', bvid)
            continue
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total / fps
        for k in range(24):
            seconds = round(duration * (0.03 + 0.94 * k / 23), 2)
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(seconds * fps))
            ok, frame = capture.read()
            if not ok:
                continue
            name = '%s_%06.1fs.jpg' % (bvid, seconds)
            path = OUT / 'frames' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            records.append({'bvid': bvid, 'title': info['title'], 'seconds': seconds,
                            'duration': round(duration, 1), 'file': str(path)})
        capture.release()
        print(bvid, 'duration', round(duration, 1))

    (OUT / 'manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')

    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf', 12)
    for bvid, _ in picks:
        frames = [r for r in records if r['bvid'] == bvid]
        if not frames:
            continue
        canvas = Image.new('RGB', (240 * 6, 150 * 4), 'white')
        for slot, record in enumerate(frames[:24]):
            image = Image.open(record['file']).convert('RGB').resize((240, 135), Image.LANCZOS)
            x, y = (slot % 6) * 240, (slot // 6) * 150
            canvas.paste(image, (x, y))
            ImageDraw.Draw(canvas).text((x + 2, y + 136), '%.0fs' % record['seconds'], fill='black', font=font)
        canvas.save(OUT / ('sheet_%s.jpg' % bvid), quality=88)
        print('sheet', bvid)


if __name__ == '__main__':
    main()
