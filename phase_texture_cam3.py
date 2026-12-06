"""机位 3 候选：BV1qB4y1G7P9（90s 沉浸式备菜，俯拍固定机位）抽帧 + 联系表。

目的：为纹理自参照判据补第 3 个机位；需要同一机位下"有板"和"无板（台面/容器）"两类帧。
"""
import json
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
INBOX = BASE / '待导入视频'
OUT = BASE / 'experiments' / 'occlusion_texture_sources_20261206' / 'cam3'
BVID = 'BV1qB4y1G7P9'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    video = next(INBOX.glob(f'*{BVID}*.mp4'))
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps
    records = []
    for k in range(30):
        seconds = round(duration * (0.02 + 0.90 * k / 29), 2)
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(seconds * fps))
        ok, frame = capture.read()
        if not ok:
            continue
        name = 'cam3_%06.1fs.jpg' % seconds
        path = OUT / name
        cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        records.append({'seconds': seconds, 'file': str(path), 'size': [int(frame.shape[1]), int(frame.shape[0])]})
    capture.release()
    (OUT / 'frames.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')

    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf', 12)
    canvas = Image.new('RGB', (240 * 6, 150 * 5), 'white')
    for slot, record in enumerate(records):
        image = Image.open(record['file']).convert('RGB').resize((240, 135), Image.LANCZOS)
        x, y = (slot % 6) * 240, (slot // 6) * 150
        canvas.paste(image, (x, y))
        ImageDraw.Draw(canvas).text((x + 2, y + 136), '%.0fs' % record['seconds'], fill='black', font=font)
    canvas.save(OUT / 'sheet.jpg', quality=88)
    print('frames', len(records), 'size', records[0]['size'] if records else None)


if __name__ == '__main__':
    main()
