"""复核 fish 事件的 out_of_view 14 帧：这些帧里到底还能不能看见板？

背景：`occlusion_phase1_readonly` 已指出"鱼生旧 21 负帧里多数其实仍可见板"。
若这次这 14 帧也大多仍有板，则候选模型在这批帧上报板是**正确行为**，
"候选在 fish 上残留 9/14" 的说法就不成立。

本脚本只抽帧 + 出联系表，标签由人工随后写入。
"""
import json
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
INBOX = ROOT / '待导入视频'
OUT = BASE / 'fish_outofview_review'
FRAMES = [2322, 2328, 2334, 2340, 2346, 2352, 2358, 2364, 2370, 2376, 2382, 2388, 2394, 2400]
BVID = 'BV1wS4y1T78o'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    video = next(INBOX.glob(f'*{BVID}*.mp4'))
    capture = cv2.VideoCapture(str(video))
    records = []
    for frame in FRAMES:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        if not ok:
            continue
        path = OUT / ('f%04d.jpg' % frame)
        cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        records.append({'frame': frame, 'file': str(path)})
    capture.release()
    (OUT / 'frames.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')

    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf', 14)
    canvas = Image.new('RGB', (320 * 4, 215 * 4), 'white')
    for slot, record in enumerate(records):
        image = Image.open(record['file']).convert('RGB').resize((320, 180), Image.LANCZOS)
        x, y = (slot % 4) * 320, (slot // 4) * 215
        canvas.paste(image, (x, y))
        ImageDraw.Draw(canvas).text((x + 3, y + 183), 'F%d' % record['frame'], fill='black', font=font)
    canvas.save(OUT / 'grid.jpg', quality=90)
    print('frames', len(records))


if __name__ == '__main__':
    main()
