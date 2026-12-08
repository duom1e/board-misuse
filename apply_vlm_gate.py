"""对视频级结果做 VLM 食材复核：只处理"检测器判 present"的那些采样点。

用法（vlm 环境）：
    python apply_vlm_gate.py <视频> <视频级输出目录>

读 `<输出目录>/timeline.json`，把 status=present 的采样点重新抽帧、问 Qwen3-VL（boards + food），
同时给出板与食材才保留 present，否则降级为 `uncertain_vlm_no_food`。
结果写回同一目录：timeline_gated.json / segments_gated.json / summary_gated.json。
不改原文件，便于对比。
"""
import json
import re
import sys
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
PROMPT = ("Ignore subtitles. Locate visible cutting boards and visible food (including food lying on a board). "
          "Return JSON only with keys boards and food; each value is a list of bounding boxes "
          "[x1,y1,x2,y2], normalized integers 0 to 1000. Empty lists if absent. "
          "Do not include hands, knives, paper, clipboards, documents or screens as boards or food.")


def decide(boards, food, allow_empty_board=False):
    """闸门裁决：默认要求"板 + 食材"；allow_empty_board=True 时只要板。

    业务口径未定时，两种模式都保留：
      · 严格（默认）：板在但空着 → 降级 uncertain（宁可不下结论）
      · 宽松：只要看到板就保留 present（把"空板"当正常状态）
    解析失败时 boards/food 会是空列表，两种模式都会降级——这是有意为之（宁可丢板）。
    """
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


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    allow_empty = '--allow-empty-board' in sys.argv
    video = Path(args[0])
    out = Path(args[1])
    timeline = json.loads((out / 'timeline.json').read_text(encoding='utf-8'))

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    record = json.loads((BASE / 'experiments' / 'qwen4b_frozen_baseline' / 'download_status.json')
                        .read_text(encoding='utf-8'))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        record['folder'], dtype=torch.bfloat16, device_map='cuda:0',
        attn_implementation='sdpa', local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(record['folder'], local_files_only=True)

    def ask(image):
        image = image.copy()
        image.thumbnail((512, 512))
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                                                {'type': 'text', 'text': PROMPT}]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=300, do_sample=False)
        return processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    capture = cv2.VideoCapture(str(video))
    calls, downgraded = 0, 0
    for row in timeline:
        if row['status'] != 'present':
            row['status_gated'] = row['status']
            continue
        capture.set(cv2.CAP_PROP_POS_FRAMES, row['frame'])
        ok, frame = capture.read()
        if not ok:
            row['status_gated'] = row['status']
            continue
        answer = ask(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        calls += 1
        try:
            payload = json.loads(re.search(r'\{.*\}', answer, re.S).group(0))
            boards = payload.get('boards') or []
            food = payload.get('food') or []
        except Exception:
            boards, food = [], []
        keep = decide(boards, food, allow_empty_board=allow_empty)
        row['vlm_boards'] = len(boards)
        row['vlm_food'] = len(food)
        row['status_gated'] = row['status'] if keep else 'uncertain_vlm_no_food'
        if not keep:
            downgraded += 1
    capture.release()

    runs = runs_of(timeline, key='status_gated')
    summary = {'video': str(video), 'samples': len(timeline),
               'present_before': sum(1 for r in timeline if r['status'] == 'present'),
               'present_after': sum(1 for r in timeline if r['status_gated'] == 'present'),
               'downgraded': downgraded, 'vlm_calls': calls,
               'segments_before': len(runs_of(timeline)), 'segments_after': len(runs),
               'allow_empty_board': allow_empty,
               'note': '只对 present 采样点调用 VLM；其余沿用原状态'}
    (out / 'timeline_gated.json').write_text(json.dumps(timeline, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'segments_gated.json').write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'summary_gated.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
