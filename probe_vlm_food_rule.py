"""规则层第二个探针：用 Qwen3-VL-4B 判断"板旁边有没有食材"，替代失效的食材检测器。

为什么换：`probe_food_cooccurrence.py` 显示食物检测器在盲测集 70 个"present"帧里
**59 帧一个食材框都没有**（foodseg_2cls 太弱），于是"有食材才判 present"的规则把召回砍到 10/70。

本探针只问 VLM（一次一帧，输出 boards/food 的框），规则仍是"有板且有食材才保留"：
  · 白纸 4 帧（board 检测器判 present 的那些）→ 期望 VLM 不给 food（或直接不给 board）
  · 盲测集抽样 12 帧有板（含空板与切配）→ 看保留率
  · fish 装盆 1 帧 → 对照
"""
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / 'experiments' / 'food_cooccurrence_rule_20261208'
PHASE0 = BASE / 'experiments' / 'occlusion_phase0'
CLIP = BASE / 'experiments' / 'video_guard_runs' / 'canteen_checked'
FISH = BASE / 'experiments' / 'occlusion_exit_20261206' / 'fish_outofview_review'
PROMPT = ("Ignore subtitles. Locate visible cutting boards and visible food (including food lying on a board). "
          "Return JSON only with keys boards and food; each value is a list of bounding boxes "
          "[x1,y1,x2,y2], normalized integers 0 to 1000. Empty lists if absent. "
          "Do not include hands, knives, paper, clipboards, documents or screens as boards or food.")


def main():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    record = json.loads((BASE / 'experiments' / 'qwen4b_frozen_baseline' / 'download_status.json')
                        .read_text(encoding='utf-8'))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        record['folder'], dtype=torch.bfloat16, device_map='cuda:0',
        attn_implementation='sdpa', local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(record['folder'], local_files_only=True)

    def ask(path):
        image = Image.open(path).convert('RGB')
        image.thumbnail((512, 512))
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                                                {'type': 'text', 'text': PROMPT}]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=300, do_sample=False)
        return processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    labels = json.loads((PHASE0 / 'labels_blind.json').read_text(encoding='utf-8'))['labels']
    board_names = [n for n, e in sorted(labels.items()) if e['board_present'] == 'yes']
    sample = [board_names[i] for i in range(0, len(board_names), max(1, len(board_names) // 12))][:12]

    cases = [(CLIP / f'f{n}.jpg', 'clipboard') for n in ('00036', '00039', '01212', '01215')]
    cases += [(PHASE0 / 'frames' / n, 'blind_board') for n in sample]
    cases += [(p, 'fish_absent') for p in sorted(FISH.glob('f*.jpg'))[:1]]

    rows = []
    for path, kind in cases:
        if not path.exists():
            continue
        answer = ask(path)
        try:
            payload = json.loads(re.search(r'\{.*\}', answer, re.S).group(0))
        except Exception:
            payload = {'boards': [], 'food': [], 'parse_error': True}
        rows.append({'frame': path.name, 'kind': kind,
                     'boards': len(payload.get('boards') or []),
                     'food': len(payload.get('food') or []),
                     'kept_with_rule': bool(payload.get('boards')) and bool(payload.get('food'))})
        print(rows[-1], flush=True)

    summary = {}
    for kind in ('clipboard', 'blind_board', 'fish_absent'):
        subset = [r for r in rows if r['kind'] == kind]
        summary[kind] = {'frames': len(subset),
                         'with_board': sum(1 for r in subset if r['boards'] > 0),
                         'with_food': sum(1 for r in subset if r['food'] > 0),
                         'kept_with_rule': sum(1 for r in subset if r['kept_with_rule'])}
    (OUT / 'vlm_food_rule.json').write_text(json.dumps({'summary': summary, 'rows': rows,
                                                         'prompt': PROMPT}, ensure_ascii=False, indent=2),
                                             encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
