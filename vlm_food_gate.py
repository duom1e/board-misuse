"""VLM 食材闸门：对"检测器已判 present"的帧做一次异步复核，只有同时看到板 + 食材才保留。

为什么：规则层用 YOLO 食材框做闸门会把召回砍到 10/70（食材检测器太弱）；
用 Qwen3-VL-4B 抽样 12 帧实测保留 10/12、白纸 4/4 全拒，说明这条闸门可行。
本脚本把它跑满：盲测集全部"present"帧 + 巡检白纸帧，输出逐帧裁决。

用法（vlm 环境）：
    python vlm_food_gate.py            # 跑默认清单
输出：experiments/food_cooccurrence_rule_20261208/vlm_food_gate_full.json
"""
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / 'experiments' / 'food_cooccurrence_rule_20261208'
PHASE0 = BASE / 'experiments' / 'occlusion_phase0'
CLIP = BASE / 'experiments' / 'video_guard_runs' / 'canteen_checked'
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
    cases = [(PHASE0 / 'frames' / n, 'blind_board', e) for n, e in sorted(labels.items())
             if e['board_present'] == 'yes']
    cases += [(p, 'clipboard', None) for p in sorted(CLIP.glob('f*.jpg'))]

    rows = []
    for path, kind, entry in cases:
        if not path.exists():
            continue
        answer = ask(path)
        try:
            payload = json.loads(re.search(r'\{.*\}', answer, re.S).group(0))
        except Exception:
            payload = {'boards': [], 'food': [], 'parse_error': True}
        rows.append({'frame': path.name, 'kind': kind,
                     'level': entry['occlusion_level'] if entry else None,
                     'boards': len(payload.get('boards') or []),
                     'food': len(payload.get('food') or []),
                     'parse_error': payload.get('parse_error', False),
                     'kept': bool(payload.get('boards')) and bool(payload.get('food'))})
        print(rows[-1], flush=True)
        if len(rows) % 10 == 0:
            (OUT / 'vlm_food_gate_full.json').write_text(
                json.dumps({'partial': True, 'rows': rows}, ensure_ascii=False, indent=1), encoding='utf-8')

    summary = {}
    for kind in ('blind_board', 'clipboard'):
        subset = [r for r in rows if r['kind'] == kind]
        summary[kind] = {'frames': len(subset),
                         'kept': sum(1 for r in subset if r['kept']),
                         'with_board': sum(1 for r in subset if r['boards'] > 0),
                         'with_food': sum(1 for r in subset if r['food'] > 0),
                         'parse_errors': sum(1 for r in subset if r['parse_error'])}
    (OUT / 'vlm_food_gate_full.json').write_text(
        json.dumps({'partial': False, 'prompt': PROMPT, 'summary': summary, 'rows': rows},
                   ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
