from pathlib import Path

p = Path(r'D:\CodexProjects\board-misuse\outputs\run_video_guard.py')
text = p.read_text(encoding='utf-8')

text = text.replace(
    "    parser.add_argument('--smooth', type=int, default=3, help='时间平滑窗口（取众数）；1=不平滑')",
    "    parser.add_argument('--smooth', type=int, default=3, help='时间平滑窗口（取众数）；1=不平滑')\n"
    "    parser.add_argument('--min-segment', type=int, default=3, help='短于该样本数的段并入相邻段（滞回）')")

MARKER = "    segments, current = [], None"
MERGE = '''    # 滞回：把过短的段并入相邻段，避免 1 秒级抖动把"段"切碎
    if args.min_segment and args.min_segment > 1:
        changed = True
        while changed:
            changed = False
            runs, current_status, count = [], None, 0
            for row in rows:
                if row['status'] != current_status:
                    if current_status is not None:
                        runs.append([current_status, count, len(runs)])
                    current_status, count = row['status'], 0
                count += 1
            if current_status is not None:
                runs.append([current_status, count, len(runs)])
            if len(runs) > 1:
                shortest = min(runs, key=lambda r: r[1])
                if shortest[1] < args.min_segment:
                    index = shortest[2]
                    target = runs[index - 1][0] if index > 0 else runs[index + 1][0]
                    position = 0
                    for row in rows:
                        if position == index:
                            row['status'] = target
                        position += 1 if row['status'] == runs[index][0] and position == index else 0
                    # 直接按段索引重写，避免逐行指针出错
                    row_index, run_index, last_status = 0, 0, None
                    for row in rows:
                        if row['status'] != last_status:
                            run_index += 0
                            last_status = row['status']
                    rebuilt, run_no, previous = [], 0, None
                    for row in rows:
                        if row['status'] != previous:
                            run_no += 1
                            previous = row['status']
                        rebuilt.append((run_no, row))
                    for run_no, row in rebuilt:
                        if run_no - 1 == index:
                            row['status'] = target
                    changed = True

'''
if '滞回' not in text:
    text = text.replace(MARKER, MERGE + MARKER, 1)

p.write_text(text, encoding='utf-8')
print('patched min-segment')
