"""在"宽松模式"（允许空板）下重跑食堂巡检的闸门，并与严格模式对比。

用 Python 解析所有路径（避免 PowerShell 传中文路径时的编码问题），
通过 subprocess 调 apply_vlm_gate.py（vlm 环境），再汇总两种模式的数字。
"""
import json
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNS = BASE / 'experiments' / 'video_guard_runs'
VLM_PY = BASE.parent / 'work' / 'vlm-env' / 'Scripts' / 'python.exe'
VIDEO = next((BASE.parent / '待导入视频').glob('*BV1bY4y1Y7v5*.mp4'))


def canteen_run():
    return next(p for p in RUNS.iterdir() if p.is_dir() and 'BV1bY4y1Y7v5' in p.name)


def main():
    strict_dir = canteen_run()
    lenient_dir = RUNS / 'canteen_lenient'
    lenient_dir.mkdir(exist_ok=True)
    source = strict_dir / 'timeline.json'
    (lenient_dir / 'timeline.json').write_bytes(source.read_bytes())

    env = {'PYTHONIOENCODING': 'utf-8'}
    import os
    environ = dict(os.environ, **env)
    completed = subprocess.run([str(VLM_PY), str(BASE / 'apply_vlm_gate.py'), str(VIDEO),
                                str(lenient_dir), '--allow-empty-board'],
                               capture_output=True, text=True, encoding='utf-8', errors='replace',
                               env=environ, cwd=str(BASE))
    print('returncode', completed.returncode)
    print((completed.stdout or '')[-400:])
    print((completed.stderr or '')[-400:])

    strict = json.loads((strict_dir / 'summary_gated.json').read_text(encoding='utf-8'))
    lenient = json.loads((lenient_dir / 'summary_gated.json').read_text(encoding='utf-8'))
    print(json.dumps({'strict': strict, 'lenient': lenient}, ensure_ascii=False, indent=1))
    (BASE / 'experiments' / 'video_guard_runs' / 'gate_modes_comparison.json').write_text(
        json.dumps({'strict': strict, 'lenient': lenient}, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
