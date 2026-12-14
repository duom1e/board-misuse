"""Render the pilot's fixed- and moving-camera results as a static figure."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "ranking_transfer_scores.json"
DEFAULT_OUTPUT = HERE / "候选排序与过滤对照.png"
CURVES = (
    ("交替置信度", "interleave", "before_veto", "#667793"),
    ("检测器一致性", "agreement", "before_veto", "#3587A0"),
    ("一致性 + 范围重合过滤", "agreement_context", "before_veto", "#246270"),
    ("一致性 + 全图复核", "agreement", "after_full", "#8163A7"),
    ("一致性 + 局部图复核", "agreement", "after_crop", "#BD5D35"),
)
METRICS = (
    ("全部食材定位", "matched", "known"),
    ("悬空食材定位", "held_matched", "held"),
    ("非食材区域误中", "negative_hits", "negative_n"),
)


def apply_font():
    normal = Path("C:/Windows/Fonts/msyh.ttc")
    bold = Path("C:/Windows/Fonts/msyhbd.ttc")
    for path in (normal, bold):
        fontManager.addfont(str(path))
    plt.rcParams["font.family"] = FontProperties(fname=str(normal)).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def render(data, output):
    apply_font()
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 7.1), sharex=True)
    figure.patch.set_facecolor("#F6F8FA")
    figure.subplots_adjust(left=0.235, right=0.965, bottom=0.13, top=0.79, hspace=0.78, wspace=0.36)
    figure.text(0.035, 0.945, "每帧最多复核三个候选时的排序与过滤", fontsize=21,
                weight="bold", color="#172B42")
    figure.text(0.035, 0.894, "越长代表命中比例越高。第三列越短，代表误中的人工非食材区域越少。",
                fontsize=10.5, color="#496373")

    for index, (camera, label) in enumerate((("fixed", "固定机位"), ("moving", "移动机位"))):
        figure.text(0.035, (0.821, 0.421)[index], label, fontsize=13, weight="bold", color="#172B42")
        for column, (metric, numerator, denominator) in enumerate(METRICS):
            panel = axes[index, column]
            panel.set_facecolor("#FFFFFF")
            if index == 0:
                panel.set_title(metric, loc="left", fontsize=11, color="#27495C", pad=12, weight="bold")
            panel.set_xlim(0, 1.17)
            panel.set_ylim(len(CURVES) - 0.42, -0.58)
            panel.set_axisbelow(True)
            panel.grid(axis="x", color="#DDE6EB", linewidth=0.75)
            panel.set_xticks([0, 0.25, 0.5, 0.75, 1])
            panel.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            panel.tick_params(axis="x", colors="#60707C", labelsize=8, length=0, pad=5, labelbottom=True)
            panel.set_yticks(range(len(CURVES)), [r[0] if column == 0 else "" for r in CURVES])
            panel.tick_params(axis="y", colors="#324B5D", labelsize=9, length=0, pad=8)
            for spine in panel.spines.values():
                spine.set_visible(False)
            for row, (_, arm, filter_key, color) in enumerate(CURVES):
                counts = data["eligible_groups"][camera][arm][filter_key]
                successes, total = counts[numerator], counts[denominator]
                if not 0 <= successes <= total:
                    raise ValueError(f"Invalid {camera} {arm} {filter_key}: {successes}/{total}")
                fraction = successes / total if total else 0.0
                panel.barh(row, fraction, height=0.52, color=color)
                panel.text(fraction + 0.025, row, f"{successes}/{total}" if total else "无样本",
                           va="center", ha="left", fontsize=8.5, color="#213649")

    figure.text(0.035, 0.053, "食材和非食材区域均以 IoU ≥ 0.50 计分。过滤后保留空缺，不再补选候选。",
                fontsize=9, color="#496373")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, facecolor=figure.get_facecolor())
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(json.loads(args.scores.read_text(encoding="utf-8-sig")), args.output)
