"""Plot all independently tested conditions, including unsupported groups."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "local_archive/scenario_20261121"
FONT = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")


def main():
    panels = [
        (OUT / "calibration_confirmation/summary.json", "local_group_threshold_diagnostic", "分数校正诊断"),
        (OUT / "reliability_analysis/summary.json", "reliable_164", "差距强度与方向一致性"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), sharey=True)
    colors = ("#217e83", "#a5afb9")
    for row, (path, rule, label) in enumerate(panels):
        summary = json.loads(path.read_text(encoding="utf-8"))
        results = [result for result in summary["rule_results"] if result["rule"] == rule]
        graphs = sorted({graph["dataset"] for result in results for graph in result["graphs"]})
        for column, graph in enumerate(graphs):
            axis = axes[row, column]
            for index, method in enumerate(("Full", "Simple")):
                result = next(value for value in results if value["method"] == method)
                group = next(value for value in result["graphs"] if value["dataset"] == graph)
                for side, offset, color in zip(("inside", "outside"), (-.18, .18), colors):
                    count = group[side]
                    x = index + offset
                    if count["n"]:
                        value = 100 * count["success"] / count["n"]
                        axis.bar(x, value, width=.32, color=color)
                        axis.text(x, value + 2, f"{count['success']}/{count['n']}", ha="center", fontsize=10)
                    else:
                        axis.scatter([x], [0], marker="x", color=color, zorder=3)
                        axis.text(x, 3, "无样本", ha="center", fontproperties=FONT, fontsize=9)
            axis.set_title(f"{label} · {graph}", loc="left", fontproperties=FONT, fontsize=12)
            axis.set_xticks(np.arange(2), ("PFComp-G", "简化公平微调"), fontproperties=FONT)
            axis.set_ylim(0, 108)
            axis.set_yticks((0, 25, 50, 75, 100))
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=.2)
            axis.set_axisbelow(True)
            if column == 0:
                axis.set_ylabel("公平与效用联合达标率（%）", fontproperties=FONT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors]
    figure.legend(handles, ("满足前置条件", "未满足前置条件"), prop=FONT,
                  loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, .96))
    figure.suptitle("补偿前筛查条件的独立验证", fontproperties=FONT, fontsize=16, y=1.01)
    figure.text(.5, .015, "标注为达标数/设置数。每图6个原模型种子，同源删除请求相关。零覆盖不作为零成功率。",
                ha="center", fontproperties=FONT, fontsize=10)
    figure.tight_layout(rect=(0, .05, 1, .91))
    dest = OUT / "final_analysis"
    dest.mkdir(exist_ok=True)
    figure.savefig(dest / "independent_conditions.png", dpi=200, bbox_inches="tight")
    figure.savefig(dest / "independent_conditions.pdf", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
