"""Plot complete supplemental confirmation without redefining its condition."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "local_archive/scenario_20261121"


def main():
    source = json.loads((ROOT / "reliability_enriched_analysis/summary.json").read_text(encoding="utf8"))
    sensitivity = json.loads((ROOT / "budget_sensitivity_enriched/summary.json").read_text(encoding="utf8"))
    assert source["status"]["complete"] and source["status"]["observed"] == 96
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), gridspec_kw={"width_ratios": [1.2, 1.15, 1.15]})
    colors = {"Full": "#006b73", "Simple": "#b66330"}
    ordered = [(graph, control) for graph in ("compas", "twitch") for control in ("U", "StableCE")]
    for method, shift in (("Full", -.12), ("Simple", .12)):
        for index, (graph, control) in enumerate(ordered):
            row = next(item for item in source["continuous"] if item["dataset"] == graph
                       and item["control"] == control and item["method"] == method and item["inside"])
            effects = row["effects"]
            for axis_index, metric in enumerate(("mean_gain", "bacc_change")):
                mean = 100 * effects["means"][metric]
                low, high = np.array(effects["ci95"][metric]) * 100
                axes[axis_index].errorbar(mean, index + shift,
                                         xerr=[[mean-low], [high-mean]], fmt="o", capsize=3,
                                         color=colors[method], label=method if index == 0 else None)
    for axis in axes[:2]:
        axis.axvline(0, color="#999999", lw=1, ls="--")
        axis.set_yticks(range(len(ordered)))
        axis.set_yticklabels([f"{graph.upper()} vs {control}" for graph, control in ordered])
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.16)
    axes[0].set_title("A  Mean fairness-gap reduction")
    axes[0].set_xlabel("Percentage points (positive = improved)")
    axes[1].set_title("B  Balanced-accuracy change")
    axes[1].set_xlabel("Percentage points")
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].set_yticklabels([])
    for graph, color in (("compas", "#425db2"), ("twitch", "#933c86")):
        rows = [item for item in sensitivity["results"] if item["method"] == "Full" and item["goal"] == "dual"]
        budgets, counts = [], []
        for item in rows:
            stats = next(row["all_settings"] for row in item["graphs"] if row["dataset"] == graph)
            budgets.append(item["budget_pp"])
            counts.append(stats["joint"])
            assert stats["n"] == 48
        axes[2].plot(budgets, counts, "o-", color=color, label=graph.upper())
    axes[2].axvline(1, color="#999999", lw=1, ls="--")
    axes[2].set(xlabel="Allowed BAcc loss vs both controls (pp)", ylabel="Joint passes out of 48",
                title="C  Fixed-model budget sensitivity", xticks=[0, .5, 1, 2, 3, 5], ylim=(0, 50))
    axes[2].grid(alpha=.16)
    axes[2].legend(frameon=False)
    fig.suptitle("Supplemental confirmation: average benefit does not validate an applicability rule", fontsize=13)
    fig.text(.02, .035, "A-B: R4-qualified cases only (COMPAS 48, Twitch 47); 95% parent-seed block intervals, six seeds per graph.\n"
             "C: all 48 cases per graph, original VAL-selected models unchanged; SP and EOpp nonworse, mean gain >= 0.5 pp vs U and StableCE.\n"
             "These are fresh seeds on previously studied graphs; there is insufficient R4-negative coverage to establish predictive discrimination.",
             fontsize=8, color="#444444")
    fig.subplots_adjust(left=.14, right=.98, bottom=.26, top=.83, wspace=.3)
    target = ROOT / "final_analysis"
    target.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(target / f"supplemental_effects.{suffix}", dpi=180)
    plt.close(fig)
    print(target / "supplemental_effects.png")


if __name__ == "__main__":
    main()
