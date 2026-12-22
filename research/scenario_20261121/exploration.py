"""Read-only exploratory reuse of archived applicability records.

This script does not fit PFComp-G or choose a decision rule on test outcomes.
All reported conditions are exploratory diagnostics. New-request confirmation
must use a separately frozen protocol and fresh seeds.
"""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean


CONTROLS = ("U", "StableCE")
RECIPES = ("C", "Mild")
FEATURES = (
    "u_bacc", "u_auc", "initial_gap", "min_full_cell", "min_positive_cell",
    "near_threshold", "gradient_cosine", "ce_fair_cosine", "label_rate_gap",
)


def conditions(candidate, control):
    sp_gain = control["sp"] - candidate["sp"]
    eo_gain = control["eo"] - candidate["eo"]
    return {
        "fairness_ok": min(sp_gain, eo_gain) >= -1e-12
        and (sp_gain + eo_gain) / 2 >= 0.005 - 1e-12,
        "utility_ok": candidate["bacc"] - control["bacc"] >= -0.01 - 1e-12,
        "mean_fair_gain": (sp_gain + eo_gain) / 2,
        "bacc_change": candidate["bacc"] - control["bacc"],
    }


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def mean_available(values):
    values = [v for v in values if finite(v)]
    return mean(values) if values else None


def minimum_cells(metrics):
    positives = [metrics[f"group{group}_pos_n"] for group in (0, 1)]
    negatives = [metrics[f"group{group}_n"] - positives[group] for group in (0, 1)]
    return min(positives + negatives), min(positives)


def flatten_record(cohort, path, episode, backend, record):
    split = "audit" if cohort == "conditional" else "val"
    actions = record["actions"]
    start = actions["U"][split]
    full_cell, positive_cell = minimum_cells(start)
    features = record["features"]
    cosine = (min(features["gradient_cosines"].values())
              if cohort == "conditional" else features.get("grad_cosine"))
    signed = (features["signed_aligned"] if cohort == "conditional"
              else features["train_val_signed_alignment"] == 1.0)
    sp_signed = start["group0_positive_rate"] - start["group1_positive_rate"]
    eo_signed = start["group0_tpr"] - start["group1_tpr"]
    label_rates = [start[f"group{g}_pos_n"] / start[f"group{g}_n"] for g in (0, 1)]
    base = {
        "cohort": cohort, "dataset": episode["dataset"], "backend": backend,
        "seed": episode["seed"], "source": str(path), "precheck_split": split,
        "u_bacc": start["bacc"], "u_auc": start["auc"],
        "initial_gap": start["fairgap"],
        "min_full_cell": full_cell, "min_positive_cell": positive_cell,
        "near_threshold": features.get("near_threshold"),
        "gradient_cosine": cosine,
        "ce_fair_cosine": features.get("ce_fair_cosine"),
        "label_rate_gap": abs(label_rates[0] - label_rates[1]),
        "signed_aligned": signed,
        "hard_deficits_same_group": sp_signed * eo_signed > 0,
        "constant_prediction": start["constant_prediction"],
    }
    # Reuse historical support, usable-model and headroom thresholds. None is
    # selected to optimize outcomes in this script.
    base["support"] = full_cell >= 40
    base["usable_headroom"] = (base["support"] and base["u_bacc"] >= 0.55
                               and base["initial_gap"] >= 0.005
                               and not base["constant_prediction"])
    base["gradient_aligned"] = finite(cosine) and cosine > 0
    base["support_gradient"] = base["support"] and base["gradient_aligned"]
    base["direction_usable"] = (base["usable_headroom"] and signed
                                and base["hard_deficits_same_group"])
    for recipe in RECIPES:
        candidate = actions[recipe]["test"]
        checks = {name: conditions(candidate, actions[name]["test"]) for name in CONTROLS}
        success = all(c["fairness_ok"] and c["utility_ok"] for c in checks.values())
        row = dict(base, recipe=recipe, success=success,
                   fairness_pass=all(c["fairness_ok"] for c in checks.values()),
                   utility_pass=all(c["utility_ok"] for c in checks.values()))
        for control, check in checks.items():
            row[f"fair_gain_vs_{control}"] = check["mean_fair_gain"]
            row[f"bacc_change_vs_{control}"] = check["bacc_change"]
        yield row


def read_records(root):
    cohorts = {
        "applicability": root / "local_archive/applicability_20261109/combined/episodes",
        "conditional": root / "local_archive/conditional_20261109/real_combined/episodes",
    }
    rows = []
    for cohort, folder in cohorts.items():
        seen = set()
        for path in sorted(folder.glob("*/*.json")):
            episode = json.loads(path.read_text(encoding="utf-8"))
            records = (episode["backends"].items() if cohort == "applicability"
                       else [("GNNDelete", episode)])
            for backend, record in records:
                key = episode["dataset"], episode["seed"], backend
                if key in seen:
                    raise ValueError(f"Duplicate record in {cohort}: {key}")
                seen.add(key)
                rows.extend(flatten_record(cohort, path, episode, backend, record))
    return rows


def average_ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    begin = 0
    while begin < len(ordered):
        end = begin + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[begin]]:
            end += 1
        rank = (begin + end - 1) / 2 + 1
        for position in ordered[begin:end]:
            ranks[position] = rank
        begin = end
    return ranks


def spearman(rows, feature):
    measured = [r for r in rows if finite(r.get(feature))]
    if len(measured) < 3:
        return None
    x = average_ranks([r[feature] for r in measured])
    y = average_ranks([int(r["success"]) for r in measured])
    x_center, y_center = mean(x), mean(y)
    xy = sum((a - x_center) * (b - y_center) for a, b in zip(x, y))
    denominator = math.sqrt(sum((a - x_center) ** 2 for a in x)
                            * sum((b - y_center) ** 2 for b in y))
    return xy / denominator if denominator > 0 else None


def counts(rows):
    return {"success": sum(r["success"] for r in rows), "n": len(rows),
            "fairness_pass": sum(r["fairness_pass"] for r in rows),
            "utility_pass": sum(r["utility_pass"] for r in rows),
            "fair_gain_vs_stable": mean_available(r["fair_gain_vs_StableCE"] for r in rows),
            "bacc_change_vs_stable": mean_available(r["bacc_change_vs_StableCE"] for r in rows)}


def collect(rows):
    strata = defaultdict(list)
    for row in rows:
        strata[(row["cohort"], row["backend"], row["recipe"], row["dataset"])].append(row)
    graphs = []
    for (cohort, backend, recipe, dataset), group in sorted(strata.items()):
        entry = dict(cohort=cohort, backend=backend, recipe=recipe, dataset=dataset,
                     **counts(group))
        entry["features"] = {key: mean_available(r.get(key) for r in group) for key in FEATURES}
        entry["within_graph_correlations"] = {key: spearman(group, key) for key in FEATURES}
        entry["conditions"] = {}
        for signal in ("support", "usable_headroom", "gradient_aligned", "support_gradient",
                       "signed_aligned", "hard_deficits_same_group", "direction_usable"):
            inside = [r for r in group if r[signal]]
            outside = [r for r in group if not r[signal]]
            entry["conditions"][signal] = {"inside": counts(inside), "outside": counts(outside)}
        graphs.append(entry)
    return {"purpose": "Post-hoc exploration only; no manuscript changes or confirmatory claim.",
            "source_records": len(rows), "graphs": graphs}


def format_number(value, scale=1.0, decimals=2):
    return f"{value * scale:.{decimals}f}" if finite(value) else "—"


def render(summary):
    lines = [
        "# 既有结果的场景探索", "",
        "本报告复用历史测试结果做事后探索，不属于新种子确认实验。图内种子共享同一张图，",
        "不将它们视为独立数据集。使用既有40节点支持量、55% BAcc和0.5个百分点改善空间阈值，",
        "没有依据测试成功率搜索新阈值。没有修改论文或历史实验文件。", "",
        "成功要求候选分别相对 U 和 StableCE 均达到 SP/EOpp 不增大、平均差距至少缩小0.5个百分点、",
        "BAcc下降不超过1个百分点。标准 C 与轻权重 Mild 分开统计。", "",
        "## 初步判断", "",
        "1. 历史阈值附近比例不足以界定新场景。FIM下两个Pokec的near均约18%，但标准配方",
        "同时达到两对照要求分别为5/8和0/8。NBA/GNNDelete的near约87%，AUC约80%，",
        "两档权重仍都0/8；该图还存在群体样本不足的限制。", "",
        "2. 梯度与样本支持分层复现既有80设置、标准16/80达标。继续加入BAcc、起点空间、",
        "训练/审查软方向一致及硬SP/EO受损同组等条件，在conditional标准配方下条件内11/58、",
        "条件外9/54，区分很弱。轻权重为23/58和5/54，但其中有很强的图间构成差异，",
        "不能据此宣称已找到跨图规则。下表提供图内对照。", "",
        "3. 下一轮应明确测量删除新增的漏判及其距离阈值，而非全部节点的近阈值比例。",
        "需要记录同一批保留节点在original与U下的概率，才能区分模型原有错误和删除后新增错误。", "",
        "## 各图补偿前状态及最终结果", "",
        "near列是U在验证集的全部节点中，概率位于0.45至0.55的比例，不是新增漏判集中度。", "",
        "| 批次 | 后端 | 配方 | 图 | 达标 | U审查BAcc% | U审查AUC% | near% | 组标签率差pp | 公平收益vs稳定CE pp | BAcc变化vs稳定CE pp |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in summary["graphs"]:
        f = g["features"]
        values = [g["cohort"], g["backend"], g["recipe"], g["dataset"],
                  f'{g["success"]}/{g["n"]}', format_number(f["u_bacc"],100),
                  format_number(f["u_auc"],100), format_number(f["near_threshold"],100),
                  format_number(f["label_rate_gap"],100),
                  format_number(g["fair_gain_vs_stable"],100),
                  format_number(g["bacc_change_vs_stable"],100)]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "## 既有条件的图内对照", "",
                  "只有同一图同时存在条件内外样本，才能检查该条件是否带来图内区分。", "",
                  "| 批次 | 后端 | 配方 | 图 | 条件 | 条件内达标 | 条件外达标 |",
                  "|---|---|---|---|---|---:|---:|"])
    for g in summary["graphs"]:
        for signal, c in g["conditions"].items():
            inside, outside = c["inside"], c["outside"]
            values = [g["cohort"], g["backend"], g["recipe"], g["dataset"], signal,
                      f'{inside["success"]}/{inside["n"]}',f'{outside["success"]}/{outside["n"]}']
            lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "## 阈值附近比例的图内相关", "",
                  "下列相关仅作描述。若一图所有设置都成功或失败，相关无法计算。", "",
                  "| 批次 | 后端 | 配方 | 图 | near与达标的Spearman | AUC与达标的Spearman |",
                  "|---|---|---|---|---:|---:|"])
    for g in summary["graphs"]:
        c = g["within_graph_correlations"]
        lines.append("| " + " | ".join([g["cohort"], g["backend"], g["recipe"], g["dataset"],
                     format_number(c["near_threshold"]),format_number(c["u_auc"])]) + " |")
    lines.extend(["", "## 当前资料缺口", "",
                  "既有JSON缺少同一批保留节点在original和U下的逐节点概率，因此无法直接估计",
                  "新增漏判数量、哪一群体退化更多，以及新增漏判距离阈值的分布。original.json主要是训练CE历史。",
                  "模型检查点和split缓存可供后续回放补算。新请求实验应同时保存补偿前的original与U逐节点预测，",
                  "并将新增FN、原有FN、可修复边界区域和分类能力保留程度分开报告。", "",
                  "NBA是一个重要反例。大量节点概率贴近0.5，也可能只是分类器缺乏区分能力，",
                  "或小群体样本导致离散指标极不稳定。阈值附近节点多这一项本身不足以界定适用场景。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "local_archive/scenario_20261121/exploration"
    output.mkdir(parents=True, exist_ok=True)
    rows = read_records(args.root)
    summary = collect(rows)
    with (output / "records.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output / "report.md").write_text(render(summary),encoding="utf-8")
    print(f"Explored {len(rows)} recipe records. Report: {output / 'report.md'}")


if __name__ == "__main__":
    main()
