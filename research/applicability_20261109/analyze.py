"""Summarize fixed-recipe PFComp-G applicability from completed episode JSONs."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean


METRICS = ("bacc", "sp", "eo", "eod")
RECIPES = ("C", "Mild")
PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
SUCCESS_RULE = PROTOCOL["success_vs_U"]
STRUCTURE_KEYS = ("nodes", "arcs", "s_minor", "label_rate_gap", "s_homophily", "label_homophily", "min_positive_cell")
SOFT_SPLITS = ("train", "val", "test")
FEATURE_KEYS = (
    "val_gap", "min_val_cell", "train_val_signed_alignment", "val_soft_hard_alignment",
    "grad_cosine", "ce_fair_cosine", "near_threshold",
)
SIGNALS = (
    ("val_gap", f">= {100 * PROTOCOL['baseline_val_gap_cut']:g} pp",
     lambda x: x >= PROTOCOL["baseline_val_gap_cut"] - 1e-12),
    ("train_val_signed_alignment", "SP、EOpp均同向", lambda x: x >= 1 - 1e-12),
    ("val_soft_hard_alignment", "SP、EOpp均同向", lambda x: x >= 1 - 1e-12),
    ("grad_cosine", "> 0", lambda x: x > 0),
)


def check_conditions(candidate, reference):
    tolerance = 1e-12
    sp_gain = reference["sp"] - candidate["sp"]
    eo_gain = reference["eo"] - candidate["eo"]
    utility_ok = candidate["bacc"] - reference["bacc"] >= -SUCCESS_RULE["bacc_loss_max"] - tolerance
    fairness_ok = (sp_gain + eo_gain) / 2 >= SUCCESS_RULE["min_mean_gap_gain"] - tolerance
    if SUCCESS_RULE["both_gaps_nonincreasing"]:
        fairness_ok = fairness_ok and min(sp_gain, eo_gain) >= -tolerance
    return utility_ok, fairness_ok


def succeeds(candidate, reference):
    return all(check_conditions(candidate, reference))


def finite_value(values, key):
    value = values.get(key)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    return None


def percentile(values, probability):
    index = probability * (len(values) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (index - lo) * (values[hi] - values[lo])


def describe(values):
    if not values:
        return None
    return {"n": len(values), "mean": mean(values), "min": min(values), "max": max(values)}


def paired_change(values):
    if not values:
        return None
    stats = describe(values)
    if len(values) > 1:
        rng = random.Random(20261109)
        samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
        stats["seed_bootstrap_95"] = [percentile(samples, 0.025), percentile(samples, 0.975)]
    return stats


def change_by_metric(episodes, recipe, comparator):
    paired = [ep["actions"] for ep in episodes if recipe in ep["actions"] and comparator in ep["actions"]]
    return {
        metric: paired_change([
            actions[recipe]["test"][metric] - actions[comparator]["test"][metric] for actions in paired
        ])
        for metric in METRICS
    }


def soft_changes(episodes, recipe, comparator):
    paired = [ep["actions"] for ep in episodes if recipe in ep["actions"] and comparator in ep["actions"]]
    changes = defaultdict(list)
    for actions in paired:
        for split in SOFT_SPLITS:
            key = f"{split}_soft"
            candidate = finite_value(actions[recipe], key)
            reference = finite_value(actions[comparator], key)
            if candidate is not None and reference is not None:
                changes[split].append(candidate - reference)
    return {split: paired_change(changes[split]) for split in SOFT_SPLITS}


def constant_predictions(episodes, action):
    flags = [ep["actions"][action]["test"].get("constant_prediction") for ep in episodes]
    measured = [flag for flag in flags if isinstance(flag, bool)]
    return {"count": sum(measured), "n": len(measured)}


def min_test_positive_counts(episodes):
    values = []
    for ep in episodes:
        reference = ep["actions"]["U"]["test"]
        counts = [finite_value(reference, f"group{group}_pos_n") for group in (0, 1)]
        if all(count is not None for count in counts):
            values.append(min(counts))
    return describe(values)


def load_episodes(root):
    seen = set()
    structure_rows = defaultdict(list)
    groups = defaultdict(list)
    paths = sorted((root / "episodes").glob("*/*.json"))
    if not paths:
        raise ValueError(f"No episode JSONs found under {root / 'episodes'}")
    for path in paths:
        episode = json.loads(path.read_text(encoding="utf-8"))
        dataset, seed = episode["dataset"], episode["seed"]
        if (dataset, seed) in seen:
            raise ValueError(f"Duplicate episode {dataset}/{seed}")
        if set(episode["backends"]) != set(PROTOCOL["backends"][dataset]):
            raise ValueError(f"Unexpected backend set at {path}")
        if episode["fresh"] != (dataset in PROTOCOL["fresh_graphs"]):
            raise ValueError(f"Incorrect graph origin at {path}")
        seen.add((dataset, seed))
        structure_rows[dataset].append(episode["structure"])
        for backend, record in episode["backends"].items():
            actions = record["actions"]
            for action, entry in actions.items():
                for split in ("val", "test"):
                    for metric in METRICS:
                        if finite_value(entry[split], metric) is None:
                            raise ValueError(f"Nonfinite {action}/{split}/{metric} at {path}")
            groups[(dataset, backend)].append({
                "seed": seed,
                "fresh": episode["fresh"],
                "features": record["features"],
                "actions": actions,
            })
    return groups, structure_rows, seen


def recipe_summary(episodes, recipe):
    complete = [ep for ep in episodes if recipe in ep["actions"] and "U" in ep["actions"]]
    accepted = successes = both = successes_worse_eod = 0
    stable_comparisons = stable_successes = joint_successes = 0
    failure_modes = dict.fromkeys(("fairness_only", "utility_only", "both"), 0)
    gated_changes = defaultdict(list)
    for ep in complete:
        candidate, reference = (ep["actions"][name] for name in (recipe, "U"))
        passed_val = succeeds(candidate["val"], reference["val"])
        utility_ok, fairness_ok = check_conditions(candidate["test"], reference["test"])
        passed_test = utility_ok and fairness_ok
        if "StableCE" in ep["actions"]:
            passed_stable = succeeds(candidate["test"], ep["actions"]["StableCE"]["test"])
            stable_comparisons += 1
            stable_successes += passed_stable
            joint_successes += passed_test and passed_stable
        if not passed_test:
            if utility_ok:
                failure_modes["fairness_only"] += 1
            elif fairness_ok:
                failure_modes["utility_only"] += 1
            else:
                failure_modes["both"] += 1
        accepted += passed_val
        successes += passed_test
        both += passed_val and passed_test
        successes_worse_eod += passed_test and candidate["test"]["eod"] > reference["test"]["eod"] + 1e-12
        for metric in METRICS:
            delta = candidate["test"][metric] - reference["test"][metric] if passed_val else 0.0
            gated_changes[metric].append(delta)
    return {
        "n": len(complete),
        "test_success_vs_U": successes,
        "test_success_vs_StableCE": stable_successes,
        "test_success_vs_both": joint_successes,
        "stable_comparisons": stable_comparisons,
        "test_failure_modes": failure_modes,
        "val_selected": accepted,
        "val_selected_and_test_success": both,
        "test_success_with_eod_increase": successes_worse_eod,
        "val_coverage": accepted / len(complete) if complete else None,
        "val_precision": both / accepted if accepted else None,
        "val_recall": both / successes if successes else None,
        "test_change_vs_U": change_by_metric(complete, recipe, "U"),
        "test_change_vs_StableCE": change_by_metric(complete, recipe, "StableCE"),
        "test_change_vs_CE": change_by_metric(complete, recipe, "CE"),
        "gated_test_change_vs_U": {key: paired_change(gated_changes[key]) for key in METRICS},
        "soft_change_vs_U": soft_changes(complete, recipe, "U"),
        "soft_change_vs_StableCE": soft_changes(complete, recipe, "StableCE"),
        "constant_predictions_U": constant_predictions(complete, "U"),
        "constant_predictions_candidate": constant_predictions(complete, recipe),
        "test_min_group_positive": min_test_positive_counts(complete),
        "test_bacc_U": describe([ep["actions"]["U"]["test"]["bacc"] for ep in complete]),
    }


def feature_summary(groups, backend, fresh, recipe):
    relevant = {
        dataset: [
            ep for ep in episodes if ep["fresh"] == fresh and recipe in ep["actions"] and "U" in ep["actions"]
        ]
        for (dataset, b), episodes in groups.items() if b == backend
    }
    output = []
    for feature, rule_name, rule in SIGNALS:
        total = {"pass_n": 0, "pass_success": 0, "fail_n": 0, "fail_success": 0, "unmeasured": 0}
        strata = {}
        differences = []
        for dataset, episodes in sorted(relevant.items()):
            if not episodes:
                continue
            counts = dict.fromkeys(total, 0)
            for ep in episodes:
                value = finite_value(ep["features"], feature)
                if value is None:
                    counts["unmeasured"] += 1
                    continue
                branch = "pass" if rule(value) else "fail"
                counts[branch + "_n"] += 1
                actions = ep["actions"]
                counts[branch + "_success"] += succeeds(actions[recipe]["test"], actions["U"]["test"])
            for key, count in counts.items():
                total[key] += count
            if counts["pass_n"] and counts["fail_n"]:
                difference = counts["pass_success"] / counts["pass_n"] - counts["fail_success"] / counts["fail_n"]
                counts["within_dataset_rate_difference"] = difference
                differences.append(difference)
            strata[dataset] = counts
        output.append({
            "feature": feature,
            "rule": rule_name,
            **total,
            "datasets": strata,
            "datasets_with_both_strata": len(differences),
            "mean_within_dataset_rate_difference": mean(differences) if differences else None,
        })
    return output


def collect(groups, structure_rows, seen):
    datasets = {}
    for dataset, rows in sorted(structure_rows.items()):
        datasets[dataset] = {
            key: describe([value for row in rows if (value := finite_value(row, key)) is not None])
            for key in STRUCTURE_KEYS
        }
    comparisons = []
    for (dataset, backend), episodes in sorted(groups.items()):
        flags = {ep["fresh"] for ep in episodes}
        if len(flags) != 1:
            raise ValueError(f"Mixed archive/fresh status for {dataset}/{backend}")
        comparisons.append({
            "dataset": dataset,
            "backend": backend,
            "fresh": flags.pop(),
            "n": len(episodes),
            "features": {
                key: describe([
                    value for ep in episodes if (value := finite_value(ep["features"], key)) is not None
                ])
                for key in FEATURE_KEYS
            },
            "recipes": {recipe: recipe_summary(episodes, recipe) for recipe in RECIPES},
            "stablece": recipe_summary(episodes, "StableCE"),
            "ce": recipe_summary(episodes, "CE"),
        })
    feature_sections = []
    pooled_counts = []
    for backend in sorted({b for _, b in groups}):
        for fresh in (True, False):
            rows = [row for row in comparisons if row["backend"] == backend and row["fresh"] == fresh]
            for recipe in RECIPES:
                relevant = [row["recipes"][recipe] for row in rows if row["recipes"][recipe]["n"]]
                if relevant:
                    pooled_counts.append({
                        "backend": backend, "fresh": fresh, "recipe": recipe, "n_graphs": len(relevant),
                        **{
                            key: sum(stats[key] for stats in relevant)
                            for key in ("n", "test_success_vs_U", "val_selected", "val_selected_and_test_success")
                        },
                    })
                signals = feature_summary(groups, backend, fresh, recipe)
                if any(signal["datasets"] for signal in signals):
                    feature_sections.append({"backend": backend, "fresh": fresh, "recipe": recipe, "signals": signals})
    expected = {
        (dataset, seed)
        for subset in ("fresh", "archive")
        for dataset in PROTOCOL[f"{subset}_graphs"]
        for seed in PROTOCOL[f"{subset}_seeds"]
    }
    return {
        "input_jsons": len(seen),
        "planned_jsons": len(expected),
        "backend_episodes": sum(len(episodes) for episodes in groups.values()),
        "planned_backend_episodes": sum(len(PROTOCOL["backends"][dataset]) for dataset, _ in expected),
        "missing_episodes": sorted(expected - seen),
        "unexpected_episodes": sorted(seen - expected),
        "success_rule": SUCCESS_RULE,
        "datasets": datasets,
        "comparisons": comparisons,
        "pooled_counts": pooled_counts,
        "feature_sections": feature_sections,
    }


def display_count(k, n):
    return f"{k}/{n}" if n else "—"


def display_stat(stats, scale=1.0, decimals=2, signed=False):
    if stats is None:
        return "—"
    spec = f"{('+' if signed else '')}.{decimals}f"
    return format(stats["mean"] * scale, spec)


def render(summary):
    lines = [
        "# PFComp-G 跨图适用性实验汇总",
        "",
        f"已读取 {summary['input_jsons']}/{summary['planned_jsons']} 份数据集与种子记录，"
        f"共 {summary['backend_episodes']}/{summary['planned_backend_episodes']} 个遗忘后端设置。"
        "同一图上的不同种子共享图和部分节点，数据集特征的独立观测单位是图。",
        "",
        "冻结测试集上，若相对 U 的平衡准确率下降不超过 1 个百分点，SP 与 EOpp 均不升高，"
        "且两项差距平均降低至少 0.5 个百分点，则该次补偿达到本实验的成功条件。"
        "表中差值为候选模型减去对照，单位为百分点。BAcc 正值表示效用提高，公平差距负值表示改善。",
        "",
        "## 数据结构",
        "",
        "表中含标签的特征由整图统计，仅描述数据构成。后续预测条件取自保留训练集和验证集。",
        "",
        "| 图 | 节点 | 非自环边记录 | 较小敏感组占比 % | 两组正类率差 pp | 敏感组边同配率 % | 标签边同配率 % | 较小组别正类数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, stats in summary["datasets"].items():
        stats_values = (
            display_stat(stats["nodes"], decimals=0), display_stat(stats["arcs"], decimals=0),
            display_stat(stats["s_minor"], scale=100), display_stat(stats["label_rate_gap"], scale=100),
            display_stat(stats["s_homophily"], scale=100), display_stat(stats["label_homophily"], scale=100),
            display_stat(stats["min_positive_cell"], decimals=0),
        )
        lines.append("| " + " | ".join((dataset, *stats_values)) + " |")
    lines += [
        "",
        "## 冻结测试集上的配对比较",
        "",
        "| 图 | 后端 | 起点 | 配方 | 配方 vs U 通过 | StableCE vs U 通过 | 配方 vs StableCE 通过 | 配方相对两者均通过 | ΔBAcc vs U | ΔSP vs U | ΔEOpp vs U | ΔEOdds vs U | ΔBAcc vs StableCE | ΔSP vs StableCE | ΔEOpp vs StableCE |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["comparisons"]:
        origin = "新训练" if row["fresh"] else "复用存档 U"
        stable = row["stablece"]
        for recipe, stats in row["recipes"].items():
            if not stats["n"]:
                continue
            values = [row["dataset"], row["backend"], origin, recipe]
            values.append(display_count(stats["test_success_vs_U"], stats["n"]))
            values.append(display_count(stable["test_success_vs_U"], stable["n"]))
            values.append(display_count(stats["test_success_vs_StableCE"], stats["stable_comparisons"]))
            values.append(display_count(stats["test_success_vs_both"], stats["stable_comparisons"]))
            values.extend(display_stat(stats["test_change_vs_U"][k], scale=100, signed=True) for k in METRICS)
            values.extend(display_stat(stats["test_change_vs_StableCE"][k], scale=100, signed=True) for k in METRICS[:3])
            lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "## 软公平代理、常量预测和评估样本支持",
        "",
        "软差为两项群体均值概率差的绝对值之和。表中变化取候选减去 U，并乘以 100。"
        "常量预测次数指测试集所有节点得到同一个预测标签。",
        "",
        "| 图 | 后端 | 配方 | U 测试 BAcc % | 测试集最小组别正类数 | U 常量预测 | 补偿后常量预测 | Δ训练软差 | Δ验证软差 | Δ测试软差 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["comparisons"]:
        for recipe, stats in row["recipes"].items():
            if not stats["n"]:
                continue
            values = [row["dataset"], row["backend"], recipe, display_stat(stats["test_bacc_U"], scale=100)]
            minimum = stats["test_min_group_positive"]
            values.append(str(minimum["min"]) if minimum else "—")
            for key in ("constant_predictions_U", "constant_predictions_candidate"):
                values.append(display_count(stats[key]["count"], stats[key]["n"]))
            values.extend(display_stat(stats["soft_change_vs_U"][key], scale=100, signed=True) for key in SOFT_SPLITS)
            lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "## 测试集失败的原因",
        "",
        "公平判据同时检查 SP、EOpp 和两者的平均改善。此表也记录通过 SP 和 EOpp 检查后，EOdds 仍恶化的次数。",
        "",
        "| 图 | 后端 | 配方 | 仅公平失败 | 仅效用失败 | 公平与效用均失败 | 成功时 EOdds 恶化 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in summary["comparisons"]:
        for recipe, stats in row["recipes"].items():
            if not stats["n"]:
                continue
            values = [row["dataset"], row["backend"], recipe]
            values.extend(str(count) for count in stats["test_failure_modes"].values())
            values.append(display_count(stats["test_success_with_eod_increase"], stats["test_success_vs_U"]))
            lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "## 验证集准入规则的实际表现",
        "",
        "准入率的分母为全部种子。确认率的分母为验证集通过的种子，分子为这些种子中在独立测试集也达到同一成功条件的次数。"
        "回退后均值将未通过的种子视为继续使用 U，差值记为零。",
        "",
        "| 图 | 后端 | 配方 | 验证集准入 | 测试集确认 | 回退后 ΔBAcc | 回退后 ΔSP | 回退后 ΔEOpp | 回退后 ΔEOdds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["comparisons"]:
        for recipe, stats in row["recipes"].items():
            if not stats["n"]:
                continue
            values = [row["dataset"], row["backend"], recipe]
            values.append(display_count(stats["val_selected"], stats["n"]))
            values.append(display_count(stats["val_selected_and_test_success"], stats["val_selected"]))
            values.extend(display_stat(stats["gated_test_change_vs_U"][k], scale=100, signed=True) for k in METRICS)
            lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "以下合计仅描述本轮运行次数。",
        "",
        "| 后端 | 起点 | 配方 | 图数 | 测试成功 | 验证集准入 | 测试集确认 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for counts in summary["pooled_counts"]:
        values = [
            counts["backend"], "新训练" if counts["fresh"] else "复用存档 U", counts["recipe"], str(counts["n_graphs"]),
            display_count(counts["test_success_vs_U"], counts["n"]),
            display_count(counts["val_selected"], counts["n"]),
            display_count(counts["val_selected_and_test_success"], counts["val_selected"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "## 补偿前可测量的条件",
        "",
        "初始差距为 U 在验证集上的 SP 和 EOpp 平均值。方向一致指对应的两项有符号群体差都同向。"
        "梯度余弦衡量训练集和验证集上的软公平损失梯度是否同向。"
        "图内成功率差先在每张同时含有满足与未满足条件种子的图上计算，再对这些图等权平均。"
        "只有满足其中一侧条件的图无法提供图内比较。",
        "",
        "| 图 | 后端 | 初始差距 pp | 验证集最小组别正类数 | 训练与验证软差方向一致比例 | 验证软硬差方向一致比例 | 公平梯度余弦 | 阈值附近比例 % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["comparisons"]:
        feat = row["features"]
        values = [row["dataset"], row["backend"], display_stat(feat["val_gap"], scale=100)]
        values.append(display_stat(feat["min_val_cell"], decimals=1))
        values.extend(display_stat(feat[key]) for key in FEATURE_KEYS[2:5])
        values.append(display_stat(feat["near_threshold"], scale=100))
        lines.append("| " + " | ".join(values) + " |")
    for section in summary["feature_sections"]:
        origin = "新训练" if section["fresh"] else "复用存档 U"
        lines += [
            "", f"### {section['backend']} · {origin} · {section['recipe']}", "",
            "| 条件 | 满足条件时测试成功 | 未满足条件时测试成功 | 有图内对照的图数 | 图内成功率差 pp |",
            "|---|---:|---:|---:|---:|",
        ]
        for signal in section["signals"]:
            difference = signal["mean_within_dataset_rate_difference"]
            values = [
                f"`{signal['feature']}` {signal['rule']}",
                display_count(signal["pass_success"], signal["pass_n"]),
                display_count(signal["fail_success"], signal["fail_n"]),
                str(signal["datasets_with_both_strata"]),
                f"{difference * 100:+.1f}" if difference is not None else "—",
            ]
            lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "逐组统计、各图条件列联表和种子配对变化的描述性 bootstrap 区间见同目录的 `summary.json`。"
        "这些区间描述固定图上的种子波动。",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Runner output directory containing episodes/")
    parser.add_argument("--require-complete", action="store_true", help="Fail unless every planned episode is present")
    args = parser.parse_args()
    summary = collect(*load_episodes(args.output_dir))
    if args.require_complete and (
        summary["missing_episodes"] or summary["unexpected_episodes"]
        or summary["backend_episodes"] != summary["planned_backend_episodes"]
    ):
        raise ValueError("Analysis requires all episodes and backends in protocol.json")
    summary_path = args.output_dir / "summary.json"
    report_path = args.output_dir / "analysis.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_path.write_text(render(summary), encoding="utf-8")
    print(f"Summarized {summary['input_jsons']} input files in {report_path}")


if __name__ == "__main__":
    main()
