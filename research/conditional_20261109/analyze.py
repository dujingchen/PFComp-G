"""Confirm PFComp-G effects on held-out outcomes from complete episode JSONs."""

import argparse
from collections import Counter, defaultdict
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, variance

from scipy.stats import t


ALPHA = 0.05
MIN_EPISODES = 12
MIN_GRAPHS = 3
MIN_PER_GRAPH = 4
CONTROLS = ("U", "StableCE")
RECIPES = ("C", "Mild")
MARGINS = {"sp": 0.0, "eo": 0.0, "fair": 0.005, "bacc": -0.01}
FEATURES = ("adequate_support", "gradient_aligned", "headroom", "signed_aligned")
PAIRED_SCENARIOS = (("balanced_aligned", "balanced_proxy_swap"),
                    ("base_rate_gap_aligned", "base_rate_gap_proxy_swap"))
MECHANISM_PLANS = {
    "mechanism": (PAIRED_SCENARIOS, range(35201, 35233)),
    "mechanism_replication": (PAIRED_SCENARIOS[:1], range(35301, 35461)),
}


def read_episodes(root, kind):
    episodes = {}
    for path in sorted((root / "episodes").glob("*/*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        graph, seed = row["dataset"], row["seed"]
        key = (graph, seed)
        if key in episodes:
            raise ValueError(f"Duplicate episode {key}")
        if kind == "real":
            for feature in FEATURES:
                if not isinstance(row["features"].get(feature), bool):
                    raise ValueError(f"Missing boolean feature {feature} at {path}")
        if not all(action in row["actions"] for action in (*CONTROLS, "C")):
            raise ValueError(f"Missing required action at {path}")
        for action, splits in row["actions"].items():
            for split in (("val", "audit", "test") if kind == "real" else ("test",)):
                for metric in ("sp", "eo", "bacc"):
                    value = splits[split][metric]
                    if not isinstance(value, (float, int)) or not isfinite(value) or not 0 <= value <= 1:
                        raise ValueError(f"Invalid {action}/{split}/{metric} at {path}")
        episodes[key] = row
    if not episodes:
        raise ValueError(f"No episodes in {root / 'episodes'}")
    return episodes


def read_protocol(root, override):
    if override:
        return json.loads(override.read_text(encoding="utf-8"))
    path = root / "protocol.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    path = root / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        return manifest.get("protocol", manifest)
    return {}


def expected_pairs(protocol, kind):
    graphs = protocol.get("datasets") or protocol.get("scenarios")
    seeds = protocol.get("seeds")
    if kind in MECHANISM_PLANS:
        pairs, seeds = MECHANISM_PLANS[kind]
        return {(graph, seed) for pair in pairs for graph in pair for seed in seeds}
    if isinstance(graphs, list) and graphs and all(isinstance(graph, str) for graph in graphs) and seeds:
        return {(graph, seed) for graph in graphs for seed in seeds}
    return None


def paired_change(row, recipe, control, split="test"):
    actions = row["actions"]
    candidate, reference = actions[recipe][split], actions[control][split]
    sp, eo = (reference[metric] - candidate[metric] for metric in ("sp", "eo"))
    return {"sp": sp, "eo": eo, "fair": (sp + eo) / 2, "bacc": candidate["bacc"] - reference["bacc"]}


def passes_gate(row, recipe, splits=("val", "audit")):
    return all(
        all(change[metric] >= margin - 1e-12 for metric, margin in MARGINS.items())
        for split in splits
        for control in CONTROLS
        for change in (paired_change(row, recipe, control, split),)
    )


def inference(estimate, margin, error=None, degrees=None):
    result = {"estimate": estimate, "margin": margin, "ci95": None, "p_above": None, "p_below": None}
    if error is None or degrees is None:
        return result
    if error <= 1e-15:
        return dict(result, stderr=0.0)
    distance = t.ppf(0.975, degrees) * error
    score = (estimate - margin) / error
    return dict(result, ci95=[estimate - distance, estimate + distance],
                p_above=float(t.sf(score, degrees)), p_below=float(t.cdf(score, degrees)),
                stderr=error, df=degrees)


def grouped_effect(groups, margin, opposite=None):
    """Equal-graph mean and Welch/Satterthwaite interval. Opposite groups are disjoint."""
    if not groups:
        return None
    group_count = len(groups)
    estimate = mean(mean(values) for values in groups.values())
    variance_groups = list(groups.values())
    if opposite is not None:
        if opposite.keys() != groups.keys():
            raise ValueError("Contrast must use the same graphs on both sides")
        estimate -= mean(mean(values) for values in opposite.values())
        variance_groups += list(opposite.values())
    if min(map(len, variance_groups)) < 2:
        return inference(estimate, margin)
    components = [variance(values) / len(values) / group_count ** 2 for values in variance_groups]
    total_variance = sum(components)
    if not total_variance:
        return inference(estimate, margin, 0.0, 1)
    degrees = total_variance ** 2 / sum(value ** 2 / (len(values) - 1)
                                        for value, values in zip(components, variance_groups))
    return inference(estimate, margin, sqrt(total_variance), degrees)


def seed_cluster_effect(groups, margin, opposite=None):
    """Equal-graph estimate with influence contributions clustered by common seed label."""
    if not groups:
        return None
    if opposite is not None and opposite.keys() != groups.keys():
        raise ValueError("Contrast must use the same graphs on both sides")
    by_seed = defaultdict(float)
    estimate = 0.0
    graph_weight = 1 / len(groups)
    signed_groups = [(1, groups)] if opposite is None else [(1, groups), (-1, opposite)]
    for sign, side in signed_groups:
        for samples in side.values():
            center = mean(value for _, value in samples)
            estimate += sign * graph_weight * center
            weight = sign * graph_weight / len(samples)
            for seed, value in samples:
                by_seed[seed] += weight * (value - center)
    m = len(by_seed)
    if m > 1:
        error = sqrt(m / (m - 1) * sum(value ** 2 for value in by_seed.values()))
        result = inference(estimate, margin, error, m - 1)
    else:
        result = inference(estimate, margin)
    values = {graph: [value for _, value in samples] for graph, samples in groups.items()}
    opposite_values = ({graph: [value for _, value in samples] for graph, samples in opposite.items()}
                       if opposite is not None else None)
    return dict(result, seed_clusters=m, independent_graph_sensitivity=grouped_effect(values, margin, opposite_values))


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
    return dict(sorted(groups.items()))


def absolute_summary(groups, recipe):
    output = {}
    for action in (*CONTROLS, recipe):
        tests = {graph: [row["actions"][action]["test"] for row in rows] for graph, rows in groups.items()}
        flat = [metrics for results in tests.values() for metrics in results]
        bacc = grouped_effect({graph: [metrics["bacc"] for metrics in results]
                               for graph, results in tests.items()}, 0.0)
        eod = (mean(mean(metrics["eod"] for metrics in results) for results in tests.values())
               if flat and all("eod" in metrics for metrics in flat) else None)
        constants = [metrics["constant_prediction"] for metrics in flat if "constant_prediction" in metrics]
        output[action] = {"bacc": bacc, "eod": eod, "constant": [sum(constants), len(constants)]}
    support = []
    for rows in groups.values():
        for row in rows:
            metrics = row["actions"]["U"]["test"]
            if "min_pos" in metrics:
                support.append(metrics["min_pos"])
            elif "group0_pos_n" in metrics and "group1_pos_n" in metrics:
                support.append(min(metrics["group0_pos_n"], metrics["group1_pos_n"]))
    return {"actions": output, "min_test_positive": min(support) if support else None}


def scenario(name, recipe, groups, pooled, complete):
    counts = {graph: len(rows) for graph, rows in groups.items()}
    chosen = {graph: rows for graph, rows in groups.items() if not pooled or len(rows) >= MIN_PER_GRAPH}
    n = sum(map(len, chosen.values()))
    sufficient = n >= MIN_EPISODES and (not pooled or len(chosen) >= MIN_GRAPHS)
    effects = {}
    for control in CONTROLS:
        changes = {graph: [(row["seed"], paired_change(row, recipe, control)) for row in rows]
                   for graph, rows in chosen.items()}
        effects[control] = {}
        for key, margin in MARGINS.items():
            if pooled:
                grouped = {graph: [(seed, change[key]) for seed, change in values] for graph, values in changes.items()}
                effect = seed_cluster_effect(grouped, margin)
            else:
                grouped = {graph: [change[key] for _, change in values] for graph, values in changes.items()}
                effect = grouped_effect(grouped, margin)
            effects[control][key] = effect
    tests = [effect for control in effects.values() for effect in control.values() if effect is not None]
    decision_eligible = sufficient and complete
    lower_tests = [effect["p_below"] for effect in tests if effect["p_below"] is not None]
    graph_results = {
        graph: {"n": len(rows), "both_test_passes": sum(passes_gate(row, recipe, ("test",)) for row in rows),
                "means": {control: {key: mean(paired_change(row, recipe, control)[key] for row in rows)
                                     for key in MARGINS} for control in CONTROLS}}
        for graph, rows in groups.items()
    }
    return {
        "name": name, "recipe": recipe, "counts": counts, "analyzed_graphs": list(chosen), "n": n,
        "seed_clusters": len({row["seed"] for rows in chosen.values() for row in rows}),
        "both_test_passes": sum(graph_results[graph]["both_test_passes"] for graph in chosen),
        "by_graph": graph_results,
        "n_supported": sum(row["features"].get("adequate_support", False) for rows in chosen.values() for row in rows),
        "sufficient": sufficient, "complete": complete, "effects": effects, "absolute": absolute_summary(chosen, recipe),
        "p_effective": (max(effect["p_above"] for effect in tests)
                        if decision_eligible and len(lower_tests) == len(tests) else None),
        "p_refuted": min(1.0, len(tests) * min(lower_tests)) if decision_eligible and lower_tests else None,
    }


def holm(values, round_multiplier=1):
    """Count planned unavailable tests as p=1 while preserving their missing output."""
    adjusted = [None] * len(values)
    ceiling = 0.0
    ordered = sorted(enumerate(values), key=lambda pair: pair[1] if pair[1] is not None else 1.0)
    for rank, (index, p_value) in enumerate(ordered):
        if p_value is not None:
            ceiling = max(ceiling, min(1.0, p_value * (len(values) - rank)))
            adjusted[index] = min(1.0, ceiling * round_multiplier)
    return adjusted


def adjust_scenarios(rows, round_multiplier=1):
    p_values = [row[key] for row in rows for key in ("p_effective", "p_refuted")]
    adjusted = holm(p_values, round_multiplier=round_multiplier)
    for index, row in enumerate(rows):
        effective, refuted = adjusted[2 * index:2 * index + 2]
        row["p_effective_holm"] = effective
        row["p_refuted_holm"] = refuted
        if effective is not None and effective <= ALPHA:
            row["verdict"] = "effective"
        elif refuted is not None and refuted <= ALPHA:
            row["verdict"] = "refuted"
        elif not row["complete"]:
            row["verdict"] = "incomplete"
        elif not row["sufficient"]:
            row["verdict"] = "insufficient"
        else:
            row["verdict"] = "undetermined"


def contrast(name, recipe, accepted, rejected, complete):
    pass_groups, fail_groups = group_rows(accepted), group_rows(rejected)
    common = sorted(graph for graph in pass_groups.keys() & fail_groups.keys()
                    if min(len(pass_groups[graph]), len(fail_groups[graph])) >= MIN_PER_GRAPH)
    def gains(groups):
        return {graph: [(row["seed"], paired_change(row, recipe, "StableCE")["fair"]) for row in groups[graph]]
                for graph in common}

    result = seed_cluster_effect(gains(pass_groups), 0.0, gains(fail_groups))
    return {"name": name, "recipe": recipe, "graphs": common,
            "counts": {graph: [len(pass_groups[graph]), len(fail_groups[graph])] for graph in common},
            "effect": result, "p_above": result["p_above"] if complete and len(common) >= MIN_GRAPHS else None}


def strong_precheck(row):
    return all(row["features"][feature] for feature in FEATURES)


def analyze_real(episodes, protocol, complete):
    groups = group_rows(episodes.values())
    families, contrasts = {}, []
    for recipe in RECIPES:
        chosen = [row for row in episodes.values() if recipe in row["actions"]]
        if not chosen:
            continue
        expected_graphs = protocol.get("datasets") or list(groups)
        by_graph = group_rows(chosen)
        by_dataset = [scenario(graph, recipe, {graph: by_graph[graph]} if graph in by_graph else {},
                               pooled=False, complete=complete) for graph in expected_graphs]
        adjust_scenarios(by_dataset)
        families[f"{recipe} · 分图"] = by_dataset
        adequate = [row for row in chosen if row["features"]["adequate_support"]]
        rules = {
            "训练—验证和训练—审查梯度均同向": lambda row: row["features"]["gradient_aligned"],
            "梯度同向、起始差距充足且软差同向": strong_precheck,
            "验证和审查均相对两对照达标": lambda row: passes_gate(row, recipe),
        }
        strata, recipe_contrasts = [], []
        for name, rule in rules.items():
            sides = defaultdict(list)
            for row in adequate:
                sides[rule(row)].append(row)
            for accepted in (True, False):
                suffix = "符合" if accepted else "不符合"
                strata.append(scenario(f"{name} · {suffix}", recipe, group_rows(sides[accepted]),
                                       pooled=True, complete=complete))
            recipe_contrasts.append(contrast(name, recipe, sides[True], sides[False], complete))
        adjust_scenarios(strata)
        families[f"{recipe} · 条件分层"] = strata
        for row, adjusted in zip(recipe_contrasts, holm([row["p_above"] for row in recipe_contrasts])):
            row["p_holm"] = adjusted
        contrasts.extend(recipe_contrasts)
    return families, contrasts


def analyze_mechanism(episodes, kind, complete):
    groups = group_rows(episodes.values())
    pairs, _ = MECHANISM_PLANS[kind]
    planned = [name for pair in pairs for name in pair]
    scenarios = [scenario(name, "C", {name: groups[name]} if name in groups else {},
                          pooled=False, complete=complete) for name in planned]
    adjust_scenarios(scenarios, round_multiplier=2)
    interactions = []
    for stable, swap in pairs:
        left = {row["seed"]: row for row in groups.get(stable, [])}
        right = {row["seed"]: row for row in groups.get(swap, [])}
        paired = sorted(left.keys() & right.keys())
        values = [paired_change(left[seed], "C", "StableCE")["fair"] -
                  paired_change(right[seed], "C", "StableCE")["fair"] for seed in paired]
        effect = grouped_effect({stable: values}, 0.0) if values else None
        eligible = complete and len(paired) >= MIN_EPISODES and left.keys() == right.keys()
        interactions.append({"name": f"{stable} − {swap}", "recipe": "C", "n": len(paired), "effect": effect,
                             "p_above": effect["p_above"] if effect and eligible else None})
    for row, adjusted in zip(interactions, holm([row["p_above"] for row in interactions], round_multiplier=2)):
        row["p_holm"] = adjusted
    return {"C · 机制情景": scenarios}, interactions


VERDICTS = {"effective": "确认达标", "refuted": "确认低于至少一个门槛", "incomplete": "样本未齐",
            "insufficient": "支持不足", "undetermined": "不确定"}


def probability(value):
    return f"{value:.3g}" if value is not None else "—"


def effect_text(effect):
    if effect is None:
        return "—"
    value = f"{100 * effect['estimate']:+.2f}"
    interval = effect["ci95"]
    return f"{value} [{100 * interval[0]:+.2f}, {100 * interval[1]:+.2f}]" if interval else value


def render(summary):
    lines = ["# PFComp-G 条件适用性确认", "",
             f"读取 {summary['n']} 份实验记录。预设样本覆盖状态为 {'完整' if summary['complete'] else '未核实或未完成'}。", "",
             "在冻结测试集上使用同一运行的配对差。SP、EOpp 和二者平均差距的正值表示群体差距缩小。"
             "BAcc 的正值表示平衡准确率提高。效果均为百分点，括号中是未调整的 95% 描述区间。", "",
             "相对 U 和 StableCE 分别要求 SP 和 EOpp 的平均改善大于零、两项平均差距改善大于 0.5 个百分点，"
             "以及 BAcc 损失小于 1 个百分点。正向检验取全部单侧检验 p 值的最大值，反向检验对最小的反向 p 值做 Bonferroni 调整。"
             "每个预设检验族再统一对正向和反向检验做 Holm 调整。样本差异零方差时只报告点估计。"
             "未检出显著作用与确认低于门槛分别报告。", ""]
    if summary["kind"] == "real":
        lines.extend(["条件分层先排除验证或审查集群体支持不足的运行，然后对分层中至少有 4 个运行的图等权。"
                      "推断至少需要 3 张图、每图 4 个运行且合计 12 个运行。跨图合并与条件比较按共同种子编号聚类，"
                      "标准误使用各图内居中的影响项，并用种子簇数减一作为 t 自由度。推断近似并限于所测图，"
                      "这些种子不提供新图抽样。假设各图重复彼此独立的 Welch 结果作为敏感性分析保存在 JSON。", ""])
    else:
        round_name = "独立固定样本复验" if summary["kind"] == "mechanism_replication" else "首轮固定样本确认"
        lines.extend([f"本报告使用{round_name}的种子。两轮分开分析，Holm 调整后的 p 值再乘以 2，"
                      "以控制两轮重复检验造成的错误率。", ""])
    for family, rows in summary["families"].items():
        lines.extend([f"## {family}", "",
                      "| 场景 | 运行数 | 纳入图数 | 支持达标数 | 单次同时达标 | 结论 | 正向调整 p | 反向调整 p |",
                      "|---|---:|---:|---:|---:|---|---:|---:|"])
        for row in rows:
            values = [row["name"], str(row["n"]), str(len(row["analyzed_graphs"])),
                      str(row["n_supported"]) if summary["kind"] == "real" else "—",
                      f"{row['both_test_passes']}/{row['n']}" if row["n"] else "—", VERDICTS[row["verdict"]],
                      probability(row["p_effective_holm"]), probability(row["p_refuted_holm"])]
            lines.append("| " + " | ".join(values) + " |")
        lines.extend(["", "| 场景 | 对照 | SP 改善 | EOpp 改善 | 平均差距改善 | BAcc 变化 |",
                      "|---|---|---:|---:|---:|---:|"])
        for row in rows:
            for control, effects in row["effects"].items():
                values = [row["name"], control, *[effect_text(effects[metric]) for metric in MARGINS]]
                lines.append("| " + " | ".join(values) + " |")
        if "分层" not in family:
            lines.extend(["", "| 场景 | U BAcc % | StableCE BAcc % | 候选 BAcc % | U/候选常量预测 | 最小测试正例组 |",
                          "|---|---:|---:|---:|---|---:|"])
            for row in rows:
                absolute = row["absolute"]
                metrics = absolute["actions"]
                bacc = [f"{100 * action['bacc']['estimate']:.2f}" if action["bacc"] else "—"
                        for action in metrics.values()]
                constants = [f"{action['constant'][0]}/{action['constant'][1]}" if action["constant"][1] else "—"
                             for action in (metrics["U"], metrics[row["recipe"]])]
                values = [row["name"], *bacc, " / ".join(constants), str(absolute["min_test_positive"] or "—")]
                lines.append("| " + " | ".join(values) + " |")
        if summary["kind"] == "real" and "分层" in family:
            lines.extend(["", "| 场景 | 各图运行数 | 纳入图 | 种子簇数 |", "|---|---|---|---:|"])
            for row in rows:
                counts = ", ".join(f"{graph} {n}" for graph, n in row["counts"].items())
                lines.append(f"| {row['name']} | {counts or '—'} | {', '.join(row['analyzed_graphs']) or '—'} | "
                             f"{row['seed_clusters']} |")
        lines.append("")
    if summary["contrasts"]:
        lines.extend(["## 条件间的公平收益差", "",
                      "比较两种条件下相对 StableCE 的平均差距改善之差。正值表示表中前一个条件更有利。", "",
                      "| 配方 | 条件比较 | 配对种子数或纳入图数 | 公平收益差 | 单侧调整 p |",
                      "|---|---|---:|---:|---:|"])
        for row in summary["contrasts"]:
            count = row["n"] if "n" in row else len(row["graphs"])
            lines.append(f"| {row['recipe']} | {row['name']} | {count} | {effect_text(row['effect'])} | "
                         f"{probability(row['p_holm'])} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("real", *MECHANISM_PLANS), required=True)
    parser.add_argument("root", type=Path)
    parser.add_argument("--protocol", type=Path, help="Optional override for expected datasets and seeds")
    parser.add_argument("--require-complete", action="store_true", help="Reject absent or incomplete seed plan")
    args = parser.parse_args()
    episodes = read_episodes(args.root, args.kind)
    protocol = read_protocol(args.root, args.protocol)
    expected = expected_pairs(protocol, args.kind)
    missing = sorted(expected - episodes.keys()) if expected is not None else []
    extra = sorted(episodes.keys() - expected) if expected is not None else []
    complete = expected is not None and not (missing or extra)
    if args.require_complete and not complete:
        raise ValueError(f"Cannot confirm fixed cohort. Missing={missing!r}, extra={extra!r}, expected known={expected is not None}")
    if args.kind == "real":
        families, contrasts = analyze_real(episodes, protocol, complete)
    else:
        families, contrasts = analyze_mechanism(episodes, args.kind, complete)
    summary = {"kind": args.kind, "n": len(episodes), "complete": complete, "expected": len(expected) if expected else None,
               "missing": missing, "extra": extra, "by_dataset": dict(Counter(graph for graph, _ in episodes)),
               "margins": MARGINS, "alpha": ALPHA, "round_p_multiplier": 1 if args.kind == "real" else 2,
               "families": families, "contrasts": contrasts}
    (args.root / "report.md").write_text(render(summary), encoding="utf-8")
    (args.root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Analyzed {len(episodes)} episode files in {args.root}")


if __name__ == "__main__":
    main()
