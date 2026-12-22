"""Explore local group-score correctability from U, TRAIN and AUDIT only.

The group thresholds are an offline diagnostic, not a PFComp-G prediction rule.
All diagnostic memberships are saved before development endpoints are loaded.
This script deliberately rejects confirmation runs.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
METHODS = ("Full", "Simple")
RULES = ("initial_gap_only", "auc_only", "auc_and_gap", "local_group_threshold_diagnostic")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(probability, labels, groups, thresholds):
    prediction = probability > np.asarray(thresholds)[groups]
    positive, negative = labels == 1, labels == 0
    group_results = {}
    for group in (0, 1):
        cell = groups == group
        yes, no = cell & positive, cell & negative
        group_results[str(group)] = {
            "count": int(cell.sum()),
            "positive_count": int(yes.sum()),
            "negative_count": int(no.sum()),
            "ppr": float(prediction[cell].mean()) if cell.any() else None,
            "tpr": float(prediction[yes].mean()) if yes.any() else None,
            "fpr": float(prediction[no].mean()) if no.any() else None,
            "auc": float(roc_auc_score(labels[cell], probability[cell]))
            if yes.any() and no.any() else None,
        }
    valid = all(group_results[str(group)]["tpr"] is not None
                and group_results[str(group)]["ppr"] is not None for group in (0, 1))
    sp, eo = None, None
    if valid:
        sp = abs(group_results["0"]["ppr"] - group_results["1"]["ppr"])
        eo = abs(group_results["0"]["tpr"] - group_results["1"]["tpr"])
    bacc = None
    if positive.any() and negative.any():
        bacc = float((prediction[positive].mean() + (~prediction[negative]).mean()) / 2)
    return {"sp": sp, "eo": eo, "bacc": bacc, "groups": group_results}


def comparison(candidate, reference, plan):
    target = plan["joint_diagnostic_target_relative_to_U"]
    tolerance = target["tolerance"]
    if any(candidate[key] is None or reference[key] is None for key in ("sp", "eo", "bacc")):
        return {"joint": False, "fairness": False, "utility": False,
                "sp_gain": None, "eo_gain": None, "mean_gain": None, "bacc_change": None}
    sp = reference["sp"] - candidate["sp"]
    eo = reference["eo"] - candidate["eo"]
    bacc = candidate["bacc"] - reference["bacc"]
    fairness = sp >= -tolerance and eo >= -tolerance and (sp + eo) / 2 >= 0.005 - tolerance
    utility = bacc >= -target["maximum_bacc_loss"] - tolerance
    return {"joint": bool(fairness and utility), "fairness": bool(fairness),
            "utility": bool(utility), "sp_gain": float(sp), "eo_gain": float(eo),
            "mean_gain": float((sp + eo) / 2), "bacc_change": float(bacc)}


def select_train_thresholds(probability, labels, groups, plan):
    base = plan["threshold_grid"]["base_threshold"]
    thresholds = [round(base + offset, 12) for offset in plan["threshold_grid"]["offsets"]]
    reference = metrics(probability, labels, groups, (base, base))
    feasible = []
    for threshold0 in thresholds:
        for threshold1 in thresholds:
            candidate = metrics(probability, labels, groups, (threshold0, threshold1))
            result = comparison(candidate, reference, plan)
            if result["joint"]:
                shifts = abs(threshold0 - base), abs(threshold1 - base)
                order = (round(max(shifts), 12), round(sum(shifts), 12),
                         -result["mean_gain"], -candidate["bacc"], threshold0, threshold1)
                feasible.append((order, {"thresholds": [threshold0, threshold1],
                                         "train": candidate, "train_change": result,
                                         "maximum_shift": float(max(shifts))}))
    if not feasible:
        return reference, None, 0
    return reference, min(feasible, key=lambda item: item[0])[1], len(feasible)


def diagnose(probability, labels, groups, train, audit, plan):
    probability = np.asarray(probability, dtype=float)
    labels, groups = np.asarray(labels), np.asarray(groups)
    train, audit = np.asarray(train, dtype=int), np.asarray(audit, dtype=int)
    if any(value.ndim != 1 for value in (probability, labels, groups, train, audit)):
        raise ValueError("Predictions, labels, groups and split indices must be one-dimensional")
    if len(probability) != len(labels) or len(labels) != len(groups):
        raise ValueError("Prediction and label lengths disagree")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probabilities must be finite and in [0,1]")
    if not np.isin(labels, [0, 1]).all() or not np.isin(groups, [0, 1]).all():
        raise ValueError("Labels and groups must be binary")
    for indices in (train, audit):
        if len(indices) != len(np.unique(indices)):
            raise ValueError("Duplicate split indices")
        if indices.size and ((indices < 0).any() or (indices >= len(labels)).any()):
            raise ValueError("Split index outside retained arrays")
    if np.intersect1d(train, audit).size:
        raise ValueError("TRAIN and AUDIT must be disjoint")
    minimum = min(int(((labels[ids] == label) & (groups[ids] == group)).sum())
                  for ids in (train, audit) for label in (0, 1) for group in (0, 1))
    baselines = {split: metrics(probability[ids], labels[ids], groups[ids], (0.5, 0.5))
                 for split, ids in (("train", train), ("audit", audit))}
    group_aucs = [metric["groups"][str(group)]["auc"]
                  for metric in baselines.values() for group in (0, 1)]
    minimum_auc = min(group_aucs) if all(value is not None for value in group_aucs) else None
    audit_baseline = baselines["audit"]
    headroom = ((audit_baseline["sp"] + audit_baseline["eo"]) / 2
                if audit_baseline["sp"] is not None and audit_baseline["eo"] is not None else None)
    supported = minimum >= plan["support"]["minimum_each_SY_cell_in_train_and_audit"]
    chosen, feasible_count, audit_candidate, audit_change = None, 0, None, None
    reason = "insufficient_support"
    if supported:
        _, chosen, feasible_count = select_train_thresholds(
            probability[train], labels[train], groups[train], plan)
        reason = "no_train_candidate"
        if chosen is not None:
            audit_candidate = metrics(probability[audit], labels[audit], groups[audit], chosen["thresholds"])
            audit_change = comparison(audit_candidate, audit_baseline, plan)
            reason = "diagnostic_positive" if audit_change["joint"] else "audit_not_joint"
    gap_condition = supported and headroom is not None and headroom >= 0.005
    auc_condition = supported and minimum_auc is not None and minimum_auc >= 0.6
    return {
        "supported": bool(supported), "min_cell": minimum, "min_group_auc": minimum_auc,
        "audit_headroom": headroom, "u_baselines": baselines,
        "train_feasible_count": feasible_count, "selected": chosen,
        "audit_candidate": audit_candidate, "audit_change": audit_change,
        "reason": reason,
        "rules": {"initial_gap_only": bool(gap_condition), "auc_only": bool(auc_condition),
                  "auc_and_gap": bool(gap_condition and auc_condition),
                  "local_group_threshold_diagnostic": reason == "diagnostic_positive"},
    }


def load_diagnostics(root, plan):
    manifest = read_json(root / "manifest.json")
    if manifest["stage"] != "develop":
        raise ValueError("This exploratory script accepts development inputs only")
    protocol = manifest["protocol"]
    expected = {(graph, int(seed), request, float(ratio))
                for graph in protocol["development_graphs"] for seed in protocol["development_seeds"]
                for request in protocol["requests"] for ratio in protocol["ratios"]}
    rows = []
    seen = set()
    for path in sorted((root / "models").glob("*/seed_*/*/predictions.npz")):
        graph, seed_folder, request_folder, _ = path.relative_to(root / "models").parts
        request, ratio = request_folder.rsplit("_", 1)
        seed = int(seed_folder.removeprefix("seed_"))
        key = graph, seed, request, float(ratio)
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected or duplicate snapshot {key}")
        seen.add(key)
        # Explicitly access only U and TRAIN/AUDIT data. The saved before snapshot,
        # candidate predictions and TEST node indices are irrelevant to fitting.
        with np.load(path) as saved:
            description = diagnose(saved["U"], saved["y"], saved["s"],
                                   saved["train"], saved["audit"], plan)
        rows.append({"dataset": graph, "seed": seed, "request": request, "ratio": float(ratio),
                     "episode_id": f"{graph}/{seed}/{request}/{float(ratio):g}",
                     "snapshot_sha256": sha(path), **description})
    return manifest, rows, {"expected": len(expected), "snapshots": len(seen),
                            "missing_snapshots": [list(key) for key in sorted(expected - seen)],
                            "complete": seen == expected}


def attach_outcomes(root, rows, plan):
    lookup = {(row["dataset"], row["seed"], row["request"], row["ratio"]): row for row in rows}
    seen = set()
    for path in sorted((root / "episodes").glob("*/*.json")):
        episode = read_json(path)
        key = episode["dataset"], int(episode["seed"]), episode["request"], float(episode["ratio"])
        if "infeasible" in episode:
            continue
        if key not in lookup or key in seen:
            raise ValueError(f"Episode and diagnostic roster disagree at {key}")
        seen.add(key)
        row = lookup[key]
        row["outcomes"] = {}
        for method in METHODS:
            selection = episode["selections"][method]
            candidate = episode["actions"][selection["key"]]["test"]
            changes = {control: comparison(candidate, episode["actions"][control]["test"], plan)
                       for control in ("U", "StableCE")}
            success = all(change["joint"] for change in changes.values())
            if success != selection["test_joint"]:
                raise ValueError(f"Cached joint endpoint disagrees at {key}/{method}")
            row["outcomes"][method] = {"success": bool(success),
                                       "fairness": all(c["fairness"] for c in changes.values()),
                                       "utility": all(c["utility"] for c in changes.values()),
                                       "selected_weight": selection["weight"], "changes": changes}
    if seen != set(lookup):
        raise ValueError("One or more diagnostic rows are missing the development endpoint")


def outcome_counts(rows, method):
    return {"n": len(rows), "seeds": len({row["seed"] for row in rows}),
            "success": sum(row["outcomes"][method]["success"] for row in rows),
            "fairness": sum(row["outcomes"][method]["fairness"] for row in rows),
            "utility": sum(row["outcomes"][method]["utility"] for row in rows),
            "precision": float(np.mean([row["outcomes"][method]["success"] for row in rows]))
            if rows else None}


def seed_block_draws(rows, rule, method, repeats, rng):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    blocks = list(by_seed.values())
    sampled = rng.integers(0, len(blocks), size=(repeats, len(blocks)))
    draws = []
    for side in (True, False):
        counts = np.array([sum(row["rules"][rule] == side for row in block) for block in blocks])
        successes = np.array([sum(row["outcomes"][method]["success"]
                                  for row in block if row["rules"][rule] == side) for block in blocks])
        denominator = counts[sampled].sum(axis=1)
        numerator = successes[sampled].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws.append(numerator / denominator)
    return draws[0] - draws[1]


def interval(draws):
    usable = draws[np.isfinite(draws)]
    return {"ci95": np.quantile(usable, [0.025, 0.975]).tolist() if len(usable) >= 100 else None,
            "valid_draws": int(len(usable))}


def summarize_rule(rows, rule, method, plan, repeats, restrict_basic=False):
    graphs = sorted({row["dataset"] for row in rows})
    rng = np.random.default_rng(plan["analysis"]["bootstrap_seed"])
    coverage = plan["analysis"]["informative_comparison_minimum"]
    output, pooled_draws, contrasts = [], [], []
    for graph in graphs:
        original = [row for row in rows if row["dataset"] == graph]
        population = [row for row in original if row["supported"]
                      and (not restrict_basic or row["rules"]["auc_and_gap"])]
        inside = [row for row in population if row["rules"][rule]]
        outside = [row for row in population if not row["rules"][rule]]
        positive, negative = outcome_counts(inside, method), outcome_counts(outside, method)
        contrast = (positive["precision"] - negative["precision"]
                    if positive["precision"] is not None and negative["precision"] is not None else None)
        informative = (positive["n"] >= coverage["positive"] and negative["n"] >= coverage["negative"]
                       and positive["seeds"] >= coverage["base_seeds_each_side"]
                       and negative["seeds"] >= coverage["base_seeds_each_side"])
        uncertainty = {"ci95": None, "valid_draws": 0}
        if informative:
            draws = seed_block_draws(population, rule, method, repeats, rng)
            uncertainty = interval(draws)
            pooled_draws.append(draws)
            contrasts.append(contrast)
        output.append({"dataset": graph, "total": len(original), "supported": len(population),
                       "inside": positive, "outside": negative, "enrichment": contrast,
                       "informative": bool(informative), "uncertainty": uncertainty})
    pooled = {"graphs": len(contrasts), "enrichment": float(np.mean(contrasts)) if contrasts else None,
              "ci95": None, "valid_draws": 0}
    if pooled_draws:
        pooled.update(interval(np.mean(pooled_draws, axis=0)))
    return {"rule": rule, "method": method, "restricted_to_auc_and_gap": restrict_basic,
            "graphs": output, "graph_equal": pooled}


def value_text(value, scale=1):
    return "—" if value is None else f"{value * scale:.2f}"


def render(summary):
    rows = summary["rows"]
    lines = ["# 有限群体打分校正的第二假说探索", "",
             "本分析仅探索开发批次。前一项新增漏判场景的未通过结论保留，Rice/MIT确认端点尚未用于本诊断。",
             "只用U的TRAIN预测选择一对群体阈值，再原样用于AUDIT。阈值是可访问群体属性的离线参照，PFComp-G算法和推理接口不变。",
             "每群体阈值限于0.4至0.6，固定81对。TRAIN与AUDIT均要求两项硬差距不增、平均改善至少0.5个百分点，BAcc损失不超过1个百分点。",
             "阈值先满足TRAIN目标，再选绝对移动最小的一对；AUDIT失败后不尝试别的阈值。所有诊断分组已先于开发终点读取保存。", "",
             "## 诊断支持", "",
             "| 图 | 总设置 | 四格样本支持 | TRAIN可修正 | 同一阈值AUDIT通过 |",
             "|---|---:|---:|---:|---:|"]
    for graph in sorted({row["dataset"] for row in rows}):
        group = [row for row in rows if row["dataset"] == graph]
        lines.append(f"| {graph} | {len(group)} | {sum(r['supported'] for r in group)} | "
                     f"{sum(r['selected'] is not None for r in group)} | "
                     f"{sum(r['rules']['local_group_threshold_diagnostic'] for r in group)} |")
    lines += ["", "## 条件内外的200步候选结果", "",
              "Full/Simple均沿用独立VAL选定的配置，联合达标仍需同时超过U和StableCE的公平与效用要求。",
              "条件外为同图其他样本支持充足设置。表中率差为条件内减条件外，单位百分点。", "",
              "| 规则 | 方法 | 图 | 条件内达标 | 条件外达标 | 达标率差pp | 图内支持充分 |",
              "|---|---|---|---:|---:|---:|---|"]
    for result in summary["rule_results"]:
        for graph in result["graphs"]:
            inside, outside = graph["inside"], graph["outside"]
            lines.append(f"| {result['rule']} | {result['method']} | {graph['dataset']} | "
                         f"{inside['success']}/{inside['n']} | {outside['success']}/{outside['n']} | "
                         f"{value_text(graph['enrichment'], 100)} | {'是' if graph['informative'] else '不足'} |")
    lines += ["", "## 控制基本AUC与改善空间后的主诊断", "",
              "以下仅在U组内AUC至少0.6且AUDIT平均差距至少0.5个百分点的设置中比较，避免诊断仅在筛起始差距。", "",
              "| 方法 | 图 | 条件内达标 | 条件外达标 | 达标率差pp | 图内支持充分 |",
              "|---|---|---:|---:|---:|---|"]
    for result in summary["restricted_results"]:
        for graph in result["graphs"]:
            inside, outside = graph["inside"], graph["outside"]
            lines.append(f"| {result['method']} | {graph['dataset']} | {inside['success']}/{inside['n']} | "
                         f"{outside['success']}/{outside['n']} | {value_text(graph['enrichment'], 100)} | "
                         f"{'是' if graph['informative'] else '不足'} |")
    lines += ["", "每图每侧至少4个设置并覆盖2个原模型种子才作图等权汇总；区间按原模型种子分块，保留同源请求的依赖。",
              "本批数据已用于提出第二假说及开发分析。即使出现有利分层，也须冻结后在新图确认；低覆盖、无区分或Simple同样有效均须如实报告。",
              "完整阈值、TRAIN/AUDIT指标及分层结果见summary.json。论文和既有实验文件未作修改。", ""]
    return "\n".join(lines)


def plot_results(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graphs = sorted({row["dataset"] for row in summary["rows"]})
    figure, axes = plt.subplots(len(graphs), 1, figsize=(11, 3.0 * len(graphs)), squeeze=False)
    names = ["Initial gap", "Group AUC", "AUC + gap", "Local score correction"]
    for index, graph in enumerate(graphs):
        axis = axes[index, 0]
        results = {item["rule"]: next(row for row in item["graphs"] if row["dataset"] == graph)
                   for item in summary["rule_results"] if item["method"] == "Full"}
        for offset, side in ((-0.18, "inside"), (0.18, "outside")):
            totals = np.array([results[rule][side]["n"] for rule in RULES])
            success = np.array([results[rule][side]["success"] for rule in RULES])
            positions = np.arange(len(RULES)) + offset
            axis.bar(positions, success, width=0.32, color="#187f83", label="Joint success" if offset < 0 else None)
            axis.bar(positions, totals - success, bottom=success, width=0.32, color="#d2dbe4",
                     label="Other outcome" if offset < 0 else None)
            for x, passed, total in zip(positions, success, totals):
                axis.text(x, total + 0.4, f"{passed}/{total}", ha="center", fontsize=9)
                axis.text(x, -1.3, "Yes" if side == "inside" else "No", ha="center", fontsize=8)
        axis.set_title(graph, loc="left", fontweight="bold")
        axis.set_xticks(np.arange(len(RULES)), names)
        axis.tick_params(axis="x", pad=20)
        axis.set_ylabel("Full candidates")
        axis.set_ylim(0, max(row["total"] for row in results.values()) + 4)
        axis.spines[["top", "right"]].set_visible(False)
        if index == 0:
            axis.legend(loc="upper right", frameon=False)
    figure.suptitle("Local group-score correction | exploratory development\nYes/No denote pre-compensation diagnostic membership", y=1.01)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_csv(path, rows):
    flat = []
    for row in rows:
        selected = row["selected"]
        entry = {key: row[key] for key in ("dataset", "seed", "request", "ratio", "supported",
                                          "min_cell", "min_group_auc", "audit_headroom",
                                          "train_feasible_count", "reason")}
        entry["threshold0"] = selected["thresholds"][0] if selected else None
        entry["threshold1"] = selected["thresholds"][1] if selected else None
        entry.update({f"rule_{key}": value for key, value in row["rules"].items()})
        for method, outcome in row["outcomes"].items():
            entry.update({f"{method}_{key}": outcome[key] for key in ("success", "fairness", "utility", "selected_weight")})
        flat.append(entry)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]) if flat else [])
        writer.writeheader()
        writer.writerows(flat)


def selfcheck(plan):
    labels = np.tile([1, 1, 0, 0, 1, 1, 0, 0], 40)
    groups = np.tile([0, 0, 0, 0, 1, 1, 1, 1], 40)
    probability = np.tile([0.48, 0.8, 0.1, 0.2, 0.6, 0.9, 0.1, 0.2], 40)
    train, audit = np.arange(160), np.arange(160, 320)
    result = diagnose(probability, labels, groups, train, audit, plan)
    assert result["supported"]
    assert result["selected"]["thresholds"] == [0.475, 0.5]
    assert result["rules"]["local_group_threshold_diagnostic"]
    changed = probability.copy()
    changed[audit[(groups[audit] == 0) & (labels[audit] == 1)]] = 0.1
    failed = diagnose(changed, labels, groups, train, audit, plan)
    assert failed["selected"]["thresholds"] == result["selected"]["thresholds"]
    assert failed["reason"] == "audit_not_joint"
    no_gap = diagnose(np.full(320, 0.9), labels, groups, train, audit, plan)
    assert no_gap["selected"] is None
    # Appending arbitrary unobserved nodes cannot influence TRAIN/AUDIT fitting.
    expanded = diagnose(np.r_[probability, [0.0, 1.0]], np.r_[labels, [1, 0]],
                        np.r_[groups, [0, 1]], train, audit, plan)
    assert expanded == result
    assert metrics(np.array([0.5, 0.51, 0.5, 0.49]), np.array([1, 1, 0, 0]),
                   np.array([0, 0, 1, 1]), (0.5, 0.5))["groups"]["0"]["tpr"] == 0.5
    json.dumps([result, failed, no_gap, expanded], allow_nan=False)
    print("calibration diagnostic selfcheck passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", type=Path, default=HERE / "calibration_plan.json")
    parser.add_argument("--bootstrap", type=int)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    plan = read_json(args.plan)
    if args.selfcheck:
        selfcheck(plan)
        return
    if args.input is None or args.output is None:
        parser.error("--input and --output are required for development analysis")
    repeats = args.bootstrap if args.bootstrap is not None else plan["analysis"]["bootstrap_repeats"]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, rows, status = load_diagnostics(args.input.resolve(), plan)
    membership_file = args.output / "diagnostics_before_endpoints.json"
    write_json(membership_file, {"plan_sha256": sha(args.plan), "script_sha256": sha(__file__),
                                 "source_manifest_sha256": sha(args.input / "manifest.json"),
                                 "status": status, "rows": rows})
    # Only after the pre-compensation diagnostic table is saved are the existing
    # VAL-selected development outcomes read and attached for evaluation.
    membership_hash = sha(membership_file)
    attach_outcomes(args.input.resolve(), rows, plan)
    results = [summarize_rule(rows, rule, method, plan, repeats) for rule in RULES for method in METHODS]
    restricted = [summarize_rule(rows, "local_group_threshold_diagnostic", method, plan, repeats, True)
                  for method in METHODS]
    summary = {"hypothesis_number": 2, "stage": "exploratory_development_only", "plan": plan,
               "plan_sha256": sha(args.plan), "script_sha256": sha(__file__), "status": status,
               "source_manifest_sha256": sha(args.input / "manifest.json"),
               "membership_before_endpoints_sha256": membership_hash, "rule_results": results,
               "restricted_results": restricted, "rows": rows, "source_protocol": manifest["protocol"]}
    write_json(args.output / "summary.json", summary)
    save_csv(args.output / "records.csv", rows)
    (args.output / "report.md").write_text(render(summary), encoding="utf-8")
    plot_results(summary, args.output / "condition_success.png")
    print(f"Second-hypothesis development analysis complete: {len(rows)}/{status['expected']} snapshots")


if __name__ == "__main__":
    main()
