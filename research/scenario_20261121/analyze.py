"""Analyze controlled requests without changing the manuscript or GPU outputs.

Development outcomes may inform the finite, prelisted rule selection. Confirmation
uses the frozen rule and never chooses a rule from confirmation test outcomes.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
METHODS = ("Full", "Simple")
CONTROLS = ("U", "StableCE")
METRICS = ("success", "fair_gain_U", "fair_gain_StableCE", "bacc_change_U",
           "bacc_change_StableCE", "sp_gain_StableCE", "eo_gain_StableCE")
BOOTSTRAP_SEED = 20261121


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def finite(value):
    return isinstance(value, (float, int, np.number)) and math.isfinite(value)


def mean_value(values):
    values = [float(value) for value in values if finite(value)]
    return float(np.mean(values)) if values else None


def nested(value, *keys):
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(str(key))
    return value


def feature_row(episode):
    feature = episode["features"]
    row = {key: feature.get(key) for key in (
        "min_cell", "audit_harmed_group", "audit_harmed_group_fnr_change",
        "audit_has_absolute_fnr_increase", "train_audit_direction_agree",
        "min_group_auc", "max_auc_loss", "max_bacc_loss", "max_group_bacc_loss", "audit_headroom",
    )}
    harmed = feature.get("audit_harmed_group")
    for split in ("train", "audit"):
        row[f"fnr_change_difference_{split}"] = nested(feature, "fnr_change_difference", split)
        row[f"harmed_new_fn_count_{split}"] = nested(feature, "harmed_group_new_fn_counts", split)
        row[f"harmed_fnr_change_{split}"] = nested(feature, "group_fnr_changes", split, harmed)
        for band in episode["transitions"][split]["bands"]:
            key = format(band, ".12g")
            row[f"harmed_near_new_fn_ratio_{split}_{key}"] = nested(
                feature, "harmed_group_near_new_fn", split, key, "ratio")
            row[f"harmed_near_new_fn_count_{split}_{key}"] = nested(
                feature, "harmed_group_near_new_fn", split, key, "count")
    audit_before = episode["transitions"]["audit"]["before"]
    audit_after = episode["transitions"]["audit"]["after"]
    row["audit_bacc"] = audit_after["overall"]["bacc"]
    row["audit_auc"] = audit_after["overall"]["auc"]
    rates = [audit_after["groups"][str(g)]["positive_count"] / audit_after["groups"][str(g)]["count"]
             for g in (0, 1)]
    row["audit_label_rate_gap"] = abs(rates[0] - rates[1])
    row["audit_eo_worsening"] = abs(audit_after["signed_eopp"]) - abs(audit_before["signed_eopp"])
    row["audit_sp_worsening"] = abs(audit_after["signed_sp"]) - abs(audit_before["signed_sp"])
    row["harmed_group_now_lower_tpr"] = None
    row["harmed_group_now_lower_tpr_train"] = None
    if harmed is not None:
        row["harmed_group_now_lower_tpr"] = (
            audit_after["groups"][harmed]["tpr"] < audit_after["groups"][str(1 - int(harmed))]["tpr"])
        train_after = episode["transitions"]["train"]["after"]["groups"]
        row["harmed_group_now_lower_tpr_train"] = (
            train_after[harmed]["tpr"] < train_after[str(1 - int(harmed))]["tpr"])
    return row


def outcome(candidate, reference, protocol):
    sp = reference["sp"] - candidate["sp"]
    eo = reference["eo"] - candidate["eo"]
    bacc = candidate["bacc"] - reference["bacc"]
    fairness = min(sp, eo) >= -1e-12 and (sp + eo) / 2 >= protocol["minimum_fairness_gain"] - 1e-12
    utility = bacc >= -protocol["maximum_bacc_loss"] - 1e-12
    return dict(sp_gain=sp, eo_gain=eo, fair_gain=(sp + eo) / 2,
                bacc_change=bacc, fairness_pass=fairness, utility_pass=utility)


def mechanism_metrics(episode, root):
    folder = root / "models" / episode["dataset"] / f"seed_{episode['seed']}"
    path = folder / f"{episode['request']}_{episode['ratio']:g}" / "predictions.npz"
    if not path.is_file():
        return {method: {"snapshots_available": False} for method in METHODS}
    result = {}
    with np.load(path) as saved:
        labels, groups, before, unlearned = (saved[key] for key in ("y", "s", "before", "U"))
        harmed = episode["features"].get("audit_harmed_group")
        for method in METHODS:
            selected = saved[episode["selections"][method]["key"]]
            stable = saved["StableCE"]
            values = {"snapshots_available": True}
            for split in ("train", "audit", "test"):
                ids = saved[split]
                for group in (0, 1):
                    cell = ids[groups[ids] == group]
                    positive = cell[labels[cell] == 1]
                    negative = cell[labels[cell] == 0]
                    values[f"{split}_g{group}_tpr_change_U"] = (
                        float(np.mean(selected[positive] > .5) - np.mean(unlearned[positive] > .5))
                        if len(positive) else None)
                    values[f"{split}_g{group}_fpr_change_U"] = (
                        float(np.mean(selected[negative] > .5) - np.mean(unlearned[negative] > .5))
                        if len(negative) else None)
                if harmed is not None:
                    for metric in ("tpr", "fpr"):
                        values[f"{split}_harmed_{metric}_change_U"] = values[f"{split}_g{harmed}_{metric}_change_U"]
                        other = 1 - int(harmed)
                        values[f"{split}_other_{metric}_change_U"] = values[f"{split}_g{other}_{metric}_change_U"]
                    ids = ids[(groups[ids] == int(harmed)) & (labels[ids] == 1)]
                    new = ids[(before[ids] > .5) & (unlearned[ids] <= .5)]
                    repaired = int((selected[new] > .5).sum())
                    stable_repaired = int((stable[new] > .5).sum())
                    values[f"{split}_harmed_new_fn_count"] = len(new)
                    values[f"{split}_harmed_repaired_count"] = repaired
                    values[f"{split}_harmed_stable_repaired_count"] = stable_repaired
                    values[f"{split}_harmed_repaired_rate"] = repaired / len(new) if len(new) else None
                    values[f"{split}_harmed_stable_repaired_rate"] = stable_repaired / len(new) if len(new) else None
                    values[f"{split}_harmed_repair_rate_advantage"] = (
                        (repaired - stable_repaired) / len(new) if len(new) else None)
            result[method] = values
    return result


def expected_keys(protocol, phase):
    graph_key = "development_graphs" if phase == "develop" else "confirmation_graphs"
    seed_key = "development_seeds" if phase == "develop" else "confirmation_seeds"
    return {(graph, int(seed), request, float(ratio)) for graph in protocol[graph_key]
            for seed in protocol[seed_key] for request in protocol["requests"] for ratio in protocol["ratios"]}


def episode_key(episode):
    return episode["dataset"], int(episode["seed"]), episode["request"], float(episode["ratio"])


def load_episodes(root, phase):
    manifest = read_json(root / "manifest.json")
    if manifest["stage"] != phase:
        raise ValueError(f"Input manifest stage {manifest['stage']} differs from {phase}")
    protocol = manifest["protocol"]
    expected = expected_keys(protocol, phase)
    seen, rows, feature_rows, infeasible = set(), [], [], []
    for path in sorted((root / "episodes").glob("*/*.json")):
        episode = read_json(path)
        key = episode_key(episode)
        if key in seen:
            raise ValueError(f"Duplicate episode {key}")
        seen.add(key)
        if key not in expected:
            raise ValueError(f"Unexpected episode {key}")
        if "infeasible" in episode:
            infeasible.append(dict(key=list(key), reason=episode["infeasible"]))
            continue
        feature = feature_row(episode)
        identity = dict(dataset=key[0], seed=key[1], request=key[2], ratio=key[3],
                        episode_id=f"{key[0]}/{key[1]}/{key[2]}/{key[3]:g}")
        feature_rows.append(dict(identity, **feature))
        mechanism = mechanism_metrics(episode, root)
        for method in METHODS:
            selected = episode["selections"][method]
            candidate = episode["actions"][selected["key"]]["test"]
            comparisons = {control: outcome(candidate, episode["actions"][control]["test"], protocol)
                           for control in CONTROLS}
            success = all(c["fairness_pass"] and c["utility_pass"] for c in comparisons.values())
            if success != selected["test_joint"]:
                raise ValueError(f"Cached test success disagrees at {identity['episode_id']}/{method}")
            row = dict(identity, **feature, method=method, selected_weight=selected["weight"],
                       validation_joint=selected["validation_joint"], success=success,
                       fairness_pass=all(c["fairness_pass"] for c in comparisons.values()),
                       utility_pass=all(c["utility_pass"] for c in comparisons.values()),
                       mechanism=mechanism[method])
            for control, comparison in comparisons.items():
                for metric in ("sp_gain", "eo_gain", "fair_gain", "bacc_change"):
                    row[f"{metric}_{control}"] = comparison[metric]
            rows.append(row)
    status = dict(expected=len(expected), observed=len(seen), valid=len(feature_rows),
                  missing=[list(key) for key in sorted(expected - seen)], infeasible=infeasible,
                  complete=seen == expected)
    return manifest, rows, feature_rows, status


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return dict(sorted(groups.items()))


def counts(rows):
    return dict(n=len(rows), seeds=len({row["seed"] for row in rows}),
                success=sum(row["success"] for row in rows),
                fairness_pass=sum(row["fairness_pass"] for row in rows),
                utility_pass=sum(row["utility_pass"] for row in rows),
                means={metric: mean_value(row[metric] for row in rows) for metric in METRICS})


def bootstrap_effect(rows, membership=None, repeats=2000):
    """Fixed-graph equal weighting, resampling original-model seed blocks jointly.

    With membership, estimate inside minus outside on graphs that have both
    sides. Seed resampling preserves dependencies among deletion requests.
    """
    groups = grouped(rows, ("dataset",))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    point, draws, retained = [], [], []
    for (graph,), graph_rows in groups.items():
        by_seed = grouped(graph_rows, ("seed",))
        if membership is not None and not all(any(row[membership] == flag for row in graph_rows)
                                              for flag in (False, True)):
            continue
        seeds = list(by_seed)
        samples = rng.integers(0, len(seeds), size=(repeats, len(seeds)))
        sides = (True, False) if membership is not None else (None,)
        graph_point, graph_draws = [], []
        for side in sides:
            blocks = [[row for row in by_seed[seed] if side is None or row[membership] == side]
                      for seed in seeds]
            block_counts = np.array([len(block) for block in blocks])
            block_sums = np.array([[sum(float(row[metric]) for row in block) for metric in METRICS]
                                   for block in blocks])
            graph_point.append(block_sums.sum(axis=0) / block_counts.sum())
            numerator = block_sums[samples].sum(axis=1)
            denominator = block_counts[samples].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                graph_draws.append(numerator / denominator[:, None])
        point.append(graph_point[0] if membership is None else graph_point[0] - graph_point[1])
        draws.append(graph_draws[0] if membership is None else graph_draws[0] - graph_draws[1])
        retained.append(dict(dataset=graph, seeds=len(seeds), n=len(graph_rows)))
    if not retained:
        return dict(graphs=[], estimates={}, bootstrap_repeats=repeats, valid_bootstraps=0)
    estimate = np.mean(point, axis=0)
    distribution = np.mean(draws, axis=0)
    usable = np.isfinite(distribution).all(axis=1)
    enough_blocks = all(row["seeds"] >= 2 for row in retained)
    output = {}
    for index, metric in enumerate(METRICS):
        interval = (np.quantile(distribution[usable, index], [.025, .975]).tolist()
                    if enough_blocks and usable.sum() >= 100 else None)
        output[metric] = dict(mean=float(estimate[index]), ci95=interval)
    return dict(graphs=retained, estimates=output, bootstrap_repeats=repeats,
                valid_bootstraps=int(usable.sum()),
                interpretation="Descriptive seed-block uncertainty for these fixed graphs; no independent-graph population claim.")


def rule_membership(row, rule, basic):
    eligible = all(finite(row.get(key)) and row[key] >= basic[key]
                   for key in ("min_cell", "min_group_auc", "audit_headroom"))
    eligible = eligible and finite(row.get("max_auc_loss")) and row["max_auc_loss"] <= rule["max_auc_loss"]
    if not eligible:
        return False, False
    if rule["family"] == "basic":
        return True, True
    condition = row["audit_has_absolute_fnr_increase"] is True and row["train_audit_direction_agree"] is True
    condition = condition and finite(row["harmed_fnr_change_train"]) and row["harmed_fnr_change_train"] > 0
    condition = condition and row["harmed_group_now_lower_tpr"] is True
    condition = condition and row["harmed_group_now_lower_tpr_train"] is True
    threshold = rule["min_new_fn_count_each_split"]
    condition = condition and all(finite(row[f"harmed_new_fn_count_{split}"])
                                  and row[f"harmed_new_fn_count_{split}"] >= threshold
                                  for split in ("train", "audit"))
    if rule.get("band") is not None:
        key = f"harmed_near_new_fn_ratio_audit_{format(rule['band'], '.12g')}"
        value = row.get(key)
        condition = condition and finite(value) and value >= rule["min_audit_boundary_ratio"]
    return True, bool(condition)


def rule_summary(rows, rule, plan, repeats):
    marked = []
    for row in rows:
        eligible, condition = rule_membership(row, rule, plan["global_basic"])
        if eligible:
            marked.append(dict(row, condition=condition))
    graph_rows = []
    graphs = sorted({row["dataset"] for row in rows})
    coverage = plan["coverage_requirements"]
    all_groups = grouped(marked, ("dataset",))
    for graph in graphs:
        values = all_groups.get((graph,), [])
        inside = [row for row in values if row["condition"]]
        outside = [row for row in values if not row["condition"]]
        evaluable = (len(inside) >= coverage["per_graph_min_rule_positive"]
                     and len(outside) >= coverage["per_graph_min_primary_rule_negative"]
                     and len({r["seed"] for r in inside}) >= coverage["per_graph_min_distinct_base_seeds_positive"]
                     and len({r["seed"] for r in outside}) >= coverage["per_graph_min_distinct_base_seeds_negative"])
        precision_in = mean_value(row["success"] for row in inside)
        precision_out = mean_value(row["success"] for row in outside)
        enrichment = (precision_in - precision_out
                      if precision_in is not None and precision_out is not None else None)
        graph_rows.append(dict(dataset=graph, inside=counts(inside), outside=counts(outside),
                               evaluable=evaluable, precision_in=precision_in, precision_out=precision_out,
                               enrichment=enrichment,
                               coverage=len(inside) / sum(r["dataset"] == graph for r in rows)))
    evaluable_graphs = {g["dataset"] for g in graph_rows if g["evaluable"]}
    evaluable_rows = [r for r in marked if r["dataset"] in evaluable_graphs]
    metrics = dict(evaluable_graphs=len(evaluable_graphs),
                   graph_equal_precision=mean_value(g["precision_in"] for g in graph_rows if g["evaluable"]),
                   graph_equal_enrichment=mean_value(g["enrichment"] for g in graph_rows if g["evaluable"]),
                   graph_equal_coverage=mean_value(g["coverage"] for g in graph_rows),
                   graphs_positive=sum(g["evaluable"] and g["enrichment"] > 0 for g in graph_rows),
                   minimum_enrichment=min((g["enrichment"] for g in graph_rows if g["evaluable"]),default=None))
    gates = plan["selection_gates"]
    failed = []
    if not rule["selectable_as_scenario"]:
        failed.append("basic_reference_not_selectable")
    if metrics["evaluable_graphs"] < coverage["development_min_evaluable_graphs"]:
        failed.append("insufficient_evaluable_graphs")
    for key, target_key in (("graph_equal_precision", "minimum_graph_equal_precision"),
                            ("graph_equal_enrichment", "minimum_graph_equal_enrichment"),
                            ("graphs_positive", "minimum_evaluable_graphs_with_positive_enrichment"),
                            ("minimum_enrichment", "minimum_enrichment_on_each_evaluable_graph")):
        if metrics[key] is None or metrics[key] < gates[target_key] - 1e-12:
            failed.append(key)
    return dict(rule=rule, eligible=len(marked), inside=sum(row["condition"] for row in marked),
                graphs=graph_rows, inside_effect=bootstrap_effect([r for r in marked if r["condition"]], repeats=repeats),
                outside_effect=bootstrap_effect([r for r in marked if not r["condition"]], repeats=repeats),
                contrast=bootstrap_effect(evaluable_rows, "condition", repeats), marked=marked,
                selection_metrics=metrics, failed_gates=failed, selectable=not failed)


def feature_availability(rows):
    keys = sorted({key for row in rows for key in row
                   if key not in ("dataset", "seed", "ratio", "request", "episode_id")})
    output = []
    for (graph,), values in grouped(rows, ("dataset",)).items():
        for key in keys:
            observed = [row.get(key) for row in values if row.get(key) is not None]
            numeric = [float(value) for value in observed if finite(value)]
            output.append(dict(dataset=graph, feature=key, available=len(observed), n=len(values),
                               mean=mean_value(numeric), minimum=min(numeric) if numeric else None,
                               maximum=max(numeric) if numeric else None))
    return output


def confirmation_panel(result, plan):
    names = {name.lower() for name in plan["scope"]["confirmation_graphs_fixed_in_advance"]}
    graphs = [g for g in result["graphs"] if g["dataset"].lower() in names]
    covered = {g["dataset"].lower() for g in graphs if g["evaluable"]}
    return dict(prelisted_new_graphs=sorted(names), graphs=graphs,
                both_new_graphs_evaluable=covered == names,
                graph_equal_precision=mean_value(g["precision_in"] for g in graphs if g["evaluable"]),
                graph_equal_enrichment=mean_value(g["enrichment"] for g in graphs if g["evaluable"]),
                graph_equal_effect=bootstrap_effect([r for r in result["marked"]
                                                      if r["dataset"].lower() in covered], "condition"),
                interpretation="Rice/MIT are the new-graph panel; the other confirmation graphs replicate requests on previously used graphs.")


def matched_comparison(marked, calipers, repeats):
    """Greedy nonreplacement matching uses only initial audit features.

    Match within graph and ratio, with optional same original-model seed. A
    matching failure is reported rather than relaxing calipers after outcomes.
    """
    keys = ["dataset", "ratio"]
    if calipers.get("same_seed", True):
        keys.append("seed")
    pairs = []
    for _, values in grouped(marked, tuple(keys)).items():
        inside = [row for row in values if row["condition"]]
        outside = [row for row in values if not row["condition"]]
        candidates = []
        for a in inside:
            for b in outside:
                gap_distance = abs(a["audit_headroom"] - b["audit_headroom"])
                bacc_distance = abs(a["audit_bacc"] - b["audit_bacc"])
                if gap_distance <= calipers["audit_gap"] and bacc_distance <= calipers["audit_bacc"]:
                    distance = gap_distance / calipers["audit_gap"] + bacc_distance / calipers["audit_bacc"]
                    candidates.append((distance, a["episode_id"], b["episode_id"], a, b))
        used = set()
        for distance, a_id, b_id, a, b in sorted(candidates, key=lambda value: value[:3]):
            if a_id in used or b_id in used:
                continue
            used.update((a_id, b_id))
            pair = dict(dataset=a["dataset"], seed=a["seed"], request=a["request"], ratio=a["ratio"],
                        inside=a_id, outside=b_id, distance=distance,
                        outside_seed=b["seed"], success=a["success"] - b["success"])
            pair.update({metric: a[metric] - b[metric] for metric in METRICS})
            pairs.append(pair)
    return dict(calipers=calipers, n_pairs=len(pairs), pairs=pairs,
                effect=bootstrap_effect(pairs, repeats=repeats))


def mechanism_summary(rows):
    output = []
    for (graph, method), values in grouped(rows, ("dataset", "method")).items():
        keys = sorted({key for row in values for key in row["mechanism"]})
        metrics = {key: mean_value(row["mechanism"].get(key) for row in values)
                   for key in keys}
        # Aggregate count-based repair rates alongside the mean per-request rates.
        for split in ("audit", "test"):
            denominator = sum(row["mechanism"].get(f"{split}_harmed_new_fn_count", 0) for row in values)
            for action, key in (("selected", "repaired"), ("stable", "stable_repaired")):
                numerator = sum(row["mechanism"].get(f"{split}_harmed_{key}_count", 0) for row in values)
                metrics[f"{split}_{action}_pooled_repair_rate"] = numerator / denominator if denominator else None
            metrics[f"{split}_pooled_new_fn_count"] = denominator
        output.append(dict(dataset=graph, method=method, n=len(values), metrics=metrics))
    return output


def save_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def choose_rule(results):
    candidates = [row for row in results if row["method"] == "Full" and row["selectable"]]
    table = [dict(rule_id=row["rule"]["id"], metrics=row["selection_metrics"],
                  failed_gates=row["failed_gates"], selectable=row["selectable"])
             for row in results if row["method"] == "Full"]
    if not candidates:
        return dict(selected_rule_id=None, decision="No prelisted scenario rule met the development targets.",
                    selection_table=table)
    best = max(row["selection_metrics"]["graph_equal_enrichment"] for row in candidates)
    ties = [row for row in candidates
            if row["selection_metrics"]["graph_equal_enrichment"] >= best - .02 - 1e-12]
    band_order = {None: 0, .05: 0, .025: 1, .1: 2}
    selected = min(ties, key=lambda row: (
        0 if row["rule"]["family"] == "direction" else 1,
        -row["selection_metrics"]["graph_equal_coverage"],
        row["rule"]["max_auc_loss"], band_order[row["rule"]["band"]], row["rule"]["id"],
    ))
    return dict(selected_rule_id=selected["rule"]["id"],
                decision="Selected on development outcomes; independent confirmation remains required.",
                selection_table=table)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def frozen_artifact(summary, plan, plan_path, manifest, rule_results):
    if not summary["status"]["complete"]:
        raise ValueError("Cannot freeze a rule from incomplete development results")
    if summary["status"]["expected"] != plan["scope"]["development_episode_count"]:
        raise ValueError("Development roster differs from the rule selection plan")
    selection = summary["selection"]
    chosen = next((r["rule"] for r in rule_results
                   if r["method"] == "Full" and r["rule"]["id"] == selection["selected_rule_id"]),None)
    return dict(frozen=True, development_complete=True, selected_rule_id=selection["selected_rule_id"],
                rule=chosen, plan=plan, plan_sha256=file_sha(plan_path),
                plan_canonical_sha256=canonical_sha(plan),
                protocol=manifest["protocol"], protocol_canonical_sha256=canonical_sha(manifest["protocol"]),
                development_manifest_sha256=summary["source_manifest_sha256"],
                analyzer_sha256=file_sha(__file__), development_status=summary["status"],
                selection=selection,
                interpretation="A null selected rule means no supported scene was found; it must not be silently replaced.")


def validate_frozen(frozen):
    if frozen.get("frozen") is not True or frozen.get("development_complete") is not True:
        raise ValueError("A valid frozen decision is required before reading confirmation endpoints")
    if canonical_sha(frozen["plan"]) != frozen["plan_canonical_sha256"]:
        raise ValueError("Frozen plan does not match its hash")
    if canonical_sha(frozen["protocol"]) != frozen["protocol_canonical_sha256"]:
        raise ValueError("Frozen protocol does not match its hash")
    chosen = frozen.get("rule")
    if chosen is None:
        if frozen.get("selected_rule_id") is not None:
            raise ValueError("Null rule with a non-null selected id")
    elif chosen not in frozen["plan"]["rules"] or chosen["id"] != frozen["selected_rule_id"]:
        raise ValueError("Frozen selected rule differs from its plan")


def display(value, scale=1, decimals=2):
    return f"{value * scale:.{decimals}f}" if finite(value) else "—"


def render(summary):
    status = summary["status"]
    lines = ["# 删除请求场景实验分析", "",
             f"阶段 {summary['phase']}。已记录 {status['observed']}/{status['expected']} 个预列请求，",
             f"有效 {status['valid']} 个，不可行 {len(status['infeasible'])} 个。",
             "结果完整。" if status["complete"] else "运行尚未完整，以下仅为进度快照。", "",
             "规则输入来自补偿前的TRAIN/AUDIT，公平权重仅在VAL选择。TEST只评价已选模型。",
             "各请求共享原模型，区间按原模型种子成块重采样，各图等权。区间描述所测固定图，",
             "不将删除请求或种子当成独立新图。", "",
             "## 逐图结果", "",
             "| 图 | 方法 | 联合达标 | 公平条件通过 | 效用条件通过 | 相对U公平收益pp | 相对StableCE公平收益pp | 相对U的BAcc变化pp | 相对StableCE的BAcc变化pp |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for entry in summary["by_graph"]:
        c, m = entry["counts"], entry["counts"]["means"]
        cells = [entry["dataset"], entry["method"], f"{c['success']}/{c['n']}",
                 f"{c['fairness_pass']}/{c['n']}", f"{c['utility_pass']}/{c['n']}"]
        cells += [display(m[key],100) for key in METRICS[1:5]]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 按请求类型及删除比例", "",
              "| 图 | 方法 | 请求 | 比例 | 联合达标 | 公平收益vsStableCE pp | BAcc变化vsStableCE pp |",
              "|---|---|---|---:|---:|---:|---:|"]
    for entry in summary["by_request"]:
        c = entry["counts"]
        lines.append("| " + " | ".join([entry["dataset"],entry["method"],entry["request"],
                     display(entry["ratio"],100,0)+"%",f"{c['success']}/{c['n']}",
                     display(c["means"]["fair_gain_StableCE"],100),
                     display(c["means"]["bacc_change_StableCE"],100)])+" |")
    lines += ["", "## 前置特征可用性", "",
              "None表示指标无定义或没有新增漏判分母，不能填成零。", "",
              "| 图 | 特征 | 可用 | 均值 | 最小 | 最大 |", "|---|---|---:|---:|---:|---:|"]
    for row in summary["feature_availability"]:
        lines.append("| " + " | ".join([row["dataset"],row["feature"],f"{row['available']}/{row['n']}",
                     display(row["mean"],decimals=4),display(row["minimum"],decimals=4),
                     display(row["maximum"],decimals=4)])+" |")
    if summary.get("rules"):
        lines += ["", "## 预列规则的条件内外结果", "",
                  "条件外限制在同一基础支持、分类能力和AUC损失范围。只用同图两侧均有数据的图计算差异。", "",
                  "| 规则 | 方法 | 图 | 条件内达标 | 条件外达标 | 覆盖可评价 |", "|---|---|---|---:|---:|---|"]
        for entry in summary["rules"]:
            for graph in entry["graphs"]:
                a,b=graph["inside"],graph["outside"]
                lines.append("| " + " | ".join([entry["rule"]["id"],entry["method"],graph["dataset"],
                             f"{a['success']}/{a['n']}",f"{b['success']}/{b['n']}",
                             "是" if graph["evaluable"] else "不足"])+" |")
        lines += ["", "## 初始条件匹配诊断", "",
                  "固定在同图、同原模型种子、同删除比例内匹配，AUDIT初始平均差距及BAcc各相差不超过2个百分点。",
                  "匹配仅使用前置协变量，不用于选择或放宽场景。零配对表示当前数据无法做这一对照。", "",
                  "| 规则 | 方法 | 配对数 | 匹配后达标率差pp |", "|---|---|---:|---:|"]
        for entry in summary["rules"]:
            match=entry["matching"]
            effect=match["effect"]["estimates"].get("success",{}).get("mean")
            lines.append("| " + " | ".join([entry["rule"]["id"],entry["method"],str(match["n_pairs"]),
                         display(effect,100)])+" |")
    if summary.get("selection") is not None:
        lines += ["", "## 规则选择状态", "", json.dumps(summary["selection"],ensure_ascii=False,indent=2)]
    lines += ["", "## 新增漏判修复与各组错误率", "",
              "受损组只根据AUDIT的补偿前变化确定，沿用到TEST。修复分母为该组原本判对、U新增漏判的节点。",
              "不同请求可能重复涉及同一节点，合并计数用于描述修复，不代表独立样本。", "",
              "| 图 | 方法 | TEST新增FN计数 | 选中方法修复率% | StableCE修复率% | 组0 TPR变化pp | 组1 TPR变化pp | 组0 FPR变化pp | 组1 FPR变化pp |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["mechanism"]:
        m=row["metrics"]
        cells=[row["dataset"],row["method"],display(m.get("test_pooled_new_fn_count"),decimals=0),
               display(m.get("test_selected_pooled_repair_rate"),100),
               display(m.get("test_stable_pooled_repair_rate"),100)]
        cells += [display(m.get(f"test_g{g}_{metric}_change_U"),100)
                  for metric in ("tpr","fpr") for g in (0,1)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "完整的种子分块区间、匹配覆盖及条件内外连续效应见summary.json。",
              "本脚本未修改论文。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("develop","confirm"),required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--rule",type=Path,default=HERE/"frozen_rule.json")
    parser.add_argument("--plan",type=Path,default=HERE/"rule_selection_plan.json")
    parser.add_argument("--bootstrap",type=int,default=2000)
    args=parser.parse_args()
    if args.phase == "confirm":
        if args.freeze:
            raise ValueError("Confirmation cannot select or overwrite a rule")
        frozen=read_json(args.rule)
        validate_frozen(frozen)
    manifest,rows,features,status=load_episodes(args.input.resolve(),args.phase)
    if args.phase == "confirm" and canonical_sha(manifest["protocol"]) != frozen["protocol_canonical_sha256"]:
        raise ValueError("Confirmation run protocol differs from the frozen development protocol")
    summary=dict(phase=args.phase,status=status,source_manifest_sha256=file_sha(args.input/"manifest.json"),
                 by_graph=[],by_request=[],feature_availability=feature_availability(features),
                 mechanism=mechanism_summary(rows),rules=[],overall={})
    for (graph,method),values in grouped(rows,("dataset","method")).items():
        summary["by_graph"].append(dict(dataset=graph,method=method,counts=counts(values),
                                        effect=bootstrap_effect(values,repeats=args.bootstrap)))
    for (graph,method,request,ratio),values in grouped(rows,("dataset","method","request","ratio")).items():
        summary["by_request"].append(dict(dataset=graph,method=method,request=request,ratio=ratio,
                                          counts=counts(values)))
    for method in METHODS:
        summary["overall"][method]=bootstrap_effect([r for r in rows if r["method"]==method],repeats=args.bootstrap)
    plan = read_json(args.plan) if args.phase == "develop" and args.plan.is_file() else None
    if args.phase == "confirm":
        plan = frozen["plan"]
        summary["frozen_rule_sha256"] = file_sha(args.rule)
        summary["frozen_selected_rule_id"] = frozen["selected_rule_id"]
    rule_results=[]
    if plan is not None:
        plan_rules=plan["rules"] if args.phase=="develop" else ([frozen["rule"]] if frozen["rule"] else [])
        for rule in plan_rules:
            for method in METHODS:
                values=[r for r in rows if r["method"]==method]
                result=rule_summary(values,rule,plan,args.bootstrap)
                result["method"]=method
                calipers = dict(audit_gap=.02, audit_bacc=.02, same_seed=True)
                result["matching"] = matched_comparison(result["marked"],calipers,args.bootstrap)
                result["initial_condition_overlap"] = {
                    str(side): {key: dict(n=sum(finite(r.get(key)) for r in result["marked"] if r["condition"] == side),
                                         mean=mean_value(r[key] for r in result["marked"] if r["condition"] == side),
                                         minimum=min((r[key] for r in result["marked"] if r["condition"] == side),default=None),
                                         maximum=max((r[key] for r in result["marked"] if r["condition"] == side),default=None))
                                for key in ("audit_headroom","audit_bacc","audit_label_rate_gap","ratio")}
                    for side in (True,False)}
                if rule["family"] == "boundary":
                    direction = dict(rule, family="direction", band=None, min_audit_boundary_ratio=None)
                    restricted = [row for row in result["marked"]
                                  if rule_membership(row,direction,plan["global_basic"])[1]]
                    result["boundary_increment_beyond_direction"] = dict(
                        positive=sum(row["condition"] for row in restricted),
                        negative=sum(not row["condition"] for row in restricted),
                        contrast=bootstrap_effect(restricted,"condition",args.bootstrap))
                result["condition_mechanism"] = {
                    str(side): mechanism_summary([row for row in result["marked"] if row["condition"] == side])
                    for side in (True,False)}
                if args.phase == "confirm":
                    result["confirmation_new_graph_panel"] = confirmation_panel(result,plan)
                rule_results.append(result)
                public=dict(result)
                public.pop("marked")
                summary["rules"].append(public)
        if args.phase == "develop":
            summary["selection"] = choose_rule(rule_results)
            summary["selection"]["provisional"] = not status["complete"]
            chosen_id = summary["selection"]["selected_rule_id"]
            summary["selected_rule_count_sensitivity"] = []
            if chosen_id is not None:
                chosen = next(rule for rule in plan["rules"] if rule["id"] == chosen_id)
                alternatives = plan["diagnostic_checks_not_used_to_expand_grid"]["new_fn_count_sensitivity"]["alternative_counts"]
                for threshold in alternatives:
                    changed = dict(chosen,min_new_fn_count_each_split=threshold)
                    sensitivity = rule_summary([r for r in rows if r["method"] == "Full"],changed,plan,args.bootstrap)
                    sensitivity.pop("marked")
                    sensitivity["not_used_for_selection"] = True
                    summary["selected_rule_count_sensitivity"].append(sensitivity)
        else:
            summary["selection"] = dict(selected_rule_id=frozen["selected_rule_id"],
                                          decision="Frozen development choice; confirmation cannot reselect.")
    if args.freeze and plan is None:
        raise ValueError("A prelisted rule selection plan is required for freezing")
    if args.freeze:
        frozen=frozen_artifact(summary,plan,args.plan,manifest,rule_results)
        if args.freeze.exists() and read_json(args.freeze) != frozen:
            raise ValueError("Existing frozen decision differs; preserve it and use a distinct new protocol")
        write_json(args.freeze,frozen)
        summary["freeze_path"]=str(args.freeze.resolve())
        summary["freeze_sha256"]=file_sha(args.freeze)
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/"summary.json",summary)
    flat=[{key:value for key,value in row.items() if key!="mechanism"} for row in rows]
    for out,row in zip(flat,rows):
        out.update({f"mechanism_{key}":value for key,value in row["mechanism"].items()})
    save_csv(args.output/"records.csv",flat)
    save_csv(args.output/"episode_features.csv",features)
    (args.output/"report.md").write_text(render(summary),encoding="utf-8")
    print(f"{args.phase}: {status['observed']}/{status['expected']} episodes, complete={status['complete']}")


if __name__=="__main__":
    main()
