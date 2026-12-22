"""Explore reproducible group gaps on the fixed development batch only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import calibration_diagnostic as calibration


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_INPUT = ROOT / "local_archive/scenario_20261121/develop_v1"
DEFAULT_OUTPUT = ROOT / "local_archive/scenario_20261121/gap_reliability"
RULES = ("gap4", "train_audit_metric_signs", "same_current_harmed_group", "direction_joint",
         "reliable_164", "reliable_200", "direction_and_audit_halves")
RELIABILITY_RULES = ("reliable_164", "reliable_200")


def sign(value):
    return int(np.sign(value)) if value is not None and abs(value) > 1e-12 else 0


def describe(probability, labels, groups, indices):
    probability, labels, groups = (array[indices] for array in (probability, labels, groups))
    prediction = probability > .5
    cells = [[int(((groups == group) & (labels == label)).sum()) for label in (0, 1)]
             for group in (0, 1)]
    result = dict(count=len(indices), cells=cells, min_cell=min(value for row in cells for value in row))
    for metric in ("sp", "eo"):
        mask = np.ones(len(labels), dtype=bool) if metric == "sp" else labels == 1
        counts = [int((mask & (groups == group)).sum()) for group in (0, 1)]
        rates = [float(prediction[mask & (groups == group)].mean()) if counts[group] else None
                 for group in (0, 1)]
        gap, scale, ratio = None, None, None
        if all(value is not None for value in rates):
            gap = rates[0] - rates[1]
            scale = float(np.sqrt(sum(rate * (1 - rate) / count
                                      for rate, count in zip(rates, counts))))
            ratio = abs(gap) / scale if scale > 0 else (0. if abs(gap) <= 1e-12 else None)
        result[metric] = dict(counts=counts, rates=rates, gap=gap,
                              bernoulli_scale=scale, absolute_gap_scale_ratio=ratio)
    positive, negative = labels == 1, labels == 0
    result["bacc"] = float((prediction[positive].mean() + (~prediction[negative]).mean()) / 2)
    result["mean_gap"] = (abs(result["sp"]["gap"]) + abs(result["eo"]["gap"])) / 2
    return result


def audit_halves(labels, groups, audit, seed):
    rng = np.random.default_rng(seed)
    halves = [[], []]
    for group in (0, 1):
        for label in (0, 1):
            cell = audit[(groups[audit] == group) & (labels[audit] == label)]
            shuffled = rng.permutation(cell)
            midpoint = len(cell) // 2
            halves[0].extend(shuffled[:midpoint])
            halves[1].extend(shuffled[midpoint:])
    return [np.sort(np.asarray(indices, dtype=np.int64)) for indices in halves]


def member_features(saved, seed, plan):
    probability, labels, groups = (saved[key] for key in ("U", "y", "s"))
    split = {key: saved[key] for key in ("train", "audit")}
    if np.intersect1d(split["train"], split["audit"]).size:
        raise ValueError("TRAIN and AUDIT overlap")
    descriptions = {name: describe(probability, labels, groups, indices) for name, indices in split.items()}
    half_indices = audit_halves(labels, groups, split["audit"],
                                plan["audit_half_diagnostic"]["seed"] + seed)
    halves = [describe(probability, labels, groups, indices) for indices in half_indices]
    original_ids = saved["original_ids"]
    half_shas = [hashlib.sha256(original_ids[indices].astype(np.int64).tobytes()).hexdigest()
                 for indices in half_indices]
    supported = min(d["min_cell"] for d in descriptions.values()) >= plan["support"]["minimum_each_SY_cell"]
    signs = {name: [sign(d[metric]["gap"]) for metric in ("sp", "eo")]
             for name, d in descriptions.items()}
    across = all(signs["train"][i] == signs["audit"][i] != 0 for i in (0, 1))
    harmed_same = all(pair[0] == pair[1] != 0 for pair in signs.values())
    joint = across and harmed_same
    ratios = [d[metric]["absolute_gap_scale_ratio"] for d in descriptions.values() for metric in ("sp", "eo")]
    minimum_ratio = min(ratios) if all(value is not None for value in ratios) else None
    repeated = all(sign(half[metric]["gap"]) == signs["audit"][i] != 0
                   for half in halves for i, metric in enumerate(("sp", "eo")))
    rules = dict(gap4=supported and descriptions["audit"]["mean_gap"] >= .04,
                 train_audit_metric_signs=supported and across,
                 same_current_harmed_group=supported and harmed_same,
                 direction_joint=supported and joint,
                 direction_and_audit_halves=supported and joint and repeated)
    for rule in plan["reliability_rules"]:
        rules[rule["id"]] = (supported and joint and minimum_ratio is not None
                              and minimum_ratio >= rule["minimum_ratio_each_metric_each_split"] - 1e-12)
    return dict(supported=bool(supported), descriptions=descriptions, audit_halves=halves,
                audit_half_original_id_sha256=half_shas, minimum_scale_ratio=minimum_ratio,
                audit_headroom=descriptions["audit"]["mean_gap"],
                audit_bacc=descriptions["audit"]["bacc"],
                rules={key: bool(rules[key]) for key in RULES})


def load_membership(root, plan):
    manifest = calibration.read_json(root / "manifest.json")
    if manifest["stage"] != "develop" or set(manifest["datasets"]) != {"pokec_z", "income", "credit"}:
        raise ValueError("Only the fixed three-graph development output is permitted")
    protocol = manifest["protocol"]
    expected = {(dataset, seed, request, float(ratio)) for dataset in protocol["development_graphs"]
                for seed in protocol["development_seeds"] for request in protocol["requests"]
                for ratio in protocol["ratios"]}
    rows, seen, half_fingerprints = [], set(), {}
    for path in sorted((root / "models").glob("*/seed_*/*/predictions.npz")):
        dataset, seed_folder, request_folder, _ = path.relative_to(root / "models").parts
        request, ratio = request_folder.rsplit("_", 1)
        seed, ratio = int(seed_folder.removeprefix("seed_")), float(ratio)
        key = dataset, seed, request, ratio
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected development snapshot {key}")
        seen.add(key)
        with np.load(path) as saved:
            features = member_features(saved, seed, plan)
        parent = dataset, seed
        if parent in half_fingerprints and half_fingerprints[parent] != features["audit_half_original_id_sha256"]:
            raise ValueError("Audit half assignment changed across requests sharing an original model")
        half_fingerprints[parent] = features["audit_half_original_id_sha256"]
        rows.append(dict(dataset=dataset, seed=seed, request=request, ratio=ratio,
                         episode_id=f"{dataset}/{seed}/{request}/{ratio:g}", **features))
    if seen != expected:
        raise ValueError(f"Development snapshots incomplete: {len(seen)}/{len(expected)}")
    return manifest, rows


def match_covariates(rows, rule):
    used, pairs = set(), []
    for inside in rows:
        if not inside["supported"] or not inside["rules"][rule]:
            continue
        candidates = []
        for outside in rows:
            if (not outside["supported"] or not outside["rules"]["direction_joint"]
                    or outside["rules"][rule] or outside["episode_id"] in used
                    or (inside["dataset"], inside["seed"], inside["ratio"])
                    != (outside["dataset"], outside["seed"], outside["ratio"])):
                continue
            gap = abs(inside["audit_headroom"] - outside["audit_headroom"])
            bacc = abs(inside["audit_bacc"] - outside["audit_bacc"])
            if gap <= .02 and bacc <= .02:
                candidates.append((gap + bacc, outside["episode_id"], outside))
        if candidates:
            outside = min(candidates, key=lambda item: item[:2])[2]
            used.add(outside["episode_id"])
            pairs.append(dict(dataset=inside["dataset"], seed=inside["seed"],
                              inside=inside["episode_id"], outside=outside["episode_id"]))
    return pairs


def summarize(rows, rule, method, plan, population=None):
    selected_rows = [dict(row, supported=row["supported"] and (population is None or row["rules"][population]))
                     for row in rows]
    settings = plan["statistics"]
    analysis = {"analysis": {"bootstrap_seed": settings["bootstrap_seed"],
                             "informative_comparison_minimum": {
                                 "positive": settings["informative_minimum_each_side"],
                                 "negative": settings["informative_minimum_each_side"],
                                 "base_seeds_each_side": settings["informative_minimum_distinct_parent_seeds_each_side"]}}}
    result = calibration.summarize_rule(selected_rows, rule, method, analysis, settings["bootstrap_repeats"])
    result["population"] = population or "supported"
    return result


def format_count(counts):
    return f"{counts['success']}/{counts['n']}"


def render(summary):
    lines = ["# 群体差距相对于估计噪声的探索", "",
             "本报告只使用72个开发设置，没有读取任何Rice或MIT数据、日志或端点。",
             "规则和切分种子先写入plan.json，前置分组及匹配也先于终点读取保存。",
             "简单Bernoulli尺度忽略图节点相关性，只是可观测噪声启发式，不能解释成图上有效的标准误或显著性检验。",
             "每张图仅3个原模型种子，其多个删除请求相互依赖。", "",
             "## 全部预列规则", "",
             "| 规则 | 方法 | 图 | 满足时达标 | 不满足时达标 | 达标率差pp | 两侧支持充分 |",
             "|---|---|---|---:|---:|---:|---|"]
    for result in summary["results"]:
        for graph in result["graphs"]:
            lines.append(f"| {result['rule']} | {result['method']} | {graph['dataset']} | "
                         f"{format_count(graph['inside'])} | {format_count(graph['outside'])} | "
                         f"{calibration.value_text(graph['enrichment'],100)} | {'是' if graph['informative'] else '不足'} |")
    lines += ["", "## 可靠性信号的增量", "",
              "前两种方向基线分别要求TRAIN/AUDIT同一指标同号，以及每个split的SP/EOpp当前受损组相同。",
              "下表分别限于联合方向一致设置和AUDIT平均初始差距至少4个百分点的设置。", "",
              "| 限定人群 | 规则 | 方法 | 图 | 满足时达标 | 不满足时达标 | 达标率差pp | 支持充分 |",
              "|---|---|---|---|---:|---:|---:|---|"]
    for result in summary["restricted"]:
        for graph in result["graphs"]:
            lines.append(f"| {result['population']} | {result['rule']} | {result['method']} | {graph['dataset']} | "
                         f"{format_count(graph['inside'])} | {format_count(graph['outside'])} | "
                         f"{calibration.value_text(graph['enrichment'],100)} | {'是' if graph['informative'] else '不足'} |")
    lines += ["", "## 同起点条件匹配", "",
              "仅在方向一致的设置内，同图、同原模型种子、同删除比例一对一匹配，"
              "审查集平均差距与BAcc各相差不超过2个百分点。匹配只看前置协变量，未依据端点选配对。", "",
              "| 规则 | 方法 | 配对数 | 原模型种子块数 | 匹配后达标率差pp |",
              "|---|---|---:|---:|---:|"]
    for result in summary["matched"]:
        lines.append(f"| {result['rule']} | {result['method']} | {result['pairs']} | {result['seed_blocks']} | "
                     f"{calibration.value_text(result['difference'],100)} |")
    lines += ["", "## 图等权差异及不确定范围", ""]
    for result in summary["results"]:
        if result["method"] == "Full":
            pooled = result["graph_equal"]
            ci = [round(100*x, 3) for x in pooled["ci95"]] if pooled["ci95"] else None
            lines.append(f"- {result['rule']}，可比较图数{pooled['graphs']}，差异"
                         f"{calibration.value_text(pooled['enrichment'],100)}个百分点，95%种子分块区间{ci}个百分点。")
    lines += ["", "二分审查仅使用预定的一次(S,Y)分层切分。两半都同向用于重复性描述，"
              "没有搜索有利切分。匹配为零或两侧支持不足时，当前数据不能证明该信号具有独立区分能力。",
              "即使某条开发规则有利，也不构成新的独立确认，不能据此宣称场景已经确定。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    root, out = args.input.resolve(), args.output.resolve()
    plan_path = out / "plan.json"
    plan = calibration.read_json(plan_path)
    manifest, rows = load_membership(root, plan)
    pairs = {rule: match_covariates(rows, rule) for rule in RELIABILITY_RULES}
    membership_file = out / "membership_before_endpoints.json"
    calibration.write_json(membership_file, dict(plan_sha256=calibration.sha(plan_path),
                                                script_sha256=calibration.sha(__file__),
                                                manifest_sha256=calibration.sha(root / "manifest.json"),
                                                rows=rows, matched_pairs=pairs))
    # Final candidate outcomes are loaded only after pre-compensation features,
    # all seven rule memberships, and covariance-based matches have been saved.
    endpoint_plan = calibration.read_json(HERE / "calibration_plan.json")
    calibration.attach_outcomes(root, rows, endpoint_plan)
    results = [summarize(rows, rule, method, plan) for rule in RULES for method in calibration.METHODS]
    restricted = [summarize(rows, rule, method, plan, population)
                  for population in ("direction_joint", "gap4")
                  for rule in RELIABILITY_RULES for method in calibration.METHODS]
    lookup = {row["episode_id"]: row for row in rows}
    matched = []
    for rule, selected_pairs in pairs.items():
        for method in calibration.METHODS:
            differences = [int(lookup[pair["inside"]]["outcomes"][method]["success"])
                           - int(lookup[pair["outside"]]["outcomes"][method]["success"])
                           for pair in selected_pairs]
            matched.append(dict(rule=rule, method=method, pairs=len(selected_pairs),
                                seed_blocks=len({(pair["dataset"],pair["seed"]) for pair in selected_pairs}),
                                difference=float(np.mean(differences)) if differences else None))
    summary = dict(stage="development_exploration_only", hypothesis="gap_reliability",
                   plan=plan, plan_sha256=calibration.sha(plan_path),
                   script_sha256=calibration.sha(__file__), manifest_sha256=calibration.sha(root / "manifest.json"),
                   membership_before_endpoints_sha256=calibration.sha(membership_file),
                   rows=rows, results=results, restricted=restricted, matched=matched)
    calibration.write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render(summary), encoding="utf-8")
    flat = []
    for row in rows:
        item = {key:row[key] for key in ("dataset","seed","request","ratio","supported",
                                        "minimum_scale_ratio","audit_headroom","audit_bacc")}
        item.update({f"rule_{key}":value for key,value in row["rules"].items()})
        for split, description in row["descriptions"].items():
            for metric in ("sp","eo"):
                item.update({f"{split}_{metric}_{key}":description[metric][key]
                             for key in ("gap","bernoulli_scale","absolute_gap_scale_ratio")})
        item.update({f"{method}_success":row["outcomes"][method]["success"] for method in calibration.METHODS})
        flat.append(item)
    with (out / "records.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(f"Gap-reliability development exploration complete: {len(rows)} settings")


if __name__ == "__main__":
    main()
