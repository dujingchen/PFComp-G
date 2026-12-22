"""Confirm the frozen reliable_164 rule on its separately prespecified panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import calibration_diagnostic as calibration
import gap_reliability as gap


RULE = "reliable_164"
BASELINES = ("gap4", "train_audit_metric_signs", "same_current_harmed_group", "direction_joint")
CONTINUOUS = ("sp_gain", "eo_gain", "mean_gain", "bacc_change")
ENDPOINT_PLAN = {"joint_diagnostic_target_relative_to_U": {"maximum_bacc_loss": .01, "tolerance": 1e-12}}


def canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_freeze(path):
    frozen = calibration.read_json(path)
    if not (frozen.get("frozen") and frozen.get("hypothesis_number") == 4
            and frozen.get("condition_id") == RULE and frozen.get("selected_rule_id") == RULE):
        raise ValueError("Expected a frozen reliable_164 confirmation")
    if canonical_sha(frozen["plan"]) != frozen["plan_canonical_sha256"]:
        raise ValueError("Embedded gap plan differs from its frozen hash")
    for filename, digest in frozen["code_sha256"].items():
        if calibration.sha(filename) != digest:
            raise ValueError(f"Frozen code differs: {filename}")
    roster = frozen["confirmation_roster"]
    for key in ("datasets", "seeds", "requests", "ratios"):
        if len(roster[key]) != len(set(roster[key])):
            raise ValueError(f"Duplicate entries in confirmation roster {key}")
    expected = {(graph, int(seed), request, float(ratio))
                for graph in roster["datasets"] for seed in roster["seeds"]
                for request in roster["requests"] for ratio in roster["ratios"]}
    if len(expected) != roster["expected_episodes"]:
        raise ValueError("Confirmation roster size differs")
    return frozen, expected


def validate_manifest(manifest, frozen, freeze_path):
    if manifest.get("stage") != "confirm" or manifest.get("preparation_only"):
        raise ValueError("Expected completed compensation-confirmation output")
    roster = frozen["confirmation_roster"]
    if set(manifest["datasets"]) != set(roster["datasets"]) or set(manifest["seeds"]) != set(roster["seeds"]):
        raise ValueError("Run manifest does not match the frozen graph/seed roster")
    actual_freeze_sha = calibration.sha(freeze_path)
    declarations = []
    if manifest.get("freeze_sha256"):
        declarations.append(manifest["freeze_sha256"])
    for filename, digest in manifest.get("source_sha256", {}).items():
        if Path(filename).resolve() == freeze_path.resolve():
            declarations.append(digest)
    if not declarations or any(digest != actual_freeze_sha for digest in declarations):
        raise ValueError("Run manifest is not bound to this frozen confirmation")


def load_membership(root, expected, plan):
    rows, seen, half_assignments = [], set(), {}
    for path in sorted((root / "models").glob("*/seed_*/*/predictions.npz")):
        graph, seed_folder, request_folder, _ = path.relative_to(root / "models").parts
        request, ratio = request_folder.rsplit("_", 1)
        seed, ratio = int(seed_folder.removeprefix("seed_")), float(ratio)
        key = graph, seed, request, ratio
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicated confirmation snapshot {key}")
        seen.add(key)
        with np.load(path) as saved:
            features = gap.member_features(saved, seed, plan)
        before_file = path.parent / "reliability_before_compensation.json"
        if not before_file.is_file() or calibration.read_json(before_file) != features:
            raise ValueError(f"Pre-compensation reliability record does not match at {key}")
        parent = graph, seed
        fingerprints = features["audit_half_original_id_sha256"]
        if parent in half_assignments and half_assignments[parent] != fingerprints:
            raise ValueError("Audit half assignment changed across requests sharing an original model")
        half_assignments[parent] = fingerprints
        rows.append(dict(dataset=graph, seed=seed, request=request, ratio=ratio,
                         episode_id=f"{graph}/{seed}/{request}/{ratio:g}",
                         snapshot_sha256=calibration.sha(path),
                         precompensation_sha256=calibration.sha(before_file), **features))
    return rows, dict(expected=len(expected), observed=len(seen), complete=seen == expected,
                      missing=[list(key) for key in sorted(expected - seen)])


def continuous_summary(rows, method, control, plan):
    """Describe one fixed-graph/condition group, retaining parent-seed blocks."""
    if not rows:
        return dict(n=0, seed_blocks=0, means={key: None for key in CONTINUOUS},
                    ci95={key: None for key in CONTINUOUS}, valid_draws=0)
    seeds = sorted({row["seed"] for row in rows})
    blocks = [[row for row in rows if row["seed"] == seed] for seed in seeds]
    counts = np.asarray([len(block) for block in blocks])
    sums = np.asarray([[sum(row["outcomes"][method]["changes"][control][key] for row in block)
                        for key in CONTINUOUS] for block in blocks])
    means = sums.sum(axis=0) / counts.sum()
    settings = plan["statistics"]
    rng = np.random.default_rng(settings["bootstrap_seed"])
    samples = rng.integers(0, len(blocks), size=(settings["bootstrap_repeats"], len(blocks)))
    draws = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)[:, None]
    intervals = (np.quantile(draws, [.025, .975], axis=0).T.tolist() if len(blocks) >= 2
                 else [None] * len(CONTINUOUS))
    return dict(n=len(rows), seed_blocks=len(seeds),
                means={key: float(value) for key, value in zip(CONTINUOUS, means)},
                ci95=dict(zip(CONTINUOUS, intervals)), valid_draws=len(draws))


def evaluate_matches(rows, pairs, method):
    lookup = {row["episode_id"]: row for row in rows}
    result = []
    for graph in sorted({row["dataset"] for row in rows}):
        selected = [pair for pair in pairs if pair["dataset"] == graph]
        differences = [int(lookup[pair["inside"]]["outcomes"][method]["success"])
                       - int(lookup[pair["outside"]]["outcomes"][method]["success"])
                       for pair in selected]
        result.append(dict(dataset=graph, method=method, pairs=len(selected),
                           seed_blocks=len({pair["seed"] for pair in selected}),
                           success_difference=float(np.mean(differences)) if differences else None))
    return result


def rate_text(counts):
    return f"{counts['success']}/{counts['n']}"


def render(summary):
    rows = summary["rows"]
    lines = ["# 群体差距可靠性条件的独立确认", "",
             "本次只确认预先冻结的1.64倍规则，没有依据新图结果改为2倍或另选有利切分。",
             "沿用开发计划中的特征公式，新图、种子及删除请求名单由本次独立冻结文件限定。",
             "TRAIN与AUDIT四个(S,Y)单元各至少40个样本，SP与EOpp的带符号差距在两split方向一致，"
             "且四个差距各自至少为对应Bernoulli尺度的1.64倍。",
             "该尺度忽略图节点相关性，只是启发式，不能解释为图上有效的显著性检验。",
             "每个设置的分组在任何补偿训练前保存，分析器重算核对后才读取最终TEST终点。", "",
             f"已完成{summary['status']['observed']}/{summary['status']['expected']}个预列设置。",
             "两个校园图来自同一Facebook100来源。多个删除请求共享原模型，区间按原模型种子分块，"
             "图等权汇总只包括两侧支持充分的图。", "",
             "## 前置方向及信号支持", "",
             "| 图 | 样本支持 | 两split方向及受损组一致 | 初始平均差距至少4pp | R4通过 |",
             "|---|---:|---:|---:|---:|"]
    for graph in sorted({row["dataset"] for row in rows}):
        selected = [row for row in rows if row["dataset"] == graph]
        lines.append(f"| {graph} | {sum(r['supported'] for r in selected)}/{len(selected)} | "
                     f"{sum(r['rules']['direction_joint'] for r in selected)} | "
                     f"{sum(r['rules']['gap4'] for r in selected)} | {sum(r['rules'][RULE] for r in selected)} |")
    lines += ["", "| 图 | split | 指标 | 差距绝对值中位数pp | 启发式尺度中位数pp | 倍数中位数 | 倍数可估计 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for graph in sorted({row["dataset"] for row in rows}):
        selected = [row for row in rows if row["dataset"] == graph]
        for split in ("train", "audit"):
            for metric in ("sp", "eo"):
                values = [row["descriptions"][split][metric] for row in selected]
                ratios = [value["absolute_gap_scale_ratio"] for value in values
                          if value["absolute_gap_scale_ratio"] is not None]
                ratio = float(np.median(ratios)) if ratios else None
                gap_median = float(np.median([abs(value["gap"]) for value in values]))
                scale = float(np.median([value["bernoulli_scale"] for value in values]))
                lines.append(f"| {graph} | {split} | {metric} | {gap_median*100:.2f} | {scale*100:.2f} | "
                             f"{calibration.value_text(ratio)} | {len(ratios)}/{len(values)} |")
    lines += ["", "## 独立TEST联合达标", "",
              "Full与Simple仅在VAL独立选择公平权重。联合达标要求相对U及同预算StableCE，"
              "SP和EOpp都不变差，平均差距至少缩小0.5个百分点，BAcc最多下降1个百分点。", "",
              "| 规则 | 方法 | 图 | 条件内达标 | 条件外达标 | 率差pp | 两侧支持充分 |",
              "|---|---|---|---:|---:|---:|---|"]
    for result in summary["rule_results"]:
        for graph in result["graphs"]:
            lines.append(f"| {result['rule']} | {result['method']} | {graph['dataset']} | "
                         f"{rate_text(graph['inside'])} | {rate_text(graph['outside'])} | "
                         f"{calibration.value_text(graph['enrichment'],100)} | {'是' if graph['informative'] else '不足'} |")
    lines += ["", "R4图等权的达标率差及95%种子分块区间如下，单位均为百分点。", ""]
    for result in summary["rule_results"]:
        if result["rule"] == RULE:
            pooled = result["graph_equal"]
            interval = [round(100*value, 3) for value in pooled["ci95"]] if pooled["ci95"] else None
            lines.append(f"- {result['method']}，可比较图数{pooled['graphs']}，率差"
                         f"{calibration.value_text(pooled['enrichment'],100)}，区间{interval}。")
    lines += ["", "## 相对方向基线与4pp差距基线的增量", "",
              "| 限定人群 | 方法 | 图 | R4内达标 | R4外达标 | 率差pp | 支持充分 |",
              "|---|---|---|---:|---:|---:|---|"]
    for result in summary["restricted_results"]:
        for graph in result["graphs"]:
            lines.append(f"| {result['population']} | {result['method']} | {graph['dataset']} | "
                         f"{rate_text(graph['inside'])} | {rate_text(graph['outside'])} | "
                         f"{calibration.value_text(graph['enrichment'],100)} | {'是' if graph['informative'] else '不足'} |")
    lines += ["", "## 条件内外的连续收益", "",
              "下列为相对指定对照的配对均值，单位百分点，正公平收益表示差距缩小。", "",
              "| 图 | R4通过 | 方法 | 对照 | 设置数 | SP收益 | EOpp收益 | 平均公平收益 | BAcc变化 |",
              "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for result in summary["continuous"]:
        estimates = result["effects"]["means"]
        entries = [calibration.value_text(estimates[key],100) for key in CONTINUOUS]
        lines.append(f"| {result['dataset']} | {'是' if result['inside'] else '否'} | {result['method']} | "
                     f"{result['control']} | {result['effects']['n']} | {' | '.join(entries)} |")
    lines += ["", "## 同原模型条件匹配", "",
              "仅在方向一致的设置内，按同图、同种子、同删除比例配对，审查初始平均差距和BAcc各相差不超过2pp。"
              "配对仅使用前置协变量，并在读取端点前保存。", "",
              "| 图 | 方法 | 配对数 | 原模型种子块 | 达标率差pp |",
              "|---|---|---:|---:|---:|"]
    for result in summary["matched"]:
        lines.append(f"| {result['dataset']} | {result['method']} | {result['pairs']} | {result['seed_blocks']} | "
                     f"{calibration.value_text(result['success_difference'],100)} |")
    lines += ["", "匹配很少、条件两侧不足或只有一图可比较时，不能据此确认稳定的适用条件。"
              "完整的连续收益种子分块区间和逐请求方向、尺度、权重记录保存在summary.json。",
              "若Full与Simple类似，该条件至多支持保留数据公平微调，不能由此推出稳定项具有独有收益。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    root, output, freeze_path = args.input.resolve(), args.output.resolve(), args.freeze.resolve()
    frozen, expected = validate_freeze(freeze_path)
    manifest = calibration.read_json(root / "manifest.json")
    validate_manifest(manifest, frozen, freeze_path)
    rows, status = load_membership(root, expected, frozen["plan"])
    pairs = gap.match_covariates(rows, RULE)
    output.mkdir(parents=True, exist_ok=True)
    membership_file = output / "membership_before_endpoints.json"
    calibration.write_json(membership_file, dict(freeze_sha256=calibration.sha(freeze_path),
                                                source_manifest_sha256=calibration.sha(root / "manifest.json"),
                                                status=status, rows=rows, matched_pairs=pairs))
    if not status["complete"]:
        raise RuntimeError(f"Confirmation incomplete: {status['observed']}/{status['expected']}")
    # The final selected models are evaluated only after membership, covariance
    # matches, and the complete frozen roster have been independently checked.
    calibration.attach_outcomes(root, rows, ENDPOINT_PLAN)
    plan = frozen["plan"]
    results = [gap.summarize(rows, rule, method, plan)
               for rule in (*BASELINES, RULE) for method in calibration.METHODS]
    restricted = [gap.summarize(rows, RULE, method, plan, population)
                  for population in ("direction_joint", "gap4") for method in calibration.METHODS]
    continuous = []
    for graph in sorted({row["dataset"] for row in rows}):
        for inside in (True, False):
            selected = [row for row in rows if row["dataset"] == graph and row["supported"]
                        and row["rules"][RULE] == inside]
            for method in calibration.METHODS:
                for control in ("U", "StableCE"):
                    continuous.append(dict(dataset=graph, inside=inside, method=method, control=control,
                                           effects=continuous_summary(selected, method, control, plan)))
    summary = dict(stage="independent_confirmation", hypothesis_number=4, condition_id=RULE,
                   freeze_sha256=calibration.sha(freeze_path), source_manifest_sha256=calibration.sha(root / "manifest.json"),
                   membership_before_endpoints_sha256=calibration.sha(membership_file), status=status, rows=rows,
                   rule_results=results, restricted_results=restricted, continuous=continuous,
                   matched=[row for method in calibration.METHODS for row in evaluate_matches(rows, pairs, method)])
    calibration.write_json(output / "summary.json", summary)
    (output / "report.md").write_text(render(summary), encoding="utf-8")
    print(f"Frozen R4 independent confirmation complete: {status['observed']}/{status['expected']}")


if __name__ == "__main__":
    main()
