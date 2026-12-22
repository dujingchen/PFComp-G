"""Evaluate the frozen second hypothesis on the prespecified new graph panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import calibration_diagnostic as calibration

RULE = "local_group_threshold_diagnostic"


def canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_freeze(path):
    frozen = calibration.read_json(path)
    if not (frozen.get("frozen") and frozen.get("hypothesis_number") == 2
            and frozen.get("condition_id") == RULE):
        raise ValueError("Expected the frozen single second hypothesis")
    if canonical_sha(frozen["plan"]) != frozen["plan_canonical_sha256"]:
        raise ValueError("Embedded diagnostic plan differs from the frozen hash")
    for filename, digest in frozen["code_sha256"].items():
        if calibration.sha(filename) != digest:
            raise ValueError(f"Frozen code changed: {filename}")
    roster = frozen["confirmation_roster"]
    expected = {(graph, int(seed), request, float(ratio))
                for graph in roster["datasets"] for seed in roster["seeds"]
                for request in roster["requests"] for ratio in roster["ratios"]}
    if len(expected) != roster["expected_episodes"]:
        raise ValueError("Confirmation roster count differs")
    return frozen, expected


def load_membership(root, expected, plan):
    rows = []
    seen = set()
    for path in sorted((root / "models").glob("*/seed_*/*/predictions.npz")):
        graph, seed_folder, request_folder, _ = path.relative_to(root / "models").parts
        request, ratio = request_folder.rsplit("_", 1)
        seed = int(seed_folder.removeprefix("seed_"))
        key = graph, seed, request, float(ratio)
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicated snapshot: {key}")
        seen.add(key)
        with np.load(path) as saved:
            membership = calibration.diagnose(saved["U"], saved["y"], saved["s"],
                                               saved["train"], saved["audit"], plan)
        before_file = path.parent / "calibration_before_compensation.json"
        if not before_file.is_file() or calibration.read_json(before_file) != membership:
            raise ValueError(f"Pre-compensation diagnostic does not match at {key}")
        rows.append(dict(dataset=graph, seed=seed, request=request, ratio=float(ratio),
                         episode_id=f"{graph}/{seed}/{request}/{float(ratio):g}",
                         snapshot_sha256=calibration.sha(path),
                         precompensation_sha256=calibration.sha(before_file), **membership))
    return rows, dict(expected=len(expected), observed=len(seen), complete=seen == expected,
                      missing=[list(key) for key in sorted(expected - seen)])


def matched_diagnostic(rows, method):
    """Pair on prespecified covariates, without using endpoint values to match."""
    used = set()
    pairs = []
    for inside in rows:
        if not inside["supported"] or not inside["rules"][RULE]:
            continue
        choices = []
        for outside in rows:
            if (outside["episode_id"] in used or not outside["supported"] or outside["rules"][RULE]
                    or (inside["dataset"], inside["seed"], inside["ratio"])
                    != (outside["dataset"], outside["seed"], outside["ratio"])):
                continue
            gap = abs(inside["audit_headroom"] - outside["audit_headroom"])
            bacc = abs(inside["u_baselines"]["audit"]["bacc"] - outside["u_baselines"]["audit"]["bacc"])
            if gap <= .02 and bacc <= .02:
                choices.append((gap + bacc, outside["episode_id"], outside))
        if choices:
            outside = min(choices, key=lambda item: item[:2])[2]
            used.add(outside["episode_id"])
            pairs.append(dict(dataset=inside["dataset"], seed=inside["seed"],
                              inside=inside["episode_id"], outside=outside["episode_id"],
                              difference=int(inside["outcomes"][method]["success"])
                              - int(outside["outcomes"][method]["success"])))
    return dict(pairs=pairs, count=len(pairs),
                success_difference=float(np.mean([pair["difference"] for pair in pairs])) if pairs else None)


def render(summary):
    lines = ["# 补偿前群体打分诊断的独立确认", "",
             "诊断规则在新图测试结果生成前冻结。每个U仅用保留TRAIN选择一对群体阈值，原样用于AUDIT。",
             "阈值仅用于离线诊断，PFComp-G继续以原目标进行参数更新，推断无需额外输入真实群体身份。",
             "每个设置的诊断另在补偿训练前保存，确认分析重新核对后才读取最终测试终点。", "",
             f"已完成 {summary['status']['observed']}/{summary['status']['expected']} 个预列设置。",
             "Rice与MIT来自同一Facebook100来源。不同请求共享原模型，区间按原模型种子成块并按图等权。", "",
             "| 图 | 样本支持 | TRAIN可修正 | AUDIT通过 |",
             "|---|---:|---:|---:|"]
    rows = summary["rows"]
    for graph in sorted({row["dataset"] for row in rows}):
        group = [row for row in rows if row["dataset"] == graph]
        lines.append(f"| {graph} | {sum(r['supported'] for r in group)}/{len(group)} | "
                     f"{sum(r['selected'] is not None for r in group)} | {sum(r['rules'][RULE] for r in group)} |")
    lines += ["", "| 方法 | 图 | 诊断通过后达标 | 诊断未通过达标 | 达标率差pp | 图内支持充分 |",
              "|---|---|---:|---:|---:|---|"]
    for result in summary["rule_results"]:
        if result["rule"] != RULE:
            continue
        for graph in result["graphs"]:
            a, b = graph["inside"], graph["outside"]
            lines.append(f"| {result['method']} | {graph['dataset']} | {a['success']}/{a['n']} | "
                         f"{b['success']}/{b['n']} | {calibration.value_text(graph['enrichment'],100)} | "
                         f"{'是' if graph['informative'] else '不足'} |")
    lines += ["", "图等权的达标率差及95%种子分块区间如下。", ""]
    for result in summary["rule_results"]:
        if result["rule"] == RULE:
            pooled = result["graph_equal"]
            interval = ([round(value * 100, 2) for value in pooled["ci95"]]
                        if pooled["ci95"] is not None else "无法估计")
            lines.append(f"- {result['method']}，可比较图数{pooled['graphs']}，率差"
                         f"{calibration.value_text(pooled['enrichment'],100)}个百分点，区间{interval}个百分点。")
    lines += ["", "通过诊断仅表示在审查数据上存在低代价校正空间。是否可作为PFComp-G的使用条件，"
              "需结合独立终点、条件内外差异及简化方法的结果判断。", "",
              "AUC及初始差距限定对照、匹配诊断和全部阈值记录保存在summary.json。",
              "零覆盖表示无法评价这一条件，不能当作零成功率。各图均无达标时，无法计算发现达标设置的召回率。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    frozen, expected = validate_freeze(args.freeze)
    root, output = args.input.resolve(), args.output.resolve()
    manifest = calibration.read_json(root / "manifest.json")
    if manifest["stage"] != "confirm" or manifest.get("preparation_only"):
        raise ValueError("Expected compensation confirmation output")
    roster = frozen["confirmation_roster"]
    if set(manifest["datasets"]) != set(roster["datasets"]) or manifest["seeds"] != roster["seeds"]:
        raise ValueError("Run manifest differs from the frozen roster")
    if manifest["source_sha256"].get(str(args.freeze.resolve())) != calibration.sha(args.freeze):
        raise ValueError("Run manifest references a different frozen rule")
    plan = frozen["plan"]
    rows, status = load_membership(root, expected, plan)
    output.mkdir(parents=True, exist_ok=True)
    membership_file = output / "membership_before_endpoints.json"
    calibration.write_json(membership_file, dict(freeze_sha256=calibration.sha(args.freeze), status=status, rows=rows))
    if not status["complete"]:
        raise RuntimeError(f"Confirmation incomplete: {status['observed']}/{status['expected']}")
    calibration.attach_outcomes(root, rows, plan)
    repeats = plan["analysis"]["bootstrap_repeats"]
    results = [calibration.summarize_rule(rows, rule, method, plan, repeats)
               for rule in calibration.RULES for method in calibration.METHODS]
    restricted = [calibration.summarize_rule(rows, RULE, method, plan, repeats, True)
                  for method in calibration.METHODS]
    summary = dict(hypothesis_number=2, stage="independent_confirmation", status=status,
                   freeze_sha256=calibration.sha(args.freeze), source_manifest_sha256=calibration.sha(root / "manifest.json"),
                   membership_before_endpoints_sha256=calibration.sha(membership_file), rows=rows,
                   rule_results=results, restricted_results=restricted,
                   matched={method: matched_diagnostic(rows, method) for method in calibration.METHODS})
    calibration.write_json(output / "summary.json", summary)
    calibration.save_csv(output / "records.csv", rows)
    (output / "report.md").write_text(render(summary), encoding="utf-8")
    print(f"Independent confirmation complete: {status['observed']}/{status['expected']}")


if __name__ == "__main__":
    main()
