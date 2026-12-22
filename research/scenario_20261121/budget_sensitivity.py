"""Describe fixed-model utility budgets without changing confirmed memberships."""

import argparse
import csv
from pathlib import Path

import numpy as np

import calibration_diagnostic as calibration


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE.parents[1] / "local_archive/scenario_20261121/budget_sensitivity"
GOALS = ("dual", "EO_only", "SP_only")
CONDITIONS = {2: "local_group_threshold_diagnostic", 4: "reliable_164"}


def classify(outcome, goal, budget, plan):
    changes = [outcome["changes"][control] for control in plan["controls"]]
    tolerance = plan["tolerance"]
    dual_fairness = all(change["sp_gain"] >= -tolerance and change["eo_gain"] >= -tolerance
                        and change["mean_gain"] >= .005 - tolerance for change in changes)
    if goal == "dual":
        fairness = dual_fairness
        opposite_worse = False
    else:
        target, other = ("eo_gain", "sp_gain") if goal == "EO_only" else ("sp_gain", "eo_gain")
        fairness = all(change[target] >= .005 - tolerance for change in changes)
        opposite_worse = any(change[other] < -tolerance for change in changes)
    utility = all(change["bacc_change"] >= -budget - tolerance for change in changes)
    required_budget = max(0., -min(change["bacc_change"] for change in changes))
    if any(change[key] < -tolerance for change in changes for key in ("sp_gain", "eo_gain")):
        reason = "at_least_one_gap_worsened"
    elif any(change["mean_gain"] <= tolerance for change in changes):
        reason = "no_positive_mean_gain_against_both"
    elif not dual_fairness:
        reason = "gain_below_0_5pp"
    else:
        reason = "dual_fairness_target_met"
    return dict(success=bool(fairness and utility), fairness=bool(fairness), utility=bool(utility),
                opposite_worsened=bool(opposite_worse), dual_fairness=bool(dual_fairness),
                required_budget=float(required_budget), dual_fairness_reason=reason)


def load_complete(path, plan):
    if not path.is_file():
        raise FileNotFoundError(f"Final confirmation summary is not present: {path}")
    source = calibration.read_json(path)
    status = source.get("status", {})
    if (source.get("stage") != "independent_confirmation" or not status.get("complete")
            or status.get("observed") != status.get("expected")):
        raise ValueError(f"Refusing an incomplete or non-confirmation summary: {path}")
    # Endpoint rows are accessed only after the independent completion marker.
    rows = source["rows"]
    hypothesis = source["hypothesis_number"]
    if hypothesis not in CONDITIONS:
        raise ValueError("This description supports only the two prelisted confirmation hypotheses")
    condition = CONDITIONS[hypothesis]
    if source.get("condition_id", condition) != condition:
        raise ValueError("Confirmation condition differs from its prelisted identity")
    keys = [(row["dataset"], row["seed"], row["request"], float(row["ratio"])) for row in rows]
    if len(keys) != status["expected"] or len(keys) != len(set(keys)):
        raise ValueError("Final summary roster is incomplete or duplicated")
    for row in rows:
        if not isinstance(row["rules"][condition], bool) or not isinstance(row["supported"], bool):
            raise ValueError("Expected frozen Boolean memberships")
        for method in plan["methods"]:
            outcome = row["outcomes"][method]
            for control in plan["controls"]:
                changes = outcome["changes"][control]
                if not all(np.isfinite(changes[key]) for key in ("sp_gain", "eo_gain", "mean_gain", "bacc_change")):
                    raise ValueError("Missing or nonfinite fixed-model effects")
                if abs(changes["mean_gain"] - (changes["sp_gain"] + changes["eo_gain"]) / 2) > 1e-10:
                    raise ValueError("Stored mean fairness gain does not match its components")
            main = classify(outcome, "dual", plan["main_budget"], plan)
            if main["success"] != outcome["success"]:
                raise ValueError("The original 1pp main endpoint was not reproduced")
    return dict(source=source, rows=rows, condition=condition, hypothesis_number=hypothesis,
                cohort=f"H{hypothesis}_{path.parent.name}", source_path=str(path), source_sha256=calibration.sha(path))


def breakdown(rows, method, goal, budget, plan):
    evaluated = [classify(row["outcomes"][method], goal, budget, plan) for row in rows]
    fairness_costs = [value["required_budget"] for value in evaluated if value["fairness"]]
    reasons = ("at_least_one_gap_worsened", "no_positive_mean_gain_against_both",
               "gain_below_0_5pp", "dual_fairness_target_met")
    return dict(n=len(rows), seed_blocks=len({row["seed"] for row in rows}),
                joint=sum(value["success"] for value in evaluated),
                fairness=sum(value["fairness"] for value in evaluated),
                utility=sum(value["utility"] for value in evaluated),
                fair_but_over_budget=sum(value["fairness"] and not value["utility"] for value in evaluated),
                fairness_not_met=sum(not value["fairness"] for value in evaluated),
                no_fairness_but_utility_ok=sum(not value["fairness"] and value["utility"] for value in evaluated),
                neither=sum(not value["fairness"] and not value["utility"] for value in evaluated),
                joint_with_opposite_gap_worsened=sum(value["success"] and value["opposite_worsened"] for value in evaluated),
                dual_fairness_reasons={reason:sum(value["dual_fairness_reason"] == reason for value in evaluated)
                                       for reason in reasons},
                fairness_required_budget_quantiles=(dict(zip(("min", "median", "p90", "max"),
                                                            np.quantile(fairness_costs, [0., .5, .9, 1.]).tolist()))
                                                    if fairness_costs else None))


def summarize(cohort, method, goal, budget, plan):
    original = cohort["rows"]
    rows = [dict(row, outcomes={method:classify(row["outcomes"][method], goal, budget, plan)})
            for row in original]
    result = calibration.summarize_rule(rows, cohort["condition"], method, plan,
                                         plan["analysis"]["bootstrap_repeats"])
    result.update(cohort=cohort["cohort"], hypothesis_number=cohort["hypothesis_number"],
                  condition_id=cohort["condition"], goal=goal, budget=budget, budget_pp=100*budget)
    for graph in result["graphs"]:
        group = [row for row in original if row["dataset"] == graph["dataset"]]
        inside = [row for row in group if row["supported"] and row["rules"][cohort["condition"]]]
        outside = [row for row in group if row["supported"] and not row["rules"][cohort["condition"]]]
        unsupported = [row for row in group if not row["supported"]]
        graph["all_settings"] = breakdown(group, method, goal, budget, plan)
        graph["inside_breakdown"] = breakdown(inside, method, goal, budget, plan)
        graph["outside_breakdown"] = breakdown(outside, method, goal, budget, plan)
        graph["unsupported"] = breakdown(unsupported, method, goal, budget, plan)
    return result


def format_counts(numerator, denominator):
    return f"{numerator}/{denominator}"


def render(summary):
    results = summary["results"]
    dual = [result for result in results if result["goal"] == "dual"]
    lines = ["# 固定候选模型的效用预算敏感性", "",
             "本报告仅描述已完成的独立确认结果。保持原模型、VAL选择的公平权重和前置规则成员不变，"
             "同时报告0、0.5、1、2、3、5个百分点的BAcc损失预算。",
             "1个百分点是原研究主分析的检查线，不是用户必须采用的业务标准。这里复核其原结果，"
             "其余预算均为后续描述，不用于重新挑选成功场景或改写主结论。",
             "相对U和StableCE都要满足预算。双公平条件保持SP及EOpp都不恶化，平均差距至少缩小0.5个百分点。",
             "宽预算下没有重新调参，因此这些结果也不代表相应预算的最优可达性能。"
             "不同确认假说分别汇总，没有将不同诊断的条件内外混成一个场景。", "",
             "## 不考虑效用预算时的双公平结果", "",
             "| 确认批次 | 图 | 方法 | 总数 | 双公平达标 | 至少一项差距恶化 | 未获得正平均改善 | 正改善但不足0.5pp |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for result in dual:
        if result["budget"] != summary["plan"]["main_budget"]:
            continue
        for graph in result["graphs"]:
            counts = graph["all_settings"]
            reasons = counts["dual_fairness_reasons"]
            lines.append(f"| {result['cohort']} | {graph['dataset']} | {result['method']} | {counts['n']} | "
                         f"{counts['fairness']} | {reasons['at_least_one_gap_worsened']} | "
                         f"{reasons['no_positive_mean_gain_against_both']} | {reasons['gain_below_0_5pp']} |")
    lines += ["", "## 每项预列预算的双公平与效用联合结果", "",
              "公平已满足但超过预算，与公平目标没有满足分别计数。", "",
              "| 批次 | 图 | 方法 | BAcc预算pp | 联合达标 | 公平已满足但效用超预算 | 未满足双公平目标 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for result in dual:
        for graph in result["graphs"]:
            counts = graph["all_settings"]
            lines.append(f"| {result['cohort']} | {graph['dataset']} | {result['method']} | {result['budget_pp']:g} | "
                         f"{format_counts(counts['joint'],counts['n'])} | {counts['fair_but_over_budget']} | "
                         f"{counts['fairness_not_met']} |")
    lines += ["", "## 冻结条件内外的双公平联合达标", "",
              "| 批次 | 图 | 方法 | BAcc预算pp | 条件内 | 条件外 | 达标率差pp | 两侧支持充分 |",
              "|---|---|---|---:|---:|---:|---:|---|"]
    for result in dual:
        for graph in result["graphs"]:
            a, b = graph["inside_breakdown"], graph["outside_breakdown"]
            lines.append(f"| {result['cohort']} | {graph['dataset']} | {result['method']} | {result['budget_pp']:g} | "
                         f"{format_counts(a['joint'],a['n'])} | {format_counts(b['joint'],b['n'])} | "
                         f"{calibration.value_text(graph['enrichment'],100)} | {'是' if graph['informative'] else '不足'} |")
    lines += ["", "## 图等权的条件内外差异", "",
              "仅在每图两侧各至少4个设置、各至少2个原模型种子时汇总，"
              "区间按原模型种子整块保留请求依赖，数值单位为百分点。", "",
              "| 批次 | 方法 | BAcc预算pp | 可比较图数 | 率差pp | 95%种子分块区间pp |",
              "|---|---|---:|---:|---:|---|"]
    for result in dual:
        pooled = result["graph_equal"]
        interval = [round(100*x,3) for x in pooled["ci95"]] if pooled["ci95"] else None
        lines.append(f"| {result['cohort']} | {result['method']} | {result['budget_pp']:g} | {pooled['graphs']} | "
                     f"{calibration.value_text(pooled['enrichment'],100)} | {interval} |")
    lines += ["", "## 单指标目标的描述", "",
              "以下EO-only或SP-only分别要求该项相对两个对照至少改善0.5个百分点，另一项不受约束。"
              "它们不属于双公平达标，另一项差距恶化的次数也列出。", "",
              "| 批次 | 图 | 方法 | BAcc预算pp | EO-only联合达标 | 其中SP恶化 | SP-only联合达标 | 其中EOpp恶化 |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    lookup = {(result["cohort"], result["method"], result["budget"], result["goal"]):result for result in results}
    for result in dual:
        eo = lookup[(result["cohort"],result["method"],result["budget"],"EO_only")]
        sp = lookup[(result["cohort"],result["method"],result["budget"],"SP_only")]
        for a, b in zip(eo["graphs"],sp["graphs"]):
            ca, cb = a["all_settings"], b["all_settings"]
            lines.append(f"| {result['cohort']} | {a['dataset']} | {result['method']} | {result['budget_pp']:g} | "
                         f"{format_counts(ca['joint'],ca['n'])} | {ca['joint_with_opposite_gap_worsened']} | "
                         f"{format_counts(cb['joint'],cb['n'])} | {cb['joint_with_opposite_gap_worsened']} |")
    lines += ["", "没有满足双公平目标的设置，不能仅靠放宽效用预算变成双公平达标。"
              "相反，公平目标已满足但超过1pp的设置可能在其他预定业务预算下可接受。"
              "这些描述不改变原始1pp主分析，不据表现最好的预算重新宣布场景成立。", ""]
    return "\n".join(lines)


def write_tables(output, results):
    flat = []
    for result in results:
        for graph in result["graphs"]:
            for side, key in (("all","all_settings"),("inside","inside_breakdown"),
                              ("outside","outside_breakdown"),("unsupported","unsupported")):
                counts = graph[key]
                row = {key:result[key] for key in ("cohort","condition_id","goal","method","budget","budget_pp")}
                row.update(dataset=graph["dataset"], side=side)
                row.update({key:counts[key] for key in ("n","seed_blocks","joint","fairness","utility",
                                                       "fair_but_over_budget","fairness_not_met",
                                                       "joint_with_opposite_gap_worsened")})
                flat.append(row)
    with (output / "budget_counts.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    plan_path = DEFAULT_OUTPUT / "plan.json"
    plan = calibration.read_json(plan_path)
    paths = [path.resolve() for path in args.inputs]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate input summary")
    cohorts = [load_complete(path,plan) for path in paths]
    if len({cohort["hypothesis_number"] for cohort in cohorts}) != len(cohorts):
        raise ValueError("Use at most one complete confirmation per prelisted hypothesis")
    results = [summarize(cohort,method,goal,budget,plan) for cohort in cohorts
               for goal in GOALS for budget in plan["budgets"] for method in plan["methods"]]
    # The same candidates should pass monotonically as the allowed utility loss
    # increases. This catches sign errors without modifying any original result.
    for cohort in cohorts:
        for method in plan["methods"]:
            for goal in GOALS:
                selected = [r for r in results if r["cohort"] == cohort["cohort"]
                            and r["method"] == method and r["goal"] == goal]
                for graph_index in range(len(selected[0]["graphs"])):
                    counts = [r["graphs"][graph_index]["all_settings"]["joint"] for r in selected]
                    if counts != sorted(counts):
                        raise ValueError("Joint success decreased as the utility budget increased")
    summary = dict(stage="post_confirmation_descriptive_sensitivity",plan=plan,
                   plan_sha256=calibration.sha(plan_path), script_sha256=calibration.sha(__file__),
                   original_main_endpoint_unchanged=True,
                   inputs=[{key:cohort[key] for key in ("cohort","hypothesis_number","condition", "source_path","source_sha256")}
                           for cohort in cohorts], results=results)
    output.mkdir(parents=True,exist_ok=True)
    calibration.write_json(output / "summary.json",summary)
    (output / "report.md").write_text(render(summary),encoding="utf-8")
    write_tables(output,results)
    print(f"Budget sensitivity complete: {len(cohorts)} complete confirmation cohort(s); all 1pp main endpoints reproduced")


if __name__ == "__main__":
    main()
