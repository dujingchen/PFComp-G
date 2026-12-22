"""Explore the unchanged R4 AND R2 conditions on the 72 development episodes.

This is a newly appended hypothesis, not a prospective claim about either
confirmation cohort. No compensation training or manuscript changes occur.
"""

import hashlib
import json
from pathlib import Path

import calibration_diagnostic as calibration
import gap_reliability as gap


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "local_archive/scenario_20261121/develop_v1"
OUTPUT = ROOT / "local_archive/scenario_20261121/joint_condition"
R4_PLAN = ROOT / "local_archive/scenario_20261121/gap_reliability/plan.json"
R2_PLAN = HERE / "calibration_plan.json"
R4 = "reliable_164"
R2 = "local_group_threshold_diagnostic"
JOINT = "reliable_164_AND_local_group_threshold_diagnostic"


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def write(path, value):
    calibration.write_json(path, value)


def render(summary):
    lines = ["# 稳定差距与低代价校正空间的组合开发分析", "",
             "本分析是新追加的探索性假说，只读既有72个开发设置。R4与R2的原算法、样本要求和阈值完全不变。",
             "组合条件为 reliable_164 且 local_group_threshold_diagnostic。前者检查当前U的群体差距是否方向一致且超过固定噪声尺度，后者检查TRAIN学得的小幅群体阈值调整能否原样迁移到AUDIT并保持效用。",
             "没有读取当前COMPAS/Twitch补充批次的预测、终点或日志。组合不是该批次原始冻结方案，不能把该批次结果称为本组合的事前确认。",
             "两原方案哈希与全部TRAIN/AUDIT成员已先保存到membership_before_development_endpoints.json，再附加既有开发端点。开发端点此前已被其他探索分析使用，该顺序不构成全新的预注册。", "",
             "达标仍需相对U和StableCE，两项硬公平差距各不恶化、平均差距至少改善0.5个百分点，且BAcc下降不超过1个百分点。Full和Simple沿用既有独立VAL选权重。", "",
             "## 组合条件内外", "",
             "| 方法 | 图 | 组合内达标 | 组合外达标 | 达标率差pp | 图内比较支持充分 |",
             "|---|---|---:|---:|---:|---|"]
    for result in summary["joint_results"]:
        for row in result["graphs"]:
            inside, outside = row["inside"], row["outside"]
            lines.append(f"| {result['method']} | {row['dataset']} | {inside['success']}/{inside['n']} | "
                         f"{outside['success']}/{outside['n']} | {calibration.value_text(row['enrichment'],100)} | "
                         f"{'是' if row['informative'] else '不足'} |")
    lines += ["", "## 已满足R4时，R2是否提供增量", "",
              "以下只在R4阳性设置中比较R2阳性与阴性，不把其他R4阴性设置当作对照。", "",
              "| 方法 | 图 | R4内且R2阳性达标 | R4内但R2阴性达标 | 增量率差pp | 图内比较支持充分 |",
              "|---|---|---:|---:|---:|---|"]
    for result in summary["r2_within_r4_results"]:
        for row in result["graphs"]:
            inside, outside = row["inside"], row["outside"]
            lines.append(f"| {result['method']} | {row['dataset']} | {inside['success']}/{inside['n']} | "
                         f"{outside['success']}/{outside['n']} | {calibration.value_text(row['enrichment'],100)} | "
                         f"{'是' if row['informative'] else '不足'} |")
    lines += ["", "## 四种组合均保留", "",
              "| 图 | R4 | R2 | 设置数 | 父模型种子数 | Full达标 | Simple达标 | Full独有达标 | Simple独有达标 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["four_cells"]:
        n = row["n"]
        lines.append(f"| {row['dataset']} | {row['R4']} | {row['R2']} | {n} | {row['seeds']} | "
                     f"{row['Full']['success']}/{n} | {row['Simple']['success']}/{n} | "
                     f"{row['full_only']} | {row['simple_only']} |")
    lines += ["", "## 图等权汇总", "",
              "每侧至少4设置、覆盖至少2个原模型种子才纳入汇总。沿用R4的2000次种子分块重采样和原随机种子，不将同一父模型的8个请求当作独立样本。", ""]
    for label, key in (("组合内外", "joint_results"), ("R4内R2增量", "r2_within_r4_results")):
        for result in summary[key]:
            pooled = result["graph_equal"]
            ci = ([round(v*100,2) for v in pooled["ci95"]] if pooled["ci95"] is not None else None)
            lines.append(f"- {label}，{result['method']}，有效图{pooled['graphs']}，率差"
                         f"{calibration.value_text(pooled['enrichment'],100)}个百分点，描述性95%区间{ci}。")
    lines += ["", "仅3个开发父模型种子/图，区间不代表跨未知图的保证。组合若没有图内增量、只覆盖单图、或Simple同样受益，须据实保留这些限制。",
              "任何有利信号均需在冻结组合后另留独立新种子验证。本文件不改变两个原方案、任何确认方案、补偿算法或论文。", ""]
    return "\n".join(lines)


def main():
    # Every permitted input is explicitly rooted in develop_v1. Neither a path
    # option nor an endpoint-derived cutoff can redirect this analysis.
    r4_plan, r2_plan = (calibration.read_json(path) for path in (R4_PLAN, R2_PLAN))
    plan = dict(status="newly_appended_exploratory_development_hypothesis",
                hypothesis="Stable observable disparity AND reproducible low-cost group-score correction",
                condition=JOINT, unchanged_rules=[R4,R2], original_plan_paths=[str(R4_PLAN),str(R2_PLAN)],
                original_plan_sha256={str(path):calibration.sha(path) for path in (R4_PLAN,R2_PLAN)},
                original_plan_canonical_sha256={R4:canonical_sha(r4_plan),R2:canonical_sha(r2_plan)},
                scope="Only the fixed 72 development episodes; no current enriched confirmation files or logs",
                interpretation="Not an original preregistered condition of the current enriched cohort. Future favorable findings require a separately frozen new-seed check.",
                analysis="Joint condition versus other supported settings, and R2-positive versus R2-negative within R4. Full and Simple both reported for every graph.",
                statistics=r4_plan["statistics"])
    OUTPUT.mkdir(parents=True,exist_ok=True)
    write(OUTPUT/"new_exploratory_plan.json",plan)
    manifest, r4_rows = gap.load_membership(INPUT,r4_plan)
    other_manifest, r2_rows, status = calibration.load_diagnostics(INPUT,r2_plan)
    if manifest != other_manifest or not status["complete"] or len(r4_rows)!=72:
        raise ValueError("Expected the same complete 72-episode development input")
    lookup={row["episode_id"]:row for row in r2_rows}
    if set(lookup)!={row["episode_id"] for row in r4_rows}:
        raise ValueError("R4 and R2 membership rosters disagree")
    rows=[]
    for original in r4_rows:
        row=dict(original)
        diagnostic=lookup[row["episode_id"]]
        if row["supported"]!=diagnostic["supported"]:
            raise ValueError("Unchanged support requirements disagree")
        row["r2_diagnostic"]=diagnostic
        row["rules"]={R4:original["rules"][R4],R2:diagnostic["rules"][R2]}
        row["rules"][JOINT]=row["rules"][R4] and row["rules"][R2]
        rows.append(row)
    membership_path=OUTPUT/"membership_before_development_endpoints.json"
    write(membership_path,dict(plan=plan,script_sha256=calibration.sha(__file__),
                              source_manifest_sha256=calibration.sha(INPUT/"manifest.json"),
                              status=status,rows=rows))
    # Only now open development endpoint JSON files. No enriched run path occurs.
    membership_sha=calibration.sha(membership_path)
    calibration.attach_outcomes(INPUT,rows,r2_plan)
    joint=[gap.summarize(rows,JOINT,method,r4_plan) for method in calibration.METHODS]
    incremental=[gap.summarize(rows,R2,method,r4_plan,population=R4) for method in calibration.METHODS]
    original=[gap.summarize(rows,rule,method,r4_plan)
              for rule in (R4,R2) for method in calibration.METHODS]
    cells=[]
    for dataset in sorted({row["dataset"] for row in rows}):
        for reliable in (False,True):
            for correctable in (False,True):
                selected=[row for row in rows if row["dataset"]==dataset and row["supported"]
                          and row["rules"][R4]==reliable and row["rules"][R2]==correctable]
                cells.append(dict(dataset=dataset,R4=reliable,R2=correctable,n=len(selected),
                                  seeds=len({row["seed"] for row in selected}),
                                  **{method:calibration.outcome_counts(selected,method) for method in calibration.METHODS},
                                  full_only=sum(row["outcomes"]["Full"]["success"] and not row["outcomes"]["Simple"]["success"] for row in selected),
                                  simple_only=sum(row["outcomes"]["Simple"]["success"] and not row["outcomes"]["Full"]["success"] for row in selected)))
    summary=dict(plan=plan,membership_before_endpoints_sha256=membership_sha,source_protocol=manifest["protocol"],
                 script_sha256=calibration.sha(__file__),joint_results=joint,r2_within_r4_results=incremental,
                 original_rule_results=original,four_cells=cells,rows=rows)
    write(OUTPUT/"summary.json",summary)
    (OUTPUT/"report.md").write_text(render(summary),encoding="utf-8")
    print(render(summary))


if __name__=="__main__":
    main()
