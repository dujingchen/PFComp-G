"""Development exploration of common group score-distribution shapes.

Only U probabilities on the 72 old development requests enter the shape
features. Planned cutoffs and memberships are saved before the Full/Simple
development endpoints are attached. No new-graph input is accepted.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

import analyze as study


PLAN = {
    "stage": "development_exploration_only",
    "allowed_graphs": ["pokec_z", "income", "credit"],
    "hypothesis": "Groups with similar centered logit-score shapes and consistent probability/hard directions may have disparities more compatible with a common location-shift description.",
    "logit": "log(p/(1-p)) with p clipped to [1e-6,1-1e-6] and calculated in float64.",
    "cells": ["TRAIN all", "TRAIN Y=1", "AUDIT all", "AUDIT Y=1"],
    "centering_and_scale": "Subtract each group's own median. Pool the centered scores from the two groups, compute Q75-Q25, and divide both centered groups by this common IQR. Zero/nonfinite IQR is unestimable.",
    "statistics": "Two-sample centered KS and Wasserstein divided by pooled-centered IQR. The common scaling leaves KS unchanged and makes Wasserstein dimensionless.",
    "primary_rule": "All four centered KS values <=0.1, plus the eight TRAIN/AUDIT soft/hard SP/EO signed differences all strictly share one sign.",
    "descriptive_sensitivity_KS": .2,
    "minimum_SY_cell_each_split": 40,
    "comparison": "Report per graph and Full/Simple, with direction-only baseline and shape effect restricted to direction-consistent settings. No cutoff selection or winning-rule selection.",
    "roles": "Another development hypothesis informed by prior development work. Shape thresholds are fixed before computing this shape-outcome association. Save memberships before attaching existing VAL-selected endpoints.",
    "limitation": "Similar initial group shapes do not ensure that optimization preserves the shapes. Common movement of both group locations can change the probability-mean gap and threshold-CDF gap differently even in a location family.",
    "confirmation_exclusion": "No Rice/MIT/Princeton/Yale models, predictions or endpoints. Manuscript and prior rules remain untouched.",
}


def centered_shape(first, second):
    if not len(first) or not len(second):
        return dict(estimable=False, reason="empty_group")
    medians = float(np.median(first)), float(np.median(second))
    centered = first-medians[0], second-medians[1]
    quartiles = np.quantile(np.concatenate(centered), [.25, .75], method="linear")
    scale = float(quartiles[1]-quartiles[0])
    if not np.isfinite(scale) or scale <= 0:
        return dict(estimable=False, reason="zero_or_nonfinite_pooled_IQR", scale=scale,
                    group_medians=list(medians))
    left, right = centered[0]/scale, centered[1]/scale
    return dict(estimable=True, count0=len(first), count1=len(second), group_medians=list(medians),
                median_difference=medians[0]-medians[1], pooled_centered_IQR=scale,
                centered_KS=float(ks_2samp(left,right,method="asymp").statistic),
                raw_KS=float(ks_2samp(first,second,method="asymp").statistic),
                centered_Wasserstein=float(wasserstein_distance(*centered)),
                Wasserstein_over_IQR=float(wasserstein_distance(left,right)))


def describe_snapshot(saved):
    probability = saved["U"].astype(np.float64)
    y, s = saved["y"], saved["s"]
    clipped = np.clip(probability,1e-6,1-1e-6)
    logit = np.log(clipped)-np.log1p(-clipped)
    shapes, signed, support = {}, {}, []
    for split in ("train","audit"):
        ids = saved[split]
        groups = [ids[s[ids]==group] for group in (0,1)]
        positive = [group[y[group]==1] for group in groups]
        support.extend(int(((s[ids]==group)&(y[ids]==label)).sum()) for group in (0,1) for label in (0,1))
        shapes[f"{split}_all"] = centered_shape(logit[groups[0]],logit[groups[1]])
        shapes[f"{split}_positive"] = centered_shape(logit[positive[0]],logit[positive[1]])
        for name, arrays in (("sp",groups),("eo",positive)):
            for kind, scores in (("soft",probability),("hard",(probability>.5).astype(float))):
                signed[f"{split}_{kind}_{name}"] = (
                    float(scores[arrays[0]].mean()-scores[arrays[1]].mean())
                    if len(arrays[0]) and len(arrays[1]) else None)
    values = list(signed.values())
    direction = (all(study.finite(v) and v>0 for v in values)
                 or all(study.finite(v) and v<0 for v in values))
    estimable = all(cell["estimable"] for cell in shapes.values())
    return dict(min_cell=min(support),supported=min(support)>=40,
                direction_consistent=bool(direction),shape_estimable=estimable,
                max_centered_KS=max(cell["centered_KS"] for cell in shapes.values()) if estimable else None,
                max_Wasserstein_over_IQR=max(cell["Wasserstein_over_IQR"] for cell in shapes.values()) if estimable else None,
                clipped_probability_count=int((probability!=clipped).sum()),shapes=shapes,signed_gaps=signed)


def collect_features(root):
    manifest = study.read_json(root/"manifest.json")
    protocol = manifest["protocol"]
    if (manifest["stage"]!="develop" or set(manifest["datasets"])!=set(PLAN["allowed_graphs"])
            or set(protocol["development_graphs"])!=set(PLAN["allowed_graphs"])):
        raise ValueError("Only the original development batch is permitted")
    rows=[]
    for dataset,seed,request,ratio in sorted(study.expected_keys(protocol,"develop")):
        folder=root/"models"/dataset/f"seed_{seed}"/f"{request}_{ratio:g}"
        with np.load(folder/"predictions.npz") as saved:
            description=describe_snapshot(saved)
        rows.append(dict(dataset=dataset,seed=seed,request=request,ratio=ratio,
                         episode_id=f"{dataset}/{seed}/{request}/{ratio:g}",**description))
    return manifest,rows


def attach_outcomes(root,features,protocol):
    rows=[]
    for feature in features:
        path=root/"episodes"/feature["dataset"]/f"{feature['seed']}_{feature['request']}_{feature['ratio']:g}.json"
        episode=study.read_json(path)
        for method in ("Full","Simple"):
            selected=episode["selections"][method]
            candidate=episode["actions"][selected["key"]]["test"]
            changes={control:study.outcome(candidate,episode["actions"][control]["test"],protocol)
                     for control in ("U","StableCE")}
            success=all(c["fairness_pass"] and c["utility_pass"] for c in changes.values())
            assert success==selected["test_joint"]
            row=dict(feature,method=method,selected_weight=selected["weight"],success=success,
                     fairness_pass=all(c["fairness_pass"] for c in changes.values()),
                     utility_pass=all(c["utility_pass"] for c in changes.values()))
            for control,change in changes.items():
                row.update({f"{name}_{control}":change[name]
                            for name in ("sp_gain","eo_gain","fair_gain","bacc_change")})
            rows.append(row)
    return rows


def summarize(rows,repeats):
    specifications=(
        ("primary_KS01_and_direction",False,.1,True),
        ("descriptive_KS02_and_direction",False,.2,True),
        ("KS01_within_direction",True,.1,False),
        ("direction_only",False,None,True),
    )
    output=[]
    for name,restrict_direction,cutoff,require_direction in specifications:
        for method in ("Full","Simple"):
            graphs,informative_rows=[],[]
            for (graph,),values in study.grouped([r for r in rows if r["method"]==method],("dataset",)).items():
                marked=[]
                for row in values:
                    eligible=row["supported"] and (row["shape_estimable"] or cutoff is None)
                    eligible=eligible and (not restrict_direction or row["direction_consistent"])
                    if not eligible:
                        continue
                    positive=(cutoff is None or row["max_centered_KS"]<=cutoff)
                    positive=positive and (not require_direction or row["direction_consistent"])
                    marked.append(dict(row,condition=bool(positive)))
                inside,outside=([r for r in marked if r["condition"]==side] for side in (True,False))
                informative=(len(inside)>=4 and len(outside)>=4
                             and len({r["seed"] for r in inside})>=2
                             and len({r["seed"] for r in outside})>=2)
                graphs.append(dict(dataset=graph,inside=study.counts(inside),outside=study.counts(outside),
                                   excluded=len(values)-len(marked),informative=informative))
                if informative:
                    informative_rows.extend(marked)
            output.append(dict(comparison=name,method=method,graphs=graphs,
                               graph_equal_contrast=study.bootstrap_effect(informative_rows,"condition",repeats)))
    return output


def flatten(rows):
    output=[]
    for row in rows:
        flat={key:value for key,value in row.items() if key not in ("shapes","signed_gaps")}
        flat.update(row["signed_gaps"])
        for cell,shape in row["shapes"].items():
            flat.update({f"{cell}_{name}":value for name,value in shape.items() if name!="group_medians"})
        output.append(flat)
    return output


def render(summary):
    lines=["# 群体分数分布形状的开发探索", "",
           "仅72个旧开发请求。logit由U概率clip至[1e-6,1−1e-6]后计算。TRAIN/AUDIT分别考察全体与Y=1，",
           "每组先减自己的中位数，再除两组合并中心化分数的共同IQR。零尺度记缺失。",
           "主规则为四项中心化KS均≤.1，且8项TRAIN/AUDIT软硬SP/EO方向严格同号。.2仅描述性敏感性。",
           "各组位置单调不保证群体差距变化同向，优化也可能改变形状，因此这只是待验证的机制协变量。",
           "计划与成员先保存，再接已有VAL选中Full/Simple的开发端点，未读取任何新图。", "",
           "## 初始形状", "",
           "| 图 | n | 4项均可估计 | 最大KS均值 | 四项KS≤.1 | 四项KS≤.2 | 方向一致 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for (graph,),rows in study.grouped(summary["features"],("dataset",)).items():
        cells=[graph,str(len(rows)),str(sum(r["shape_estimable"] for r in rows)),
               study.display(study.mean_value(r["max_centered_KS"] for r in rows),decimals=3),
               str(sum(r["shape_estimable"] and r["max_centered_KS"]<=.1 for r in rows)),
               str(sum(r["shape_estimable"] and r["max_centered_KS"]<=.2 for r in rows)),
               str(sum(r["direction_consistent"] for r in rows))]
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "## 按图内外的结果", "",
              "| 比较 | 方法 | 图 | 条件内达标 | 条件外达标 | 排除/缺失 | 图内两侧充分 |",
              "|---|---|---|---:|---:|---:|---|"]
    for result in summary["results"]:
        for graph in result["graphs"]:
            a,b=graph["inside"],graph["outside"]
            lines.append("| "+" | ".join([result["comparison"],result["method"],graph["dataset"],
                         f"{a['success']}/{a['n']}",f"{b['success']}/{b['n']}",str(graph["excluded"]),
                         "是" if graph["informative"] else "不足"])+" |")
    lines += ["", "## 各项形状统计", "",
              "共同IQR使Wasserstein无量纲，KS不随这一共同缩放改变。", "",
              "| 图 | 分布 | 原KS均值 | 中心化KS均值 | Wasserstein/IQR均值 |",
              "|---|---|---:|---:|---:|"]
    for (graph,),rows in study.grouped(summary["features"],("dataset",)).items():
        for cell in ("train_all","train_positive","audit_all","audit_positive"):
            means=[study.mean_value(r["shapes"][cell].get(key) for r in rows)
                   for key in ("raw_KS","centered_KS","Wasserstein_over_IQR")]
            lines.append("| "+" | ".join([graph,cell]+[study.display(v,decimals=3) for v in means])+" |")
    lines += ["", "每图仅3个原模型种子。只有条件内外各≥4个设置、各≥2种子时计算图等权描述性区间，",
              "没有将同一模型的多个请求视作独立新图。本文只新增开发探索脚本与报告，论文及既有规则未变。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    args=parser.parse_args()
    root,output=args.input.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    study.write_json(output/"plan_before_endpoints.json",PLAN)
    manifest,features=collect_features(root)
    member_file=output/"members_before_endpoints.json"
    study.write_json(member_file,dict(plan=PLAN,source_manifest_sha256=study.file_sha(root/"manifest.json"),
                                     script_sha256=study.file_sha(__file__),rows=features))
    rows=attach_outcomes(root,features,manifest["protocol"])
    summary=dict(development_only=True,plan=PLAN,features=features,rows=rows,
                 membership_before_endpoints_sha256=study.file_sha(member_file),results=summarize(rows,args.bootstrap))
    study.write_json(output/"summary.json",summary)
    study.save_csv(output/"records.csv",flatten(rows))
    (output/"report.md").write_text(render(summary),encoding="utf-8")
    print(f"Shape exploration complete: {len(features)} old development requests")


if __name__=="__main__":
    main()
