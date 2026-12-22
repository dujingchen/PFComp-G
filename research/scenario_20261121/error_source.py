"""Describe error sources behind selected Full versus StableCE compensation.

This is development exploration. It does not select rules, change the primary
analysis, or make independent-sample claims about correlated deletion requests.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import analyze as study


def signed_gaps(probability, labels, groups, ids):
    values = {}
    for name, scores in (("soft", probability), ("hard", (probability > .5).astype(float))):
        means = []
        positive_means = []
        for group in (0, 1):
            selected = ids[groups[ids] == group]
            positives = selected[labels[selected] == 1]
            means.append(float(scores[selected].mean()) if len(selected) else None)
            positive_means.append(float(scores[positives].mean()) if len(positives) else None)
        values[f"{name}_sp"] = means[0] - means[1] if None not in means else None
        values[f"{name}_eo"] = positive_means[0] - positive_means[1] if None not in positive_means else None
    return values


def directions_agree(left, right):
    return bool(study.finite(left) and study.finite(right) and left * right > 0)


def low_tpr_group(gaps):
    value = gaps["hard_eo"]
    if value is None or value == 0:
        return None
    return 0 if value < 0 else 1


def error_changes(before, unlearned, candidate, labels, ids):
    y = labels[ids]
    p0, pu, pc = (probability[ids] > .5 for probability in (before, unlearned, candidate))
    positive, negative = y == 1, y == 0
    current_fn = positive & ~pu
    new_fn = current_fn & p0
    old_fn = current_fn & ~p0
    fixed_new = int((new_fn & pc).sum())
    fixed_old = int((old_fn & pc).sum())
    lost_tp = int((positive & pu & ~pc).sum())
    fixed_fp = int((negative & pu & ~pc).sum())
    added_fp = int((negative & ~pu & pc).sum())
    positives, negatives = int(positive.sum()), int(negative.sum())
    result = dict(n=len(ids), positives=positives, negatives=negatives,
                  original_fn=int((positive & ~p0).sum()), current_fn=int(current_fn.sum()),
                  new_fn=int(new_fn.sum()), old_fn_remaining=int(old_fn.sum()),
                  fixed_new_fn=fixed_new, fixed_old_fn=fixed_old, lost_tp=lost_tp,
                  fixed_fp=fixed_fp, added_fp=added_fp,
                  fixed_new_fp=int((negative & pu & ~p0 & ~pc).sum()),
                  fixed_old_fp=int((negative & pu & p0 & ~pc).sum()),
                  changed_labels=int((pu != pc).sum()),
                  u_tpr=float(pu[positive].mean()) if positives else None,
                  c_tpr=float(pc[positive].mean()) if positives else None,
                  u_fpr=float(pu[negative].mean()) if negatives else None,
                  c_fpr=float(pc[negative].mean()) if negatives else None,
                  u_positive_rate=float(pu.mean()) if len(ids) else None,
                  c_positive_rate=float(pc.mean()) if len(ids) else None)
    result["tpr_change"] = (fixed_new + fixed_old - lost_tp) / positives if positives else None
    result["fpr_change"] = (added_fp - fixed_fp) / negatives if negatives else None
    result["new_fn_fraction_current_fn"] = result["new_fn"] / result["current_fn"] if result["current_fn"] else None
    result["new_fn_repair_rate"] = fixed_new / result["new_fn"] if result["new_fn"] else None
    result["old_fn_repair_rate"] = fixed_old / result["old_fn_remaining"] if result["old_fn_remaining"] else None
    result["new_fn_share_of_repaired_fn"] = fixed_new / (fixed_new + fixed_old) if fixed_new + fixed_old else None
    if positives:
        assert abs(result["tpr_change"] - result["c_tpr"] + result["u_tpr"]) < 1e-12
    if negatives:
        assert abs(result["fpr_change"] - result["c_fpr"] + result["u_fpr"]) < 1e-12
    return result


def decompose(full, stable, target):
    """Exact decomposition of other-minus-target *signed* TPR gap reduction.

    Absolute EOpp improvement is recorded separately because prediction updates
    can reverse the ordering of the two groups.
    """
    if target is None:
        return {}
    other = 1 - target
    output = {}
    for group, role, sign in ((target, "low", 1), (other, "other", -1)):
        f, s = full[group], stable[group]
        denominator = f["positives"]
        for key in ("fixed_new_fn", "fixed_old_fn", "lost_tp"):
            component_sign = -sign if key == "lost_tp" else sign
            output[f"{role}_{key}_contribution"] = (
                component_sign * (f[key] - s[key]) / denominator if denominator else None)
    values = list(output.values())
    output["signed_eo_extra_gain"] = sum(values) if all(v is not None for v in values) else None
    if output["signed_eo_extra_gain"] is not None:
        expected = ((full[target]["c_tpr"] - stable[target]["c_tpr"])
                    - (full[other]["c_tpr"] - stable[other]["c_tpr"]))
        assert abs(output["signed_eo_extra_gain"] - expected) < 1e-12
    for name, records in (("Full", full), ("StableCE", stable)):
        output[f"{name}_eo"] = abs(records[0]["c_tpr"] - records[1]["c_tpr"])
        output[f"{name}_sp"] = abs(records[0]["c_positive_rate"] - records[1]["c_positive_rate"])
        output[f"{name}_low_tpr_change"] = records[target]["tpr_change"]
        output[f"{name}_other_tpr_change"] = records[other]["tpr_change"]
        output[f"{name}_low_fpr_change"] = records[target]["fpr_change"]
        output[f"{name}_other_fpr_change"] = records[other]["fpr_change"]
    output["absolute_eo_extra_gain"] = output["StableCE_eo"] - output["Full_eo"]
    output["absolute_sp_extra_gain"] = output["StableCE_sp"] - output["Full_sp"]
    return output


def explore(root):
    cells, components, feature_rows = [], [], []
    seen = set()
    for path in sorted((root / "episodes").glob("*/*.json")):
        episode = study.read_json(path)
        if "infeasible" in episode:
            continue
        key = study.episode_key(episode)
        if key in seen:
            raise ValueError(f"Duplicate episode {key}")
        seen.add(key)
        identity = dict(dataset=key[0], seed=key[1], request=key[2], ratio=key[3],
                        full_success=episode["selections"]["Full"]["test_joint"],
                        full_weight=episode["selections"]["Full"]["weight"])
        folder = root / "models" / key[0] / f"seed_{key[1]}" / f"{key[2]}_{key[3]:g}"
        with np.load(folder / "predictions.npz") as saved:
            before, unlearned, labels, groups = (saved[name] for name in ("before", "U", "y", "s"))
            probabilities = {"Full": saved[episode["selections"]["Full"]["key"]], "StableCE": saved["StableCE"]}
            gaps = {split: signed_gaps(unlearned, labels, groups, saved[split]) for split in ("train", "audit")}
            target = low_tpr_group(gaps["audit"])
            features = dict(identity, audit_low_tpr_group=target,
                            train_audit_low_tpr_same=target is not None and low_tpr_group(gaps["train"]) == target,
                            audit_sp_eo_same_direction=directions_agree(gaps["audit"]["hard_sp"],gaps["audit"]["hard_eo"]),
                            train_sp_eo_same_direction=directions_agree(gaps["train"]["hard_sp"],gaps["train"]["hard_eo"]))
            for split, values in gaps.items():
                features.update({f"{split}_{name}":value for name,value in values.items()})
                features[f"{split}_soft_hard_both_agree"] = all(
                    directions_agree(values[f"soft_{metric}"],values[f"hard_{metric}"]) for metric in ("sp","eo"))
            for kind in ("soft","hard"):
                features[f"train_audit_{kind}_both_agree"] = all(
                    directions_agree(gaps["train"][f"{kind}_{metric}"],gaps["audit"][f"{kind}_{metric}"])
                    for metric in ("sp","eo"))
            feature_rows.append(features)
            for split in ("train","audit","test"):
                records = {method:{} for method in probabilities}
                for method, probability in probabilities.items():
                    for group in (0,1):
                        ids = saved[split][groups[saved[split]] == group]
                        result = error_changes(before,unlearned,probability,labels,ids)
                        records[method][group] = result
                        role = "audit_low_tpr" if target == group else ("other" if target is not None else "undefined")
                        cells.append(dict(identity,split=split,method=method,group=group,role=role,**result))
                components.append(dict(identity,split=split,audit_low_tpr_group=target,
                                       **decompose(records["Full"],records["StableCE"],target)))
    return cells,components,feature_rows


def summarize(cells,components,features):
    totals=[]
    for keys,rows in study.grouped(cells,("dataset","full_success","split","method","role")).items():
        graph,success,split,method,role=keys
        number_keys=[key for key,value in rows[0].items() if isinstance(value,(int,float))
                     and key not in ("seed","ratio","group","full_success","full_weight")]
        means={key:study.mean_value(row[key] for row in rows) for key in number_keys}
        count_keys=("new_fn","old_fn_remaining","fixed_new_fn","fixed_old_fn","lost_tp","fixed_fp","added_fp")
        pooled={key:sum(row[key] for row in rows) for key in count_keys}
        pooled["new_fn_share_of_repaired_fn"]=(pooled["fixed_new_fn"]/(pooled["fixed_new_fn"]+pooled["fixed_old_fn"])
                                                 if pooled["fixed_new_fn"]+pooled["fixed_old_fn"] else None)
        totals.append(dict(dataset=graph,full_success=success,split=split,method=method,role=role,
                           n=len(rows),base_seeds=len({row["seed"] for row in rows}),means=means,pooled=pooled))
    decompositions=[]
    for keys,rows in study.grouped(components,("dataset","full_success","split")).items():
        graph,success,split=keys
        metrics=sorted({key for row in rows for key in row if key.endswith(("contribution","gain","change"))})
        decompositions.append(dict(dataset=graph,full_success=success,split=split,n=len(rows),
                                   means={key:study.mean_value(row.get(key) for row in rows) for key in metrics}))
    directions=[]
    flags=("train_audit_low_tpr_same","audit_sp_eo_same_direction","train_sp_eo_same_direction",
           "train_soft_hard_both_agree","audit_soft_hard_both_agree",
           "train_audit_soft_both_agree","train_audit_hard_both_agree")
    for (graph,),rows in study.grouped(features,("dataset",)).items():
        for flag in flags:
            inside=[row for row in rows if row[flag]]
            outside=[row for row in rows if not row[flag]]
            directions.append(dict(dataset=graph,feature=flag,
                                   inside=dict(n=len(inside),success=sum(row["full_success"] for row in inside)),
                                   outside=dict(n=len(outside),success=sum(row["full_success"] for row in outside))))
    lookup={(row["dataset"],row["seed"],row["request"],row["ratio"],row["split"],row["group"],row["method"]):row
            for row in cells}
    errors=[]
    for key,full in lookup.items():
        if key[-1]!="Full" or full["positives"]==0:
            continue
        stable=lookup[(*key[:-1],"StableCE")]
        decomposition=(full["fixed_new_fn"]-stable["fixed_new_fn"]
                       +full["fixed_old_fn"]-stable["fixed_old_fn"]
                       -full["lost_tp"]+stable["lost_tp"])/full["positives"]
        errors.append(abs(full["c_tpr"]-stable["c_tpr"]-decomposition))
    quality=dict(per_group_tpr_identities=len(errors),max_tpr_identity_error=max(errors,default=None),
                 target_group_contract="U lower-TPR group on AUDIT, unchanged for TRAIN/AUDIT/TEST")
    return dict(error_sources=totals,decomposition=decompositions,direction_features=directions,
                quality_checks=quality)


def render(summary):
    lines=["# 公平收益对应的错误变化", "",
           "本报告为72个开发请求的事后描述，未选择新场景或改变原规则。每图只有3个原模型种子，",
           "同一种子下的不同请求及比例相关，未对这些请求计算独立样本p值。",
           "Full达标标签来自完整200步后相对U和StableCE的联合要求。", "",
           "目标组在补偿前用AUDIT上U的较低TPR组确定，沿用到TRAIN和TEST。它与按删除前后FNR变化选出的",
           "相对受损组是两个不同概念。低TPR组可以主要含遗忘前已有的错误。", "",
           "逐请求、逐组TPR分解恒等式已核验，最大绝对误差为",
           str(summary["quality_checks"]["max_tpr_identity_error"])+"。", "",
           "## TEST上低TPR组及另一组的错误来源", "",
           "表中计数跨请求相加，节点可能重复。低组/另一组均由AUDIT预先定，未按TEST选择。", "",
           "| 图 | Full达标 | 方法 | 组 | 请求数 | 当前新增FN | 当前既有FN | 修复新增FN | 修复既有FN | 丢失TP | 纠正FP | 新增FP |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["error_sources"]:
        if row["split"]!="test":continue
        p=row["pooled"]
        cells=[row["dataset"],"是" if row["full_success"] else "否",row["method"],row["role"],str(row["n"])]
        cells += [str(p[key]) for key in ("new_fn","old_fn_remaining","fixed_new_fn","fixed_old_fn","lost_tp","fixed_fp","added_fp")]
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "## 相对StableCE的EOpp变化来源", "",
              "以下六项精确相加为『另一组TPR减低组TPR』这一有符号差距的额外缩小量。",
              "正值表示沿这个预定方向缩小差距。发生组别排序反转时，它与绝对EOpp改善可能不同，",
              "因此最后另列绝对EOpp收益。单位均为百分点，按请求取均值。", "",
              "| 图 | Full达标 | 低组修复新增FN | 低组修复既有FN | 低组TP损失 | 另一组修复新增FN | 另一组修复既有FN | 另一组TP损失 | 有符号合计 | 绝对EOpp收益 | SP收益 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys=("low_fixed_new_fn_contribution","low_fixed_old_fn_contribution","low_lost_tp_contribution",
          "other_fixed_new_fn_contribution","other_fixed_old_fn_contribution","other_lost_tp_contribution",
          "signed_eo_extra_gain","absolute_eo_extra_gain","absolute_sp_extra_gain")
    for row in summary["decomposition"]:
        if row["split"]!="test":continue
        cells=[row["dataset"],"是" if row["full_success"] else "否"]
        cells += [study.display(row["means"].get(key),100,3) for key in keys]
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "## 两组TPR及FPR变化", "",
              "变化相对U，单位为百分点，按请求取均值。", "",
              "| 图 | Full达标 | 方法 | 组 | TPR变化 | FPR变化 | 新增FN占全部修复FN% |",
              "|---|---|---|---|---:|---:|---:|"]
    for row in summary["error_sources"]:
        if row["split"]!="test":continue
        m=row["means"]
        cells=[row["dataset"],"是" if row["full_success"] else "否",row["method"],row["role"],
               study.display(m["tpr_change"],100),study.display(m["fpr_change"],100),
               study.display(row["pooled"]["new_fn_share_of_repaired_fn"],100)]
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "## 补偿前的方向是否一致", "",
              "这些比例使用TRAIN/AUDIT，成功标签仍属于开发终点。仅用于提出机制线索，不构成独立确认。", "",
              "| 图 | 前置信号 | 满足时达标 | 不满足时达标 |", "|---|---|---:|---:|"]
    for row in summary["direction_features"]:
        a,b=row["inside"],row["outside"]
        lines.append("| "+" | ".join([row["dataset"],row["feature"],f"{a['success']}/{a['n']}",f"{b['success']}/{b['n']}"])+" |")
    lines += ["", "完整TRAIN/AUDIT/TEST分解、计数和逐请求前置符号见CSV及summary.json。",
              "结论范围限于这3张开发图、GCN/GNNDelete、两档删除强度及本轮VAL选择规则。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    manifest=study.read_json(args.input/"manifest.json")
    if manifest["stage"]!="develop":
        raise ValueError("This exploratory script is restricted to the development batch")
    expected=study.expected_keys(manifest["protocol"],"develop")
    cells,components,features=explore(args.input)
    observed={(r["dataset"],r["seed"],r["request"],r["ratio"]) for r in features}
    if observed != expected:
        raise ValueError(f"Development errors require all feasible planned records, observed {len(observed)}/{len(expected)}")
    summary=summarize(cells,components,features)
    summary["development_records"]=len(features)
    summary["source_manifest_sha256"]=study.file_sha(args.input/"manifest.json")
    args.output.mkdir(parents=True,exist_ok=True)
    study.save_csv(args.output/"error_changes.csv",cells)
    study.save_csv(args.output/"decomposition.csv",components)
    study.save_csv(args.output/"front_features.csv",features)
    study.write_json(args.output/"summary.json",summary)
    (args.output/"report.md").write_text(render(summary),encoding="utf-8")
    print(f"Described error sources in {len(features)} development requests")


if __name__=="__main__":
    main()
