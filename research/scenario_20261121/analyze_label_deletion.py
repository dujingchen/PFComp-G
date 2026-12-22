"""Fixed paired analysis of the complete group-positive deletion development run.

The plan is frozen separately before endpoint access. An exact filename gate
prevents opening any episode JSON or prediction archive until all 90 records
exist. This exploratory request comparison is not a confirmed applicability rule.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

import calibration_diagnostic as calibration


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL_PATH = HERE / "label_deletion_protocol.json"
DEFAULT_INPUT = ROOT / "local_archive/scenario_20261121/label_deletion_development"
DEFAULT_OUTPUT = ROOT / "local_archive/scenario_20261121/label_deletion_analysis"
DATASETS = ("pokec_z", "pokec_n", "income", "compas", "twitch")
SEEDS = (38501, 38502, 38503)
REQUESTS = ("random", "group0_positive", "group1_positive")
RATIOS = (.01, .03)
METHODS = ("Full", "Simple")
PAIRS = (("Full", "U"), ("Full", "StableCE"), ("Simple", "U"),
         ("Simple", "StableCE"), ("Full", "Simple"), ("StableCE", "U"))
TARGET = {"joint_diagnostic_target_relative_to_U": {"maximum_bacc_loss": .01, "tolerance": 1e-12}}


def write(path, value):
    calibration.write_json(path, value)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def expected_roster():
    return {(graph, seed, request, ratio) for graph in DATASETS for seed in SEEDS
            for request in REQUESTS for ratio in RATIOS}


def make_plan(input_root):
    protocol = calibration.read_json(PROTOCOL_PATH)
    if (tuple(protocol["development_graphs"]) != DATASETS
            or tuple(protocol["development_seeds"]) != SEEDS
            or tuple(protocol["requests"]) != REQUESTS or tuple(protocol["ratios"]) != RATIOS):
        raise ValueError("The fixed 90-episode protocol roster changed")
    sources = (Path(__file__), HERE/"run_label_deletion.py", HERE/"run.py",
               HERE/"calibration_diagnostic.py", PROTOCOL_PATH)
    return dict(status="exploratory_new_seed_request_comparison_fixed_before_endpoint_access",
                analysis_version="20261122-positive-deletion-v1.1-ci-estimability-erratum",
                input_root=str(input_root.resolve()), expected_episodes=90,
                roster=dict(datasets=list(DATASETS),seeds=list(SEEDS),requests=list(REQUESTS),ratios=list(RATIOS)),
                source_sha256={str(path.resolve()):calibration.sha(path) for path in sources},
                graph_sha256={name:calibration.sha(protocol["graph_inputs"][name]) for name in DATASETS},
                causal_scope="Paired total effect of the biased deletion request pattern. Same original model/split/count, deliberately different removed class composition. No claim to isolate group identity from labels or graph structure.",
                prospective_scope="This is development exploration on five fixed previously studied graphs, not confirmation of an applicability scene. Any favorable condition requires a separately frozen six-new-seed confirmation.",
                endpoint_gate="Require exactly all 90 prescribed episode filenames before opening any episode JSON, prediction archive or run manifest. Missing/infeasible settings remain reported; no favorable-case exclusion.",
                pre_feature_order="After the complete-file gate, read only before/U and retained TRAIN/AUDIT arrays plus original TRAIN/deletion IDs. Save every pre-feature before attaching compensation selections or TEST endpoints.",
                pre_features=["original and retained TRAIN counts for all (S,Y) cells",
                              "deleted fraction of each group's original TRAIN positive pool",
                              "target group current U AUDIT TPR/FPR/positive prediction rate",
                              "whether target group is the lower-TPR or lower-positive-prediction group, with absolute rate differences <=1e-12 reported as ties",
                              "before-to-U TRAIN/AUDIT group TPR/FPR/positive-rate and signed/absolute fairness changes"],
                positive_missing_fraction=dict(definition="Deleted (S=g,Y=1) TRAIN nodes divided by original (S=g,Y=1) TRAIN nodes",
                                               edges=[0,.25,.5,.75,1],intervals="[0,.25), [.25,.5), [.5,.75), [.75,1]",
                                               policy="Report all bins including zero support, without optimizing thresholds or selecting a winning interval"),
                metrics=dict(hard_prediction="p>0.5; exact ties are class zero",
                             outcomes="Held-out TEST endpoints; AUDIT is reserved for pre-features and descriptive replication",
                             transition="U minus original before-deletion snapshot on the same retained nodes; separately report groups' TPR/FPR/positive rates and signed/absolute SP/EOpp",
                             methods="Full and Simple independently use the existing VAL-selected weight. StableCE is the fixed 200-step control. No re-selection in analysis.",
                             comparisons=[f"{method}_vs_{control}" for method,control in PAIRS],
                             joint="Relative to both U and StableCE, SP and EOpp each nonworse, mean gap gain>=.005, BAcc loss<=.01",
                             continuous="SP gain, EOpp gain, mean gap gain, and BAcc change. Also report fairness-only and utility-only passes, joint success counts and Full/Simple discordance."),
                paired_analysis=dict(unit="Within graph/original-model seed/deletion ratio, group0_positive or group1_positive minus the corresponding random request",
                                     outcome="Difference in U-before group/fairness/utility changes, compensation continuous gains and joint pass indicator; report both target policies separately",
                                     caution="The random reference is reused for the two target policies and all dependent records remain in the same seed block"),
                statistics=dict(bootstrap_unit="Original-model seed within each fixed graph, retaining all ratios and dependent requests together",
                                bootstrap_repeats=2000,bootstrap_seed=202611224,
                                graph_aggregation="Equal weight all five prespecified graphs when all are estimable; otherwise label partial coverage explicitly, never present it as the full panel",
                                intervals="Descriptive 95% percentile seed-block bootstrap. A graph with fewer than two represented parent seeds has no estimable interval (all CI entries None). Any pooled covered-graph summary including such a graph also has all intervals None; means and coverage remain reported. Only three seed blocks per graph, no cross-unseen-graph guarantee.",
                                secondary_strata="Full report of fixed missing-positive bins and current AUDIT low-TPR/low-positive-rate target flags. No outcome-based eligibility or winner selection"),
                forbidden_changes=["manuscript","original PFComp-G module","running request driver/protocol","earlier R2/R4 plans and frozen confirmations"])


def gate(root):
    expected={root/"episodes"/graph/f"{seed}_{request}_{ratio:g}.json"
              for graph,seed,request,ratio in expected_roster()}
    observed=set((root/"episodes").glob("*/*.json"))
    return dict(complete=observed==expected,observed=len(observed),expected=len(expected),
                missing=[str(path) for path in sorted(expected-observed)],
                unexpected=[str(path) for path in sorted(observed-expected)],content_read=False)


def group_metrics(probability, labels, groups, indices):
    result=calibration.metrics(probability[indices],labels[indices],groups[indices],(.5,.5))
    result["signed_sp"]=result["groups"]["0"]["ppr"]-result["groups"]["1"]["ppr"]
    result["signed_eo"]=result["groups"]["0"]["tpr"]-result["groups"]["1"]["tpr"]
    result["mean_gap"]=(result["sp"]+result["eo"])/2
    return result


def transition(before, after):
    result={f"delta_{metric}":after[metric]-before[metric]
            for metric in ("sp","eo","mean_gap","bacc","signed_sp","signed_eo")}
    for group in (0,1):
        for metric in ("tpr","fpr","ppr"):
            result[f"g{group}_delta_{metric}"]=after["groups"][str(group)][metric]-before["groups"][str(group)][metric]
    return result


def lower_group(metrics, key):
    a,b=(metrics["groups"][str(group)][key] for group in (0,1))
    if abs(a-b)<=1e-12:
        return None
    return 0 if a<b else 1


def fraction_bin(value):
    edges=(0,.25,.5,.75,1)
    if value < 0 or value > 1:
        raise ValueError("Invalid deleted-positive fraction")
    index=min(int(np.searchsorted(edges,value,side="right"))-1,3)
    return ("[0,0.25)","[0.25,0.5)","[0.5,0.75)","[0.75,1]")[index]


def load_pre_features(root, protocol):
    graphs={}
    for name in DATASETS:
        with np.load(protocol["graph_inputs"][name]) as saved:
            graphs[name]={key:saved[key] for key in ("y","s")}
    rows=[]
    # No episode JSON or compensation array is opened in this pass.
    for dataset,seed,request,ratio in sorted(expected_roster()):
        folder=root/"models"/dataset/f"seed_{seed}"/f"{request}_{ratio:g}"
        base=dict(dataset=dataset,seed=seed,request=request,ratio=ratio,
                  episode_id=f"{dataset}/{seed}/{request}/{ratio:g}")
        if not (folder/"predictions.npz").exists():
            rows.append(dict(**base,has_snapshot=False))
            continue
        graph=graphs[dataset]
        with np.load(folder.parent/"splits.npz") as saved:
            original_train=saved["train"]
        deleted=np.load(folder/"deleted.npy")
        with np.load(folder/"predictions.npz") as saved:
            # Explicit lazy-key access excludes TEST indices, selected candidates
            # and all their predictions from the pre-feature calculation.
            y,s,train,audit=(saved[key] for key in ("y","s","train","audit"))
            u,before=saved["U"],saved["before"]
            original_ids=saved["original_ids"]
            if np.intersect1d(train,audit).size:
                raise ValueError("TRAIN and AUDIT overlap")
            if not np.array_equal(np.sort(original_ids[train]),np.setdiff1d(original_train,deleted)):
                raise ValueError("Retained TRAIN IDs do not reproduce the request")
            if np.intersect1d(original_ids,deleted).size:
                raise ValueError("Deleted nodes appear in a compensation snapshot")
            snapshots={name:{"before":group_metrics(before,y,s,ids),"U":group_metrics(u,y,s,ids)}
                       for name,ids in (("train",train),("audit",audit))}
            cells=np.bincount(2*graph["s"][original_train]+graph["y"][original_train],minlength=4)
            removed=np.bincount(2*graph["s"][deleted]+graph["y"][deleted],minlength=4)
            retained=np.bincount(2*s[train]+y[train],minlength=4)
            if not np.array_equal(cells-removed,retained) or min(retained)<=0:
                raise ValueError("Retained group/label counts are inconsistent or empty")
            fractions={str(group):float(removed[2*group+1]/cells[2*group+1]) for group in (0,1)}
            target=int(request[5]) if request!="random" else None
            current=snapshots["audit"]["U"]
            low_tpr,low_ppr=lower_group(current,"tpr"),lower_group(current,"ppr")
            rows.append(dict(**base,has_snapshot=True,deletion_count=len(deleted),
                             original_train_SY=cells.tolist(),deleted_train_SY=removed.tolist(),
                             retained_train_SY=retained.tolist(),fraction_positive_deleted=fractions,
                             target_group=target,target_fraction_positive_deleted=fractions[str(target)] if target is not None else None,
                             target_positive_fraction_bin=fraction_bin(fractions[str(target)]) if target is not None else None,
                             audit_lower_tpr_group=low_tpr,audit_lower_ppr_group=low_ppr,
                             target_is_audit_lower_tpr=(target==low_tpr) if target is not None and low_tpr is not None else None,
                             target_is_audit_lower_ppr=(target==low_ppr) if target is not None and low_ppr is not None else None,
                             pre_snapshots=snapshots,
                             pre_transitions={name:transition(value["before"],value["U"]) for name,value in snapshots.items()}))
    return rows


def attach_endpoints(root, rows):
    for row in rows:
        dataset,seed,request,ratio=(row[key] for key in ("dataset","seed","request","ratio"))
        episode=calibration.read_json(root/"episodes"/dataset/f"{seed}_{request}_{ratio:g}.json")
        if (episode["dataset"],int(episode["seed"]),episode["request"],float(episode["ratio"])) != (dataset,seed,request,ratio):
            raise ValueError("Episode identity mismatch")
        if "infeasible" in episode:
            if row["has_snapshot"]:
                raise ValueError("An infeasible request unexpectedly has a snapshot")
            row["infeasible"]=episode["infeasible"]
            continue
        if not row["has_snapshot"]:
            raise ValueError("Completed feasible episode lacks predictions")
        if row["deletion_count"]!=max(1,round(sum(row["original_train_SY"])*ratio)):
            raise ValueError("Deletion count differs from the fixed ratio")
        folder=root/"models"/dataset/f"seed_{seed}"/f"{request}_{ratio:g}"
        with np.load(folder/"predictions.npz") as saved:
            y,s,test=(saved[key] for key in ("y","s","test"))
            selected={"before":"before","U":"U","StableCE":"StableCE",
                      **{method:episode["selections"][method]["key"] for method in METHODS}}
            metrics={name:group_metrics(saved[key],y,s,test) for name,key in selected.items()}
        for name,key in selected.items():
            if name=="before":continue
            cached=episode["actions"][key]["test"]
            if max(abs(metrics[name][metric]-cached[metric]) for metric in ("sp","eo","bacc"))>1e-10:
                raise ValueError("Recomputed held-out metric differs from the cached episode")
        changes={f"{method}_vs_{control}":calibration.comparison(metrics[method],metrics[control],TARGET)
                 for method,control in PAIRS}
        outcomes={}
        for method in METHODS:
            comparisons=[changes[f"{method}_vs_{control}"] for control in ("U","StableCE")]
            outcomes[method]=dict(success=all(change["joint"] for change in comparisons),
                                  fairness=all(change["fairness"] for change in comparisons),
                                  utility=all(change["utility"] for change in comparisons),
                                  selected_weight=episode["selections"][method]["weight"])
            if outcomes[method]["success"]!=episode["selections"][method]["test_joint"]:
                raise ValueError("Recomputed joint endpoint differs from the cached endpoint")
        row.update(test_metrics=metrics,changes=changes,outcomes=outcomes,
                   U_minus_before=transition(metrics["before"],metrics["U"]))
        vector=dict(row["U_minus_before"])
        for name,change in changes.items():
            vector.update({f"{name}_{key}":change[key] for key in ("sp_gain","eo_gain","mean_gain","bacc_change")})
        vector.update({f"{method}_joint_success":float(outcomes[method]["success"]) for method in METHODS})
        row["vector"]=vector


def bootstrap_summary(rows, rng, repeats):
    if not rows:
        return dict(n=0,seeds=0,mean={},ci95={},ci_estimable=False,bootstrap_draws=None)
    fields=tuple(rows[0]["vector"])
    blocks=defaultdict(list)
    for row in rows:
        blocks[row["seed"]].append([row["vector"][field] for field in fields])
    sums=np.array([np.sum(block,axis=0) for block in blocks.values()])
    sizes=np.array([len(block) for block in blocks.values()])
    sampled=rng.integers(0,len(blocks),size=(repeats,len(blocks)))
    draws=sums[sampled].sum(axis=1)/sizes[sampled].sum(axis=1)[:,None]
    means=np.mean([[row["vector"][field] for field in fields] for row in rows],axis=0)
    intervals=np.quantile(draws,[.025,.975],axis=0)
    return dict(n=len(rows),seeds=len(blocks),mean=dict(zip(fields,means.tolist())),
                ci95={field:intervals[:,index].tolist() if len(blocks)>=2 else None
                      for index,field in enumerate(fields)},ci_estimable=len(blocks)>=2,
                bootstrap_draws=draws)


def summarize(rows, rng, repeats):
    output={}
    for dataset in DATASETS:
        values=[row for row in rows if row["dataset"]==dataset]
        item=bootstrap_summary(values,rng,repeats)
        item["joint"]={method:dict(n=len(values),success=sum(row["outcomes"][method]["success"] for row in values),
                                   fairness=sum(row["outcomes"][method]["fairness"] for row in values),
                                   utility=sum(row["outcomes"][method]["utility"] for row in values)) for method in METHODS}
        item["Full_Simple_discordance"]={
            "Full_only":sum(row["outcomes"]["Full"]["success"] and not row["outcomes"]["Simple"]["success"] for row in values),
            "Simple_only":sum(row["outcomes"]["Simple"]["success"] and not row["outcomes"]["Full"]["success"] for row in values)}
        output[dataset]=item
    estimable=[name for name in DATASETS if output[name]["n"]]
    insufficient=[name for name in estimable if output[name]["seeds"]<2]
    pooled=dict(estimable_graphs=estimable,complete_panel=len(estimable)==len(DATASETS),
                insufficient_seed_graphs=insufficient,ci_estimable=bool(estimable) and not insufficient,
                mean={},ci95={})
    if estimable:
        fields=tuple(output[estimable[0]]["mean"])
        draws=np.mean([output[name]["bootstrap_draws"] for name in estimable],axis=0)
        interval=np.quantile(draws,[.025,.975],axis=0)
        pooled["mean"]={field:float(np.mean([output[name]["mean"][field] for name in estimable])) for field in fields}
        pooled["ci95"]={field:interval[:,index].tolist() if not insufficient else None
                        for index,field in enumerate(fields)}
    for value in output.values():
        del value["bootstrap_draws"]
    return dict(graphs=output,graph_equal=pooled)


def paired_rows(rows):
    lookup={(row["dataset"],row["seed"],row["request"],row["ratio"]):row for row in rows}
    pairs,missing=[],[]
    for dataset in DATASETS:
        for seed in SEEDS:
            for ratio in RATIOS:
                reference=lookup[(dataset,seed,"random",ratio)]
                for request in REQUESTS[1:]:
                    targeted=lookup[(dataset,seed,request,ratio)]
                    identity=dict(dataset=dataset,seed=seed,request=request,ratio=ratio,
                                  targeted_id=targeted["episode_id"],random_id=reference["episode_id"])
                    if "vector" not in reference or "vector" not in targeted:
                        missing.append(dict(**identity,reason="infeasible_or_missing_snapshot"))
                        continue
                    if targeted["deletion_count"]!=reference["deletion_count"]:
                        raise ValueError("Paired targeted and random deletion counts differ")
                    target=targeted["target_group"]
                    values={field:targeted["vector"][field]-reference["vector"][field] for field in targeted["vector"]}
                    for metric in ("tpr","fpr","ppr"):
                        values[f"target_delta_{metric}"]=values[f"g{target}_delta_{metric}"]
                        values[f"other_delta_{metric}"]=values[f"g{1-target}_delta_{metric}"]
                    # Success/fairness/utility remain the targeted outcome for
                    # descriptive counts. The vector holds paired differences.
                    pairs.append(dict(**identity,vector=values,outcomes=targeted["outcomes"],
                                      target_fraction_positive_deleted=targeted["target_fraction_positive_deleted"],
                                      target_is_audit_lower_tpr=targeted["target_is_audit_lower_tpr"],
                                      target_is_audit_lower_ppr=targeted["target_is_audit_lower_ppr"]))
    return pairs,missing


def number(value,scale=100):
    return "—" if value is None else f"{value*scale:.2f}"


def render(summary):
    lines=["# 群体正例集中删除的配对开发分析", "",
           "五图、每图3个新父模型种子、两种删除比例，随机与两种群体正例集中删除共90设置。同一图/种子/比例共用原模型、分割和删除数量。",
           "集中删除有意改变被删标签构成，估计的是偏置请求模式的总效果，不声称剥离群体、标签和图结构的单独因果作用。",
           "本分析预先固定后才读取完整90条端点，所有条件和分箱均完整报告。它是开发探索，任何有利场景仍须另冻6个新种子确认，论文未改。", "",
           f"完成端点{summary['status']['observed']}/90，可评估{summary['feasible_episodes']}，不可行{len(summary['infeasible'])}，配对{len(summary['paired_rows'])}/60，缺失配对{len(summary['missing_pairs'])}。", "",
           "## 各请求的联合达标与连续效果", "",
           "达标需同时相对U和StableCE，两项硬差距不恶化、平均至少改善0.5pp且BAcc损失最多1pp。收益正值表示差距缩小，BAcc变化负值表示效用下降。", "",
           "| 图 | 请求 | Full达标 | Simple达标 | U-before平均差距变化pp | Full-U收益pp | Full-StableCE收益pp | Full-Simple收益pp | Full-U BAcc变化pp |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for request in REQUESTS:
        for dataset,row in summary["request_summaries"][request]["graphs"].items():
            mean=row["mean"];n=row["n"]
            fields=("delta_mean_gap","Full_vs_U_mean_gain","Full_vs_StableCE_mean_gain","Full_vs_Simple_mean_gain","Full_vs_U_bacc_change")
            lines.append(f"| {dataset} | {request} | {row['joint']['Full']['success']}/{n} | {row['joint']['Simple']['success']}/{n} | "+
                         " | ".join(number(mean.get(field)) for field in fields)+" |")
    lines += ["", "## 指定群体正例删除减随机删除的配对差", "",
              "U变化差为(集中U-before)−(随机U-before)，公平收益差为集中补偿收益−随机补偿收益；联合率差按同一配对的0/1端点作差。", "",
              "| 图 | 请求 | 配对数 | U平均差距变化差pp | Full-U收益差pp | Full-StableCE收益差pp | Full-U BAcc变化差pp | Full联合率差pp |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for request in REQUESTS[1:]:
        for dataset,row in summary["paired_summaries"][request]["graphs"].items():
            mean=row["mean"]
            fields=("delta_mean_gap","Full_vs_U_mean_gain","Full_vs_StableCE_mean_gain","Full_vs_U_bacc_change","Full_joint_success")
            lines.append(f"| {dataset} | {request} | {row['n']} | "+" | ".join(number(mean.get(field)) for field in fields)+" |")
    lines += ["", "## 群体TPR/FPR/正预测率的配对变化", "",
              "下表仍为(集中U-before)−(随机U-before)，目标组与另一组分开。TPR下降可能对应正例覆盖损失，FPR同时变化则提示存在分类阈值或整体打分移动。", "",
              "| 图 | 请求 | 目标TPR变化差pp | 目标FPR变化差pp | 目标正预测率变化差pp | 另一组TPR变化差pp | 另一组FPR变化差pp | 另一组正预测率变化差pp |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for request in REQUESTS[1:]:
        for dataset,row in summary["paired_summaries"][request]["graphs"].items():
            fields=("target_delta_tpr","target_delta_fpr","target_delta_ppr","other_delta_tpr","other_delta_fpr","other_delta_ppr")
            lines.append(f"| {dataset} | {request} | "+" | ".join(number(row['mean'].get(field)) for field in fields)+" |")
    lines += ["", "## 全部固定缺失正例比例分箱", "",
              "比例分母是该组删除前TRAIN正例数。只描述目标请求，四个区间全保留，不筛选最优区间。", "",
              "| 图 | 缺失正例比例 | 设置数 | Full达标 | Simple达标 | Full-U收益pp | Full-StableCE收益pp |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for label,result in summary["missing_positive_bins"].items():
        for dataset,row in result["graphs"].items():
            lines.append(f"| {dataset} | {label} | {row['n']} | {row['joint']['Full']['success']}/{row['n']} | "
                         f"{row['joint']['Simple']['success']}/{row['n']} | {number(row['mean'].get('Full_vs_U_mean_gain'))} | "
                         f"{number(row['mean'].get('Full_vs_StableCE_mean_gain'))} |")
    lines += ["", "## 目标群体当前AUDIT位置", "",
              "低TPR和低正预测率使用补偿前U，不能把补偿后端点用于定义条件。并列单列报告。", "",
              "| 特征 | 类别 | 图 | 设置数 | Full达标 | Simple达标 | Full-U收益pp | Full-StableCE收益pp |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for feature,levels in summary["audit_position_strata"].items():
        for level,result in levels.items():
            for dataset,row in result["graphs"].items():
                lines.append(f"| {feature} | {level} | {dataset} | {row['n']} | {row['joint']['Full']['success']}/{row['n']} | "
                             f"{row['joint']['Simple']['success']}/{row['n']} | {number(row['mean'].get('Full_vs_U_mean_gain'))} | "
                             f"{number(row['mean'].get('Full_vs_StableCE_mean_gain'))} |")
    lines += ["", "## 固定五图等权配对汇总与区间", "",
              "每图按父模型种子分块，保留两个比例及重复使用的随机参照，再对固定五图等权。以下区间只有3个种子块/图，是描述性区间。",
              "任一次级分箱若某图覆盖不到2个父模型种子，该图区间不可估；含该图的局部汇总区间同样不可估，均值及实际覆盖照报。", ""]
    for request,result in summary["paired_summaries"].items():
        pooled=result["graph_equal"]
        lines.append(f"- {request}，完整五图覆盖{pooled['complete_panel']}。")
        for field in ("delta_mean_gap","Full_vs_U_mean_gain","Full_vs_StableCE_mean_gain","Full_vs_Simple_mean_gain","Full_vs_U_bacc_change","Full_joint_success"):
            ci=pooled["ci95"].get(field)
            lines.append(f"  - {field}，{number(pooled['mean'].get(field))}pp，95%区间"+
                         (f"[{number(ci[0])}, {number(ci[1])}]pp。" if ci else "不可估。"))
    lines += ["", "逐组TPR/FPR/正预测率变化、TRAIN/AUDIT前置量、每项SP/EOpp/效用连续效果及分块区间全部保存在summary.json。",
              "不根据任意有利图、组、比例或分箱宣布适用范围。不支持、效用代价、Simple同样有效及缺失比较均须保留。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=DEFAULT_INPUT)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--freeze-plan",action="store_true")
    parser.add_argument("--check-gate",action="store_true")
    args=parser.parse_args()
    root,output=args.input.resolve(),args.output.resolve()
    if args.check_gate:
        print(json.dumps(gate(root),ensure_ascii=False))
        return
    plan=make_plan(root)
    plan_path=output/"plan.json"
    if args.freeze_plan:
        if plan_path.exists() and calibration.read_json(plan_path)!=plan:
            raise ValueError("An existing frozen analysis plan differs; do not overwrite it")
        output.mkdir(parents=True,exist_ok=True)
        if not plan_path.exists():write(plan_path,plan)
        print("Analysis plan frozen without reading any run endpoint, prediction or log")
        return
    if not plan_path.exists() or calibration.read_json(plan_path)!=plan:
        raise ValueError("Freeze this exact analysis plan before any endpoint access")
    status=gate(root)
    if not status["complete"]:
        print(json.dumps(status,ensure_ascii=False))
        raise SystemExit("The complete 90-file gate failed; no contents read")
    # The manifest contains no endpoint but is also protected by the file gate.
    manifest=calibration.read_json(root/"manifest.json")
    protocol=calibration.read_json(PROTOCOL_PATH)
    if (manifest.get("stage")!="develop" or manifest.get("preparation_only")
            or manifest["protocol"]!=protocol or tuple(manifest["datasets"])!=DATASETS
            or tuple(manifest["seeds"])!=SEEDS):
        raise ValueError("Run manifest differs from the fixed development roster")
    rows=load_pre_features(root,protocol)
    membership=output/"pre_features_before_compensation_endpoints.json"
    write(membership,dict(plan_sha256=calibration.sha(plan_path),script_sha256=calibration.sha(__file__),
                          source_manifest_sha256=calibration.sha(root/"manifest.json"),rows=rows))
    membership_sha=calibration.sha(membership)
    attach_endpoints(root,rows)
    feasible=[row for row in rows if "vector" in row]
    paired,missing_pairs=paired_rows(rows)
    rng=np.random.default_rng(plan["statistics"]["bootstrap_seed"])
    repeats=plan["statistics"]["bootstrap_repeats"]
    requests={request:summarize([row for row in feasible if row["request"]==request],rng,repeats) for request in REQUESTS}
    paired_results={request:summarize([row for row in paired if row["request"]==request],rng,repeats) for request in REQUESTS[1:]}
    targeted=[row for row in feasible if row["request"]!="random"]
    bins={label:summarize([row for row in targeted if row["target_positive_fraction_bin"]==label],rng,repeats)
          for label in ("[0,0.25)","[0.25,0.5)","[0.5,0.75)","[0.75,1]")}
    strata={feature:{label:summarize([row for row in targeted if row[feature] is value],rng,repeats)
                    for label,value in (("lower",True),("other",False),("tie",None))}
            for feature in ("target_is_audit_lower_tpr","target_is_audit_lower_ppr")}
    summary=dict(plan=plan,plan_sha256=calibration.sha(plan_path),status=status,
                 pre_features_before_endpoints_sha256=membership_sha,
                 feasible_episodes=len(feasible),infeasible=[row for row in rows if "infeasible" in row],
                 request_summaries=requests,paired_summaries=paired_results,
                 missing_positive_bins=bins,audit_position_strata=strata,
                 missing_pairs=missing_pairs,paired_rows=paired,rows=rows)
    write(output/"summary.json",summary)
    (output/"report.md").write_text(render(summary),encoding="utf-8")
    print(f"Completed fixed development analysis: {len(feasible)} episodes, {len(paired)} paired contrasts")


if __name__=="__main__":
    main()
