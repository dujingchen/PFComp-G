"""Third development exploration using only the 72 previously completed requests.

All preconditions are computed and saved before the existing Full/Simple test
endpoints are attached. New-graph confirmation inputs are explicitly rejected.
Parameter gradients, when requested, run on CPU using cached unlearned models.
"""

import argparse
import copy
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import analyze as study


PLAN = {
    "hypothesis_round": 3,
    "status": "prespecified_small_development_exploration_not_confirmation",
    "allowed_graphs": ["pokec_z", "income", "credit"],
    "basic_population": {"min_SY_cell": 40, "minimum_group_auc": .6, "audit_mean_gap": .005},
    "fixed_gradient_weight": .5,
    "boundary_band": .05,
    "minimum_boundary_nodes_each_split": 10,
    "candidates": [
        {"id": "direction", "description": "TRAIN/AUDIT soft and hard SP/EO differences have the same nonzero sign, all favoring the same group."},
        {"id": "parameter_gradient_dominance", "description": "Direction condition plus lambda=.5 times TRAIN parameter fairness-gradient norm at least CE-gradient norm."},
        {"id": "parameter_adam_descent", "description": "Direction condition plus the initial Adam update direction at lambda=.5 predicts lower AUDIT soft fairness and nonincreasing TRAIN CE."},
        {"id": "boundary_label_composition", "description": "Direction condition plus promoting the U AUDIT low-TPR group's negative predictions within .05 of the boundary has nonnegative global BAcc change in both TRAIN and AUDIT. Each split needs at least 10 such nodes."},
    ],
    "feature_access": "Unlearned U, retained TRAIN/AUDIT labels and group identity. No Full trajectory, validation-selected weight or TEST outcome enters the features.",
    "gradient_interpretation": "Parameter gradients are initial-state local diagnostics. Logit gradients are reported separately and cannot substitute for parameter gradients. Adam first-step derivatives do not guarantee 200-step performance.",
    "comparison": "Per graph, supported condition-positive versus condition-negative; report unestimable diagnostics separately. At least 4 settings and 2 original-model seeds per side for graph-equal aggregation. No cutoff search or winning-rule selection.",
    "confirmation_exclusion": "Never open Rice/MIT predictions, models or endpoints in this script.",
}


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def split_features(probability, labels, groups, ids):
    p, y, s = probability[ids], labels[ids], groups[ids]
    hard = p > .5
    counts, aucs, means = {}, [], {}
    for group in (0, 1):
        for label in (0, 1):
            cell = (s == group) & (y == label)
            counts[f"{group}{label}"] = int(cell.sum())
            means[f"{group}{label}"] = float(p[cell].mean()) if cell.any() else None
        members = s == group
        aucs.append(float(roc_auc_score(y[members], p[members]))
                    if len(np.unique(y[members])) == 2 else None)
    g0, g1 = s == 0, s == 1
    pos0, pos1 = g0 & (y == 1), g1 & (y == 1)
    signed = dict(soft_sp=float(p[g0].mean() - p[g1].mean()),
                  soft_eo=float(p[pos0].mean() - p[pos1].mean()),
                  hard_sp=float(hard[g0].mean() - hard[g1].mean()),
                  hard_eo=float(hard[pos0].mean() - hard[pos1].mean()))
    return dict(min_cell=min(counts.values()), group_auc_min=min(aucs) if None not in aucs else None,
                label_means=means, counts=counts, **signed)


def logit_gradients(probability, labels, groups):
    """Exact gradients in scalar logit-margin space, without the model Jacobian."""
    p, y, s = probability, labels, groups
    d_sp = p[s == 0].mean() - p[s == 1].mean()
    d_eo = p[(s == 0) & (y == 1)].mean() - p[(s == 1) & (y == 1)].mean()
    coefficients = np.zeros(len(p))
    for group, sign in ((0, 1), (1, -1)):
        members = s == group
        positive = members & (y == 1)
        coefficients[members] += np.sign(d_sp) * sign / members.sum()
        coefficients[positive] += np.sign(d_eo) * sign / positive.sum()
    fairness = coefficients * p * (1 - p)
    classification = (p - y) / len(p)
    fnorm, cnorm = np.linalg.norm(fairness), np.linalg.norm(classification)
    dot = float(np.dot(fairness, classification))
    return dict(logit_fair_ce_cosine=safe_rate(dot, fnorm * cnorm),
                logit_weighted_fair_ce_norm_ratio=safe_rate(.5 * fnorm, cnorm),
                logit_critical_fair_weight=max(0., -dot / fnorm ** 2) if fnorm else None)


def score_features(saved):
    p, y, s = (saved[name] for name in ("U", "y", "s"))
    splits = {split: split_features(p, y, s, saved[split]) for split in ("train", "audit")}
    train, audit = splits["train"], splits["audit"]
    signed = [value[key] for value in splits.values() for key in ("soft_sp", "soft_eo", "hard_sp", "hard_eo")]
    same_direction = all(value > 0 for value in signed) or all(value < 0 for value in signed)
    target = 0 if audit["hard_eo"] < 0 else (1 if audit["hard_eo"] > 0 else None)
    auc_values=[train["group_auc_min"],audit["group_auc_min"]]
    min_auc=min(auc_values) if None not in auc_values else None
    gap = (abs(audit["hard_sp"]) + abs(audit["hard_eo"])) / 2
    basic = min(train["min_cell"], audit["min_cell"]) >= 40 and min_auc is not None and min_auc >= .6 and gap >= .005
    result = dict(direction=same_direction, basic=basic, min_cell=min(train["min_cell"],audit["min_cell"]),
                  min_group_auc=min_auc,audit_headroom=gap,audit_low_tpr_group=target)
    for split, values in splits.items():
        result.update({f"{split}_{key}": values[key] for key in ("soft_sp","soft_eo","hard_sp","hard_eo")})
        for label in (0,1):
            if target is not None:
                low,other=values["label_means"][f"{target}{label}"],values["label_means"][f"{1-target}{label}"]
                result[f"{split}_other_minus_low_score_y{label}"]=other-low
        ids=saved[split]
        if target is None:
            result[f"{split}_boundary_n"]=0
            result[f"{split}_boundary_bacc_potential"]=None
            continue
        boundary=ids[(s[ids]==target)&(p[ids]>=.45)&(p[ids]<=.5)]
        positive_count=int((y[boundary]==1).sum())
        negative_count=int((y[boundary]==0).sum())
        overall_positive=int((y[ids]==1).sum())
        overall_negative=int((y[ids]==0).sum())
        result[f"{split}_boundary_n"]=len(boundary)
        result[f"{split}_boundary_positive_fraction"]=safe_rate(positive_count,len(boundary))
        result[f"{split}_baseline_label_prevalence"]=float(y[ids].mean())
        result[f"{split}_boundary_bacc_potential"]=(positive_count/overall_positive-negative_count/overall_negative)/2
    train_ids=saved["train"]
    result.update(logit_gradients(p[train_ids],y[train_ids],s[train_ids]))
    result["boundary_estimable"]=all(result[f"{split}_boundary_n"]>=10 for split in ("train","audit"))
    result["boundary_nonnegative"]=result["boundary_estimable"] and all(
        result[f"{split}_boundary_bacc_potential"]>=0 for split in ("train","audit"))
    return result


def load_cpu_dependencies(backend_folder):
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0,str(backend_folder))
    import native_backend as native
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"applicability_20261109"))
    import run as common
    return torch,native,common


def parameter_features(episode, root, graph, dependencies):
    torch,native,common=dependencies
    name,seed,request,ratio=episode
    folder=root/"models"/name/f"seed_{seed}"/f"{request}_{ratio:g}"
    if not (folder/"GNNDelete.pt").is_file():
        raise ValueError("Missing cached U; CPU exploration is forbidden from training a replacement")
    split_file=folder.parent/"splits.npz"
    with np.load(split_file) as saved:
        split={key:saved[key] for key in saved.files}
    deleted=np.load(folder/"deleted.npy")
    x=torch.as_tensor(graph["x"],device="cpu")
    edge=torch.as_tensor(np.stack((graph["row"],graph["col"])),device="cpu")
    ids=torch.as_tensor(deleted,device="cpu")
    removed=torch.isin(edge[0],ids)|torch.isin(edge[1],ids)
    args=copy.deepcopy(native.DEFAULTS)
    args.update(base_model="GCN",hidden_dim=64,out_dim=2)
    context=dict(x=x,y=torch.as_tensor(graph["y"],device="cpu").long(),
                 s=torch.as_tensor(graph["s"],device="cpu").long(),edge=edge,redge=edge[:,~removed],
                 df=removed,deleted=deleted,folder=folder,args=args,sp=split,
                 retain=np.setdiff1d(split["train"],deleted))
    # The checkpoint guard above ensures native.unlearn takes its load-only path.
    model=native.unlearn(context,"GNNDelete")
    model,fields,error=common.compact(native,model,context)
    kept=np.setdiff1d(np.arange(len(x)),deleted)
    fields["indices"]["audit"]=torch.as_tensor(np.searchsorted(kept,split["audit"]),device="cpu")
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.eval()
    parameters=tuple(model.parameters())
    logits=model(fields["x"],fields["edge"])
    probability=logits.softmax(1)[:,1]
    train=fields["indices"]["train"]
    classification=torch.nn.functional.cross_entropy(logits[train],fields["y"][train])
    train_fair=common.gaps(probability,common.group_indices(fields,"train")).abs().sum()
    audit_fair=common.gaps(probability,common.group_indices(fields,"audit")).abs().sum()

    def gradient(loss,retain):
        values=torch.autograd.grad(loss,parameters,retain_graph=retain,allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if value is None else value).detach().flatten()
                          for p,value in zip(parameters,values)])

    ce=gradient(classification,True)
    fair=gradient(train_fair,True)
    audit=gradient(audit_fair,False)
    ce_norm,fair_norm,audit_norm=(float(v.norm()) for v in (ce,fair,audit))
    dot=float(ce@fair)
    total=ce+.5*fair
    adam_direction=total/(total.abs()+1e-8)
    result=dict(parameter_gradient_available=True,cpu_compaction_error=error,
                parameter_fair_ce_cosine=safe_rate(dot,ce_norm*fair_norm),
                parameter_train_audit_fair_cosine=safe_rate(float(fair@audit),fair_norm*audit_norm),
                parameter_weighted_fair_ce_norm_ratio=safe_rate(.5*fair_norm,ce_norm),
                parameter_critical_fair_weight=max(0.,-dot/fair_norm**2) if fair_norm else None,
                parameter_raw_train_fair_descent_dot=float(fair@total),
                parameter_raw_audit_fair_descent_dot=float(audit@total),
                parameter_adam_audit_fair_descent_dot=float(audit@adam_direction),
                parameter_adam_train_ce_descent_dot=float(ce@adam_direction))
    with np.load(folder/"predictions.npz") as saved:
        result["cpu_U_probability_error"]=float(np.max(np.abs(probability.detach().numpy()-saved["U"])))
    if result["cpu_U_probability_error"]>1e-4:
        raise ValueError(f"CPU model replay differs from cached U: {result['cpu_U_probability_error']}")
    return result


def memberships(row):
    basic=row["basic"]
    gradient_available=row.get("parameter_gradient_available",False)
    return {
        "direction": (basic,bool(row["direction"])),
        "parameter_gradient_dominance": (basic and gradient_available,
            row["direction"] and study.finite(row.get("parameter_weighted_fair_ce_norm_ratio"))
            and row["parameter_weighted_fair_ce_norm_ratio"]>=1),
        "parameter_adam_descent": (basic and gradient_available,
            row["direction"] and row.get("parameter_adam_audit_fair_descent_dot",0)>0
            and row.get("parameter_adam_train_ce_descent_dot",-1)>=0),
        "boundary_label_composition": (basic and row["boundary_estimable"],
            row["direction"] and row["boundary_nonnegative"]),
    }


def attach_endpoints(root,features,protocol):
    output=[]
    for row in features:
        path=root/"episodes"/row["dataset"]/f"{row['seed']}_{row['request']}_{row['ratio']:g}.json"
        episode=study.read_json(path)
        for method in ("Full","Simple"):
            selected=episode["selections"][method]
            candidate=episode["actions"][selected["key"]]["test"]
            comparisons={control:study.outcome(candidate,episode["actions"][control]["test"],protocol)
                         for control in ("U","StableCE")}
            success=all(c["fairness_pass"] and c["utility_pass"] for c in comparisons.values())
            if success!=selected["test_joint"]:
                raise ValueError("Outcome disagreement")
            record=dict(row,method=method,success=success,
                        selected_weight=selected["weight"],
                        fairness_pass=all(c["fairness_pass"] for c in comparisons.values()),
                        utility_pass=all(c["utility_pass"] for c in comparisons.values()))
            for control,comparison in comparisons.items():
                record.update({f"{key}_{control}":comparison[key]
                               for key in ("sp_gain","eo_gain","fair_gain","bacc_change")})
            output.append(record)
    return output


def summarize(rows,repeats):
    results=[]
    for candidate in PLAN["candidates"]:
        key=candidate["id"]
        for method in ("Full","Simple"):
            method_rows=[row for row in rows if row["method"]==method]
            graph_results=[]
            all_marked=[]
            for (graph,),values in study.grouped(method_rows,("dataset",)).items():
                marked=[]
                for row in values:
                    estimable,positive=memberships(row)[key]
                    if estimable:
                        marked.append(dict(row,condition=bool(positive)))
                inside=[r for r in marked if r["condition"]]
                outside=[r for r in marked if not r["condition"]]
                informative=(len(inside)>=4 and len(outside)>=4
                             and len({r["seed"] for r in inside})>=2
                             and len({r["seed"] for r in outside})>=2)
                graph_results.append(dict(dataset=graph,total=len(values),unestimable=len(values)-len(marked),
                                           basic_ineligible=sum(not r["basic"] for r in values),
                                           diagnostic_unestimable=sum(r["basic"] for r in values)-len(marked),
                                           inside=study.counts(inside),outside=study.counts(outside),informative=informative,
                                           selected_weight_distribution={
                                               side:{str(weight):sum(r["selected_weight"]==weight for r in side_rows)
                                                     for weight in (.05,.125,.5)}
                                               for side,side_rows in (("inside",inside),("outside",outside))}))
                if informative:
                    all_marked.extend(marked)
            results.append(dict(candidate=key,method=method,graphs=graph_results,
                                 graph_equal_contrast=study.bootstrap_effect(all_marked,"condition",repeats)))
    return results


def render(summary):
    lines=["# 第三轮开发机制探索", "",
           "本报告只读取72个既有开发请求，未读取Rice/MIT任何模型或端点。4个候选的定义在计算前固定，",
           "候选特征和成员表先于Full/Simple终点评价写盘。本轮是开发探索，不选择或宣称已确认适用场景。", "",
           "参数梯度在CPU上回放U计算。logit梯度单列，未将分数空间梯度冒充参数梯度。",
           "梯度主导性统一使用参考λ=.5，实际候选的VAL选择可能取不同λ，分布另列，不能将参考梯度当作实际轨迹。",
           "Adam方向是起点的局部一阶诊断，不能保证200步后收益。边界标签条件用固定0.45–0.5区间，",
           "计算把低TPR组该区间节点判正时的全体BAcc变化，两个观测集合均须非负。", "",
           "## 条件内外结果", "",
           "| 候选 | 方法 | 图 | 条件内达标 | 条件外达标 | 基础不符 / 诊断支持不足 | 图内支持充分 |",
           "|---|---|---|---:|---:|---:|---|"]
    for result in summary["results"]:
        for graph in result["graphs"]:
            a,b=graph["inside"],graph["outside"]
            lines.append("| "+" | ".join([result["candidate"],result["method"],graph["dataset"],
                         f"{a['success']}/{a['n']}",f"{b['success']}/{b['n']}",
                         f"{graph['basic_ineligible']} / {graph['diagnostic_unestimable']}",
                         "是" if graph["informative"] else "不足"])+" |")
    lines += ["", "## 实际VAL选择的公平权重", "",
              "下表只描述终点评价时的Full配置，不参与前置成员定义。每个三元组依次为λ=.05/.125/.5的设置数。", "",
              "| 候选 | 图 | 条件内权重分布 | 条件外权重分布 |", "|---|---|---|---|"]
    for result in summary["results"]:
        if result["method"]!="Full":
            continue
        for graph in result["graphs"]:
            distribution=graph["selected_weight_distribution"]
            inside=" / ".join(str(distribution["inside"][str(w)]) for w in (.05,.125,.5))
            outside=" / ".join(str(distribution["outside"][str(w)]) for w in (.05,.125,.5))
            lines.append("| "+" | ".join([result["candidate"],graph["dataset"],inside,outside])+" |")
    lines += ["", "## 按图与Full终点的连续特征", "",
              "本节使用开发终点做描述，不能当作独立确认或反向调整阈值。", "",
              "| 图 | Full达标 | n | 参数公平/CE范数比(λ=.5) | 参数梯度余弦 | 训练/审查公平梯度余弦 | AUDIT边界正类比例 | AUDIT边界BAcc潜在变化pp |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    full=[row for row in summary["rows"] if row["method"]=="Full"]
    for (graph,success),rows in study.grouped(full,("dataset","success")).items():
        keys=("parameter_weighted_fair_ce_norm_ratio","parameter_fair_ce_cosine", "parameter_train_audit_fair_cosine",
              "audit_boundary_positive_fraction","audit_boundary_bacc_potential")
        means=[study.mean_value(row.get(key) for row in rows) for key in keys]
        lines.append("| "+" | ".join([graph,"是" if success else "否",str(len(rows))]
                     +[study.display(value,100 if i==4 else 1,3) for i,value in enumerate(means)])+" |")
    lines += ["", "模型回放和特征可用性、成员表及逐请求结果见JSON/CSV。",
              "每个原模型种子衍生8个相关请求设置。仅条件内外各至少4个请求且各覆盖2种子时作图等权描述性区间。",
              "图间标签率、起点差距和训练质量仍可能混杂，不能根据这3张开发图推出普遍使用规则。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--parameter-gradients",action="store_true")
    parser.add_argument("--bootstrap",type=int,default=2000)
    args=parser.parse_args()
    root,output=args.input.resolve(),args.output.resolve()
    manifest=study.read_json(root/"manifest.json")
    if manifest["stage"]!="develop" or set(manifest["datasets"])!=set(PLAN["allowed_graphs"]):
        raise ValueError("This exploration only accepts the original three-graph development batch")
    output.mkdir(parents=True,exist_ok=True)
    study.write_json(output/"exploration_plan_before_endpoints.json",PLAN)
    protocol=manifest["protocol"]
    if set(protocol["development_graphs"])!=set(PLAN["allowed_graphs"]):
        raise ValueError("Unexpected graphs in development roster")
    expected=study.expected_keys(protocol,"develop")
    dependencies=None
    if args.parameter_gradients:
        dependencies=load_cpu_dependencies(Path(protocol["backend_folder"]))
        gradient_source=inspect.getsource(parameter_features).encode("utf-8")
        gradient_source+=Path(dependencies[1].__file__).read_bytes()+Path(dependencies[2].__file__).read_bytes()
        gradient_source+=dependencies[0].__version__.encode("utf-8")
        gradient_source_sha=hashlib.sha256(gradient_source).hexdigest()
    graph_cache={}
    cache_path=output/"parameter_gradient_cache.json"
    cache=study.read_json(cache_path) if cache_path.is_file() else {}
    rows=[]
    for episode in sorted(expected):
        graph,seed,request,ratio=episode
        folder=root/"models"/graph/f"seed_{seed}"/f"{request}_{ratio:g}"
        snapshot=folder/"predictions.npz"
        with np.load(snapshot) as saved:
            values=score_features(saved)
        identity=dict(dataset=graph,seed=seed,request=request,ratio=ratio,
                      episode_id=f"{graph}/{seed}/{request}/{ratio:g}")
        if dependencies:
            if graph not in graph_cache:
                with np.load(protocol["graph_inputs"][graph]) as saved:
                    graph_cache[graph]={key:saved[key] for key in saved.files}
            model_hash=study.file_sha(folder/"GNNDelete.pt")
            data_hash=hashlib.sha256((study.file_sha(Path(protocol["graph_inputs"][graph]))
                                     +study.file_sha(folder/"deleted.npy")
                                     +study.file_sha(folder.parent/"splits.npz")
                                     +study.file_sha(snapshot)).encode("ascii")).hexdigest()
            key=identity["episode_id"]
            stored=cache.get(key)
            if (stored is None or stored["model_sha256"]!=model_hash
                    or stored.get("gradient_source_sha256")!=gradient_source_sha
                    or stored.get("data_sha256")!=data_hash):
                values.update(parameter_features(episode,root,graph_cache[graph],dependencies))
                cache[key]=dict(model_sha256=model_hash,gradient_source_sha256=gradient_source_sha,
                               data_sha256=data_hash,values={k:v for k,v in values.items()
                                   if k.startswith(("parameter_","cpu_"))})
                study.write_json(cache_path,cache)
            else:
                values.update(stored["values"])
        else:
            values["parameter_gradient_available"]=False
        rows.append(dict(identity,**values))
        print(f"FEATURES {len(rows)}/{len(expected)} {identity['episode_id']}",flush=True)
    feature_path=output/"features_before_endpoints.json"
    study.write_json(feature_path,dict(plan=PLAN,source_manifest_sha256=study.file_sha(root/"manifest.json"),
                                       script_sha256=study.file_sha(__file__),rows=rows,
                                       memberships={r["episode_id"]:memberships(r) for r in rows}))
    evaluated=attach_endpoints(root,rows,protocol)
    summary=dict(development_only=True,plan=PLAN,features_before_endpoints_sha256=study.file_sha(feature_path),
                 results=summarize(evaluated,args.bootstrap),rows=evaluated)
    study.write_json(output/"summary.json",summary)
    study.save_csv(output/"records.csv",evaluated)
    (output/"report.md").write_text(render(summary),encoding="utf-8")
    print(f"Exploration complete: {len(rows)} old development requests; confirmation untouched.")


if __name__=="__main__":
    main()
