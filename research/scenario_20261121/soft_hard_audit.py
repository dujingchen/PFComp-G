"""Fixed-model descriptive decomposition of soft/hard fairness outcomes.

No models, thresholds, lambdas or applicability rules are selected. Each input
batch is read only after its exact prescribed episode count exists. In
particular, reliability confirmation remains protected while incomplete.
"""

import argparse
from pathlib import Path

import numpy as np

import analyze as study


SIGN_TOLERANCE = 1e-10
TARGET_TOLERANCE = 1e-12
SPLITS = ("train", "val", "audit", "test")
METHODS = ("Full", "Simple")
CONTROLS = ("U", "StableCE")
EXPECTED_COUNTS = {"develop": 72, "r2": 96, "r4": 96}
ALLOWED_GRAPHS = {"develop": {"pokec_z", "income", "credit"},
                  "r2": {"rice", "mit"}, "r4": {"princeton", "yale"}}


def compute_metrics(probability, labels, groups, indices):
    p, y, s = probability[indices].astype(np.float64), labels[indices], groups[indices]
    hard = p > .5
    group_all = [s == group for group in (0, 1)]
    group_positive = [mask & (y == 1) for mask in group_all]
    cells = {f"g{g}_y{label}": int(((s == g) & (y == label)).sum())
             for g in (0, 1) for label in (0, 1)}
    if not all(cells.values()):
        raise ValueError("Undefined group/label metric in a completed experiment")
    soft_sp = abs(float(p[group_all[0]].mean()-p[group_all[1]].mean()))
    soft_eo = abs(float(p[group_positive[0]].mean()-p[group_positive[1]].mean()))
    sp = abs(float(hard[group_all[0]].mean()-hard[group_all[1]].mean()))
    eo = abs(float(hard[group_positive[0]].mean()-hard[group_positive[1]].mean()))
    bacc = float((hard[y == 1].mean()+(~hard[y == 0]).mean())/2)
    expected_bacc = float((p[y == 1].mean()+1-p[y == 0].mean())/2)
    return dict(n=len(p),positive_n=int((y==1).sum()),negative_n=int((y==0).sum()),
                min_SY_cell=min(cells.values()),**cells,
                soft_SP=soft_sp,soft_EO=soft_eo,soft_F=soft_sp+soft_eo,
                hard_SP=sp,hard_EO=eo,hard_F=sp+eo,bacc=bacc,expected_bacc=expected_bacc)


def direction(delta):
    return "decrease" if delta < -SIGN_TOLERANCE else ("increase" if delta > SIGN_TOLERANCE else "unchanged")


def compare(candidate, reference, protocol):
    changes = {f"delta_{key}":candidate[key]-reference[key]
               for key in ("soft_F","hard_F","hard_SP","hard_EO","bacc","expected_bacc")}
    sp_gain,eo_gain = -changes["delta_hard_SP"],-changes["delta_hard_EO"]
    fairness = (min(sp_gain,eo_gain)>=-TARGET_TOLERANCE
                and (sp_gain+eo_gain)/2>=protocol["minimum_fairness_gain"]-TARGET_TOLERANCE)
    utility = changes["delta_bacc"]>=-protocol["maximum_bacc_loss"]-TARGET_TOLERANCE
    return dict(**changes,soft_direction=direction(changes["delta_soft_F"]),
                hard_direction=direction(changes["delta_hard_F"]),fairness_pass=fairness,utility_pass=utility,
                mean_hard_gap_gain=(sp_gain+eo_gain)/2,
                one_hard_gap_worsens=min(sp_gain,eo_gain)<-SIGN_TOLERANCE,
                hard_gain_below_target=(sp_gain+eo_gain)/2<protocol["minimum_fairness_gain"]-TARGET_TOLERANCE)


def classify(split_changes):
    train,test = split_changes["train"],split_changes["test"]
    train_down = train["soft_direction"]=="decrease"
    test_soft_down = test["soft_direction"]=="decrease"
    test_hard_down = test["hard_direction"]=="decrease"
    one_worse = test["one_hard_gap_worsens"]
    small = test["hard_gain_below_target"]
    return dict(
        train_soft_down=train_down,test_soft_down=test_soft_down,test_hard_down=test_hard_down,
        pattern=f"{int(train_down)}{int(test_soft_down)}{int(test_hard_down)}",
        train_soft_down_test_soft_not=train_down and not test_soft_down,
        train_soft_down_test_soft_increases=train_down and test["soft_direction"]=="increase",
        train_soft_down_test_soft_unchanged=train_down and test["soft_direction"]=="unchanged",
        test_soft_down_hard_not=test_soft_down and not test_hard_down,
        test_soft_down_hard_increases=test_soft_down and test["hard_direction"]=="increase",
        test_soft_down_hard_unchanged=test_soft_down and test["hard_direction"]=="unchanged",
        train_and_test_soft_down_hard_not=train_down and test_soft_down and not test_hard_down,
        hard_sum_down_one_gap_worsens=test_hard_down and one_worse,
        hard_sum_down_gain_below_target=test_hard_down and small,
        hard_sum_down_both_nonworse_but_small=test_hard_down and not one_worse and small,
        only_utility_failure=test["fairness_pass"] and not test["utility_pass"],
        fairness_failure_utility_ok=not test["fairness_pass"] and test["utility_pass"],
        both_target_conditions_fail=not test["fairness_pass"] and not test["utility_pass"],
        relative_target_success=test["fairness_pass"] and test["utility_pass"],
        expected_bacc_up_hard_bacc_not=(test["delta_expected_bacc"]>SIGN_TOLERANCE
                                      and test["delta_bacc"]<=SIGN_TOLERANCE),
    )


def load_run(name, root):
    paths = sorted((root/"episodes").glob("*/*.json"))
    # Check file count before reading even the run manifest. No partial R4
    # labels, selections, predictions or endpoint records are inspected.
    if len(paths)!=EXPECTED_COUNTS[name]:
        return [],[],[],dict(run=name,observed=len(paths),expected=EXPECTED_COUNTS[name],
                             complete=False,read_content=False)
    manifest = study.read_json(root/"manifest.json")
    if set(manifest["datasets"])!=ALLOWED_GRAPHS[name]:
        raise ValueError(f"Unexpected dataset roster for {name}")
    protocol = manifest["protocol"]
    expected = {(graph,int(seed),request,float(ratio)) for graph in manifest["datasets"]
                for seed in manifest["seeds"] for request in protocol["requests"] for ratio in protocol["ratios"]}
    if len(expected)!=EXPECTED_COUNTS[name]:
        raise ValueError(f"Manifest count does not match expected {name} roster")
    comparisons,classifications,joint_rows = [],[],[]
    seen=set()
    max_metric_error=0.
    for path in paths:
        episode = study.read_json(path)
        key = study.episode_key(episode)
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected or duplicate episode {name}/{key}")
        seen.add(key)
        if "infeasible" in episode:
            raise ValueError("Completed batch includes an infeasible request; report its status explicitly before auditing")
        graph,seed,request,ratio = key
        folder = root/"models"/graph/f"seed_{seed}"/f"{request}_{ratio:g}"
        identity = dict(run=name,dataset=graph,seed=seed,request=request,ratio=ratio,
                        episode_id=f"{name}/{graph}/{seed}/{request}/{ratio:g}")
        with np.load(folder/"predictions.npz") as saved:
            labels,groups = saved["y"],saved["s"]
            keys = ["U","StableCE",episode["selections"]["Full"]["key"],episode["selections"]["Simple"]["key"]]
            measured = {action:{split:compute_metrics(saved[action],labels,groups,saved[split]) for split in SPLITS}
                        for action in keys}
        for action in keys:
            for split in SPLITS:
                cached = episode["actions"][action][split]
                actual = measured[action][split]
                for stored,computed in (("sp","hard_SP"),("eo","hard_EO"),("bacc","bacc")):
                    max_metric_error=max(max_metric_error,abs(cached[stored]-actual[computed]))
        for method in METHODS:
            selection = episode["selections"][method]
            candidate = measured[selection["key"]]
            method_changes={}
            for control in CONTROLS:
                split_changes={split:compare(candidate[split],measured[control][split],protocol) for split in SPLITS}
                method_changes[control]=split_changes
                for split,changes in split_changes.items():
                    comparisons.append(dict(identity,method=method,control=control,split=split,
                                            selected_weight=selection["weight"],**changes,
                                            candidate_soft_F=candidate[split]["soft_F"],
                                            reference_soft_F=measured[control][split]["soft_F"],
                                            candidate_hard_F=candidate[split]["hard_F"],
                                            reference_hard_F=measured[control][split]["hard_F"],
                                            candidate_bacc=candidate[split]["bacc"],
                                            reference_bacc=measured[control][split]["bacc"],
                                            candidate_expected_bacc=candidate[split]["expected_bacc"],
                                            reference_expected_bacc=measured[control][split]["expected_bacc"],
                                            **{field:candidate[split][field] for field in
                                               ("n","positive_n","negative_n","min_SY_cell","g0_y0","g0_y1","g1_y0","g1_y1")}))
                flags=classify(split_changes)
                classifications.append(dict(identity,method=method,control=control,selected_weight=selection["weight"],
                                            **flags,
                                            train_delta_soft_F=split_changes["train"]["delta_soft_F"],
                                            test_delta_soft_F=split_changes["test"]["delta_soft_F"],
                                            test_delta_hard_F=split_changes["test"]["delta_hard_F"],
                                            test_delta_SP=split_changes["test"]["delta_hard_SP"],
                                            test_delta_EO=split_changes["test"]["delta_hard_EO"],
                                            test_delta_bacc=split_changes["test"]["delta_bacc"],
                                            test_delta_expected_bacc=split_changes["test"]["delta_expected_bacc"]))
            fairness_both=all(method_changes[c]["test"]["fairness_pass"] for c in CONTROLS)
            utility_both=all(method_changes[c]["test"]["utility_pass"] for c in CONTROLS)
            success=fairness_both and utility_both
            if success!=selection["test_joint"]:
                raise ValueError(f"Cached joint target disagreement at {identity['episode_id']}/{method}")
            joint_rows.append(dict(identity,method=method,success=success,fairness_both=fairness_both,
                                   utility_both=utility_both,only_utility_failure=fairness_both and not utility_both))
    if seen!=expected or max_metric_error>1e-8:
        raise ValueError(f"Roster or recomputed metric mismatch in {name}: error={max_metric_error}")
    status=dict(run=name,observed=len(seen),expected=len(expected),complete=True,read_content=True,
                source_manifest_sha256=study.file_sha(root/"manifest.json"),max_hard_metric_replay_error=max_metric_error)
    return comparisons,classifications,joint_rows,status


def summarize(classifications,comparisons,joint):
    groups=[]
    numeric=("train_delta_soft_F","test_delta_soft_F","test_delta_hard_F","test_delta_SP",
             "test_delta_EO","test_delta_bacc","test_delta_expected_bacc")
    for (run,graph,method,control),rows in study.grouped(classifications,("run","dataset","method","control")).items():
        flag_keys=[key for key,value in rows[0].items() if isinstance(value,bool)]
        flags={key:sum(row[key] for row in rows) for key in flag_keys}
        patterns={f"{i:03b}":sum(row["pattern"]==f"{i:03b}" for row in rows) for i in range(8)}
        assert sum(patterns.values())==len(rows)
        supports={}
        selected=[r for r in comparisons if (r["run"],r["dataset"],r["method"],r["control"])==(run,graph,method,control)]
        for split in SPLITS:
            values=[r for r in selected if r["split"]==split]
            supports[split]={field:dict(minimum=min(r[field] for r in values),maximum=max(r[field] for r in values))
                             for field in ("n","positive_n","negative_n","min_SY_cell")}
        groups.append(dict(run=run,dataset=graph,method=method,control=control,n=len(rows),
                           base_seeds=len({r["seed"] for r in rows}),flags=flags,patterns=patterns,
                           means={key:study.mean_value(row[key] for row in rows) for key in numeric},supports=supports))
    joint_groups=[]
    for (run,graph,method),rows in study.grouped(joint,("run","dataset","method")).items():
        joint_groups.append(dict(run=run,dataset=graph,method=method,n=len(rows),
                                 success=sum(r["success"] for r in rows),
                                 fairness_both=sum(r["fairness_both"] for r in rows),
                                 utility_both=sum(r["utility_both"] for r in rows),
                                 only_utility_failure=sum(r["only_utility_failure"] for r in rows)))
    return groups,joint_groups


def render(summary):
    lines=["# 固定补偿结果的软硬公平分解", "",
           "本报告沿用各设置原VAL选择的Full/Simple，未重新选模型、λ或阈值。仅在完整文件数达到预列总数后读取对应批次。",
           "soft F为两项概率均值差的绝对值之和，hard F为SP+EOpp。符号变化容差1e-10，既定达标门槛容差1e-12。",
           "下降表示候选值比对照低。相对StableCE的训练软差更低是两种调整的比较，不能自动解释为相对U的优化下降。",
           "期望BAcc=.5×(正类平均p+1−负类平均p)，仅描述概率行为，未用作新的效用或公平成功目标。",
           "以下是结果分解，未定位因果来源。多个删除请求共享原模型，计数不当作独立图样本推断。", "",
           "## 批次完整性", "",
           "| 批次 | 完整记录 | 是否读取内容 | 硬指标重算最大误差 |", "|---|---:|---|---:|"]
    for status in summary["runs"]:
        lines.append("| "+" | ".join([status["run"],f"{status['observed']}/{status['expected']}",
                     "是" if status["read_content"] else "尚未读取",str(status.get("max_hard_metric_replay_error","—"))])+" |")
    lines += ["", "## 训练软、测试软、测试硬的变化", "",
              "| 批次 | 图 | 方法 | 对照 | n | 训练soft下降 | 测试soft下降 | 测试hard总和下降 |",
              "|---|---|---|---|---:|---:|---:|---:|"]
    for row in summary["groups"]:
        f=row["flags"]
        lines.append("| "+" | ".join([row["run"],row["dataset"],row["method"],row["control"],str(row["n"])]
                     +[str(f[k]) for k in ("train_soft_down","test_soft_down","test_hard_down")])+" |")
    lines += ["", "## 两种不同的软硬失配", "",
              "分母分别为训练soft下降数和测试soft下降数。括号细分不降中的反向增加/持平，避免把持平称作反向。", "",
              "| 批次 | 图 | 方法 | 对照 | 训练soft降但测试soft不降 / 训练降 | 其中测试soft增加/持平 | 测试soft降但hard不降 / 测试soft降 | 其中hard增加/持平 |",
              "|---|---|---|---|---:|---|---:|---|"]
    for row in summary["groups"]:
        f=row["flags"]
        lines.append("| "+" | ".join([row["run"],row["dataset"],row["method"],row["control"],
                     f"{f['train_soft_down_test_soft_not']}/{f['train_soft_down']}",
                     f"{f['train_soft_down_test_soft_increases']} / {f['train_soft_down_test_soft_unchanged']}",
                     f"{f['test_soft_down_hard_not']}/{f['test_soft_down']}",
                     f"{f['test_soft_down_hard_increases']} / {f['test_soft_down_hard_unchanged']}"])+" |")
    lines += ["", "## 硬指标总和改善后仍未达标的情况", "",
              "单项恶化与幅度不足两列可以重叠。『双项均不恶化但幅度小』进一步排除了单项反向。",
              "仅效用失败表示相对当前对照的公平门槛已全部通过；它不等同于公平无效。", "",
              "| 批次 | 图 | 方法 | 对照 | hard总和降 | 其中单项恶化 | 其中平均幅度<.5pp | 双项均不恶化但幅度小 | 仅效用失败 | 达标 |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    keys=("test_hard_down","hard_sum_down_one_gap_worsens","hard_sum_down_gain_below_target",
          "hard_sum_down_both_nonworse_but_small","only_utility_failure","relative_target_success")
    for row in summary["groups"]:
        lines.append("| "+" | ".join([row["run"],row["dataset"],row["method"],row["control"]]
                     +[str(row["flags"][key]) for key in keys])+" |")
    lines += ["", "## 均值变化", "",
              "候选减对照，单位百分点。soft/hard F为两项差距之和，公平目标要求的是平均差距改善量。", "",
              "| 批次 | 图 | 方法 | 对照 | Δ训练soft F | Δ测试soft F | Δ测试hard F | ΔSP | ΔEOpp | ΔBAcc | Δ期望BAcc |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["groups"]:
        lines.append("| "+" | ".join([row["run"],row["dataset"],row["method"],row["control"]]
                     +[study.display(row["means"][key],100,3) for key in
                       ("train_delta_soft_F","test_delta_soft_F","test_delta_hard_F","test_delta_SP",
                        "test_delta_EO","test_delta_bacc","test_delta_expected_bacc")])+" |")
    lines += ["", "## 相对两个对照的最终联合情况", "",
              "| 批次 | 图 | 方法 | 联合达标 | 对两者公平通过 | 对两者效用通过 | 仅效用失败 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in summary["joint_groups"]:
        lines.append("| "+" | ".join([row["run"],row["dataset"],row["method"],f"{row['success']}/{row['n']}",
                     str(row["fairness_both"]),str(row["utility_both"]),str(row["only_utility_failure"])])+" |")
    lines += ["", "各split的节点/正负类/最小四格支持范围及8种软硬方向组合完整计数见summary.json。",
              "逐请求分类见classification.csv，各split概率/离散指标及期望BAcc见comparisons.csv。",
              "本报告没有为概率任务定义新的适用场景，也没有修改原公平目标或冻结源码。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=Path(__file__).resolve().parents[2]/"local_archive/scenario_20261121")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    base=args.base.resolve()
    output=(args.output or base/"soft_hard_audit").resolve()
    paths={"develop":base/"develop_v1","r2":base/"confirmation_prepared","r4":base/"reliability_confirmation"}
    comparisons,classifications,joint,statuses=[],[],[],[]
    for name,root in paths.items():
        c,f,j,status=load_run(name,root)
        comparisons.extend(c);classifications.extend(f);joint.extend(j);statuses.append(status)
    groups,joint_groups=summarize(classifications,comparisons,joint)
    summary=dict(result_decomposition_only=True,sign_tolerance=SIGN_TOLERANCE,target_tolerance=TARGET_TOLERANCE,
                 runs=statuses,all_requested_batches_complete=all(r["complete"] for r in statuses),
                 groups=groups,joint_groups=joint_groups)
    output.mkdir(parents=True,exist_ok=True)
    study.write_json(output/"summary.json",summary)
    study.save_csv(output/"comparisons.csv",comparisons)
    study.save_csv(output/"classification.csv",classifications)
    study.save_csv(output/"joint_outcomes.csv",joint)
    (output/"report.md").write_text(render(summary),encoding="utf-8")
    print(f"Soft/hard audit complete for {sum(r['observed'] for r in statuses if r['complete'])} fixed-model settings")


if __name__=="__main__":
    main()
