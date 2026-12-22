"""Development-only sensitive-group recovery probe on cached unlearned models.

The primary probe fits StandardScaler and fixed logistic regression on retained
TRAIN, then evaluates the original S=1 probability on AUDIT. Raw-representation
logistic regression is a prespecified descriptive comparison. No confirmation
input is accepted and no PFComp-G model is fitted or changed.
"""

import argparse
import copy
import hashlib
import inspect
from pathlib import Path
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import analyze as study
import exploration_round3 as cpu_support


PLAN = {
    "stage": "development_exploration_only",
    "hypothesis": "Stable group information in U's retained-node representation may allow group-blind parameter tuning to realize some of the group-aware score corrections identified by the old R2 diagnostic.",
    "allowed_graphs": ["pokec_z", "income", "credit"],
    "representation": "ReLU(x1), where GCNDelete.return_all_emb=True returns the first deletion layer output x1 and final logits. This is the 64-dimensional representation passed to the last graph convolution.",
    "primary_probe": "StandardScaler fitted on retained TRAIN only, followed by LogisticRegression(C=1, class_weight='balanced', max_iter=1000, solver='lbfgs').",
    "secondary_probe": "The same fixed LogisticRegression on raw ReLU(x1), reported descriptively. Never choose raw versus scaled after seeing endpoints.",
    "orientation": "S=1 is the positive label. Use the fitted class-1 probability on AUDIT without flipping AUC or reorienting the probe.",
    "primary_strong_recovery_auc": .8,
    "descriptive_sensitivity_auc": .7,
    "diagnostic_join": "Reuse calibration_develop/diagnostics_before_endpoints.json membership. Do not refit a group threshold or modify the failed R2 rule.",
    "comparisons": ["Strong S recovery alone within supported settings", "Old R2 alone", "Old R2 AND strong S recovery", "Strong versus weak S recovery restricted to R2-positive settings"],
    "feature_roles": "Hidden representations, TRAIN group labels for fitting, and AUDIT group labels for the fixed probe AUC. Full/Simple test outcomes are attached only after the complete probe member table is saved.",
    "confounding_and_scope": "Group recovery is neither sufficient for fairness improvement nor proof that Full exceeds Simple. This new exploration does not invalidate the negative independent R2 result or establish a new confirmed scene.",
    "model_updates": "CPU inference and probe fitting only. No GNN training, GPU execution or manuscript changes.",
}


def load_hidden(key, root, graph, dependencies):
    torch, native, common = dependencies
    dataset, seed, request, ratio = key
    folder = root / "models" / dataset / f"seed_{seed}" / f"{request}_{ratio:g}"
    if not (folder / "GNNDelete.pt").is_file():
        raise ValueError("A cached U checkpoint is required; this probe cannot train one")
    with np.load(folder.parent / "splits.npz") as saved:
        split = {name: saved[name] for name in saved.files}
    deleted = np.load(folder / "deleted.npy")
    edge = torch.as_tensor(np.stack((graph["row"], graph["col"])), device="cpu")
    ids = torch.as_tensor(deleted, device="cpu")
    removed = torch.isin(edge[0], ids) | torch.isin(edge[1], ids)
    args = copy.deepcopy(native.DEFAULTS)
    args.update(base_model="GCN", hidden_dim=64, out_dim=2)
    context = dict(
        x=torch.as_tensor(graph["x"], device="cpu"),
        y=torch.as_tensor(graph["y"], device="cpu").long(),
        s=torch.as_tensor(graph["s"], device="cpu").long(), edge=edge, redge=edge[:, ~removed],
        deleted=deleted, df=removed, folder=folder, args=args, sp=split,
        retain=np.setdiff1d(split["train"], deleted),
    )
    model = native.unlearn(context, "GNNDelete")
    model, fields, compact_error = common.compact(native, model, context)
    model.eval()
    with torch.no_grad():
        first, logits = model(fields["x"], fields["edge"], return_all_emb=True)
        hidden = torch.relu(first).numpy().copy()
        probabilities = logits.softmax(1)[:, 1].numpy()
    with np.load(folder / "predictions.npz") as saved:
        error = float(np.max(np.abs(probabilities - saved["U"])))
        if error > 1e-4:
            raise ValueError(f"CPU U replay differs from snapshot: {error}")
        assert np.array_equal(fields["s"].numpy(), saved["s"])
        assert np.array_equal(fields["indices"]["train"].numpy(), saved["train"])
        train, audit, groups = saved["train"], saved["audit"], saved["s"]
    if np.intersect1d(train, audit).size:
        raise ValueError("Probe TRAIN and AUDIT overlap")
    return hidden, groups, train, audit, dict(cpu_U_probability_error=error, cpu_compaction_error=compact_error)


def fit_probe(hidden, groups, train, audit, scaled):
    train_x, audit_x = hidden[train], hidden[audit]
    constant_dimensions = int((train_x.var(axis=0) == 0).sum())
    if scaled:
        scaler = StandardScaler()
        train_x = scaler.fit_transform(train_x)
        audit_x = scaler.transform(audit_x)
    model = LogisticRegression(C=1., class_weight="balanced", max_iter=1000, solver="lbfgs")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train_x, groups[train])
    if model.classes_.tolist() != [0, 1]:
        raise ValueError("Probe orientation requires both original group labels 0 and 1")
    train_score = model.predict_proba(train_x)[:, 1]
    audit_score = model.predict_proba(audit_x)[:, 1]
    return dict(
        train_auc=float(roc_auc_score(groups[train], train_score)),
        audit_auc=float(roc_auc_score(groups[audit], audit_score)),
        n_iter=int(model.n_iter_.max()),
        convergence_warning=any(issubclass(item.category, ConvergenceWarning) for item in captured),
        constant_dimensions=constant_dimensions,
        coefficient=model.coef_.tolist(), intercept=model.intercept_.tolist(),
    )


def collect_features(root, r2_path, output):
    manifest = study.read_json(root / "manifest.json")
    protocol = manifest["protocol"]
    if (manifest["stage"] != "develop" or set(manifest["datasets"]) != set(PLAN["allowed_graphs"])
            or set(protocol["development_graphs"]) != set(PLAN["allowed_graphs"])):
        raise ValueError("Only the original three-graph development batch is permitted")
    diagnostic = study.read_json(r2_path)
    if diagnostic["source_manifest_sha256"] != study.file_sha(root / "manifest.json"):
        raise ValueError("R2 membership belongs to a different development run")
    r2_rows = {row["episode_id"]: row for row in diagnostic["rows"]}
    expected = study.expected_keys(protocol, "develop")
    dependencies = cpu_support.load_cpu_dependencies(Path(protocol["backend_folder"]))
    source = inspect.getsource(load_hidden) + inspect.getsource(fit_probe)
    digest = hashlib.sha256(source.encode("utf-8") + sklearn.__version__.encode("utf-8")
                            + Path(dependencies[1].__file__).read_bytes()
                            + Path(dependencies[2].__file__).read_bytes()).hexdigest()
    cache_path = output / "probe_cache.json"
    cache = study.read_json(cache_path) if cache_path.is_file() else {}
    graphs = {}
    rows = []
    with threadpool_limits(limits=2):
        for key in sorted(expected):
            dataset, seed, request, ratio = key
            identity = f"{dataset}/{seed}/{request}/{ratio:g}"
            if identity not in r2_rows:
                raise ValueError(f"Missing pre-endpoint R2 membership at {identity}")
            folder = root / "models" / dataset / f"seed_{seed}" / f"{request}_{ratio:g}"
            if dataset not in graphs:
                with np.load(protocol["graph_inputs"][dataset]) as saved:
                    graphs[dataset] = {name: saved[name] for name in saved.files}
            data_digest = hashlib.sha256((study.file_sha(folder / "GNNDelete.pt")
                                          + study.file_sha(folder / "predictions.npz")
                                          + study.file_sha(folder / "deleted.npy")
                                          + study.file_sha(folder.parent / "splits.npz")
                                          + study.file_sha(Path(protocol["graph_inputs"][dataset]))).encode("ascii")).hexdigest()
            cached = cache.get(identity)
            if cached is None or cached["source_sha256"] != digest or cached["data_sha256"] != data_digest:
                hidden, groups, train, audit, checks = load_hidden(key, root, graphs[dataset], dependencies)
                probes = {"scaled": fit_probe(hidden, groups, train, audit, True),
                          "raw": fit_probe(hidden, groups, train, audit, False)}
                cached = dict(source_sha256=digest, data_sha256=data_digest, probes=probes,
                              representation_dimensions=int(hidden.shape[1]),
                              train_count=len(train), audit_count=len(audit), **checks)
                cache[identity] = cached
                study.write_json(cache_path, cache)
            r2 = r2_rows[identity]
            row = dict(dataset=dataset, seed=seed, request=request, ratio=ratio, episode_id=identity,
                       supported=r2["supported"], r2_positive=r2["rules"]["local_group_threshold_diagnostic"],
                       r2_basic=r2["rules"]["auc_and_gap"],
                       scaled_train_auc=cached["probes"]["scaled"]["train_auc"],
                       scaled_audit_auc=cached["probes"]["scaled"]["audit_auc"],
                       raw_train_auc=cached["probes"]["raw"]["train_auc"],
                       raw_audit_auc=cached["probes"]["raw"]["audit_auc"],
                       scaled_n_iter=cached["probes"]["scaled"]["n_iter"],
                       raw_n_iter=cached["probes"]["raw"]["n_iter"],
                       scaled_convergence_warning=cached["probes"]["scaled"]["convergence_warning"],
                       raw_convergence_warning=cached["probes"]["raw"]["convergence_warning"],
                       representation_dimensions=cached["representation_dimensions"],
                       cpu_U_probability_error=cached["cpu_U_probability_error"])
            row["strong_recovery"] = row["scaled_audit_auc"] >= .8
            row["sensitivity_recovery07"] = row["scaled_audit_auc"] >= .7
            rows.append(row)
            print(f"PROBE {len(rows)}/{len(expected)} {identity} scaled={row['scaled_audit_auc']:.3f}", flush=True)
    return manifest, rows


def attach_outcomes(root, rows, protocol):
    output = []
    for row in rows:
        path = root / "episodes" / row["dataset"] / f"{row['seed']}_{row['request']}_{row['ratio']:g}.json"
        episode = study.read_json(path)
        for method in ("Full", "Simple"):
            selected = episode["selections"][method]
            candidate = episode["actions"][selected["key"]]["test"]
            changes = {control: study.outcome(candidate, episode["actions"][control]["test"], protocol)
                       for control in ("U", "StableCE")}
            success = all(c["fairness_pass"] and c["utility_pass"] for c in changes.values())
            assert success == selected["test_joint"]
            result = dict(row, method=method, success=success, selected_weight=selected["weight"],
                          fairness_pass=all(c["fairness_pass"] for c in changes.values()),
                          utility_pass=all(c["utility_pass"] for c in changes.values()))
            for control, change in changes.items():
                result.update({f"{name}_{control}": change[name]
                               for name in ("sp_gain", "eo_gain", "fair_gain", "bacc_change")})
            output.append(result)
    return output


def summarize(rows, repeats):
    specifications = (
        ("scaled_recovery08_only", lambda r: r["supported"], lambda r: r["strong_recovery"]),
        ("old_r2_only", lambda r: r["supported"], lambda r: r["r2_positive"]),
        ("old_r2_and_scaled_recovery08", lambda r: r["supported"], lambda r: r["r2_positive"] and r["strong_recovery"]),
        ("recovery08_within_r2_positive", lambda r: r["supported"] and r["r2_positive"], lambda r: r["strong_recovery"]),
        ("sensitivity_recovery07_within_r2_positive", lambda r: r["supported"] and r["r2_positive"], lambda r: r["sensitivity_recovery07"]),
    )
    output = []
    for name, population, condition in specifications:
        for method in ("Full", "Simple"):
            graphs, eligible_for_aggregate = [], []
            for (graph,), values in study.grouped([r for r in rows if r["method"] == method], ("dataset",)).items():
                marked = [dict(r, condition=bool(condition(r))) for r in values if population(r)]
                inside, outside = ([r for r in marked if r["condition"] == side] for side in (True, False))
                informative = (len(inside) >= 4 and len(outside) >= 4
                               and len({r["seed"] for r in inside}) >= 2
                               and len({r["seed"] for r in outside}) >= 2)
                graphs.append(dict(dataset=graph, inside=study.counts(inside), outside=study.counts(outside),
                                   informative=informative, population=len(marked)))
                if informative:
                    eligible_for_aggregate.extend(marked)
            output.append(dict(comparison=name, method=method, graphs=graphs,
                               graph_equal_contrast=study.bootstrap_effect(eligible_for_aggregate, "condition", repeats)))
    return output


def render(summary):
    lines = ["# 表征中群体信息恢复的开发探索", "",
             "仅使用72个旧开发请求。主方案为TRAIN标准化64维ReLU(x1)后拟合固定LogisticRegression，AUDIT用原S=1方向计算AUC。",
             "C=1、class_weight=balanced、max_iter=1000，未根据AUDIT选择C、方向或标准化方式。原始表示LR仅描述。",
             "主阈值AUC≥0.8，0.7只作预列敏感性。成员表先写盘，再读取既有Full/Simple开发终点。",
             "本探索不重写R2独立失败结果，也不证明S可恢复就必然公平改善。", "",
             "## 群体恢复情况", "",
             "| 图 | n | 标准化TRAIN AUC均值 | 标准化AUDIT AUC均值 | 原始AUDIT AUC均值 | AUC≥0.8 | AUC≥0.7 | 主方案收敛警报 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    features = summary["features"]
    for (graph,), rows in study.grouped(features, ("dataset",)).items():
        cells = [graph, str(len(rows))]
        cells += [study.display(study.mean_value(r[k] for r in rows), decimals=3)
                  for k in ("scaled_train_auc", "scaled_audit_auc", "raw_audit_auc")]
        cells += [str(sum(r[k] for r in rows)) for k in ("strong_recovery", "sensitivity_recovery07", "scaled_convergence_warning")]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 联合条件与图内对照", "",
              "最后两种比较只在旧R2阳性设置内区分强/弱S恢复，避免把R2本身的关联当成表征恢复的额外信息。",
              "每侧至少4个请求且覆盖2个原模型种子才作等图描述性区间，不对请求当独立样本推p。", "",
              "| 比较 | 方法 | 图 | 条件内达标 | 条件外达标 | 图内覆盖充分 |",
              "|---|---|---|---:|---:|---|"]
    for result in summary["results"]:
        for graph in result["graphs"]:
            a, b = graph["inside"], graph["outside"]
            lines.append("| " + " | ".join([result["comparison"], result["method"], graph["dataset"],
                         f"{a['success']}/{a['n']}", f"{b['success']}/{b['n']}",
                         "是" if graph["informative"] else "不足"]) + " |")
    lines += ["", "每张图只有3个原模型种子，隐层群体信息强可能在同图内几乎没有变化。",
              "缺少强弱两侧覆盖意味着本批不能检验该机制的区分能力。原始/标准化AUC和完整逐请求结果见CSV/JSON。",
              "未使用任何Rice/MIT/Princeton/Yale模型、预测或端点，未修改论文及既有脚本。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--r2-membership", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    root, output, r2_path = args.input.resolve(), args.output.resolve(), args.r2_membership.resolve()
    output.mkdir(parents=True, exist_ok=True)
    study.write_json(output / "plan_before_endpoints.json", PLAN)
    manifest, features = collect_features(root, r2_path, output)
    member_path = output / "probe_membership_before_endpoints.json"
    study.write_json(member_path, dict(plan=PLAN, script_sha256=study.file_sha(__file__),
                                       source_manifest_sha256=study.file_sha(root / "manifest.json"),
                                       r2_membership_sha256=study.file_sha(r2_path), rows=features))
    rows = attach_outcomes(root, features, manifest["protocol"])
    summary = dict(development_only=True, plan=PLAN, features=features,
                   membership_before_endpoints_sha256=study.file_sha(member_path),
                   results=summarize(rows, args.bootstrap), rows=rows)
    study.write_json(output / "summary.json", summary)
    study.save_csv(output / "records.csv", rows)
    (output / "report.md").write_text(render(summary), encoding="utf-8")
    print(f"Representation probe complete: {len(features)} development requests")


if __name__ == "__main__":
    main()
