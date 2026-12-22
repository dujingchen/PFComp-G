"""Development-only local Adam directions for a boundary-sensitive proxy.

The primary proxy temperature is 0.1. Temperature 0.2 is a fixed descriptive
sensitivity. Reference lambda selection uses only initial-state derivatives,
never VAL-selected lambda, Full trajectories, or TEST outcomes.
"""

import argparse
import copy
import hashlib
import inspect
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import analyze as study
import exploration_round3 as cpu_support


PLAN = {
    "stage": "development_exploration_only",
    "allowed_graphs": ["pokec_z", "income", "credit"],
    "primary_temperature": .1,
    "descriptive_temperature": .2,
    "reference_weights_ascending": [.05, .125, .5],
    "proxy": "q_tau=sigmoid((z1-z0)/tau); H_tau uses the original absolute SP probability-mean gap plus positive-label EOpp probability-mean gap.",
    "direction": "d_lambda=-(g_CE+lambda*g_F)/(abs(g_CE+lambda*g_F)+1e-8), with original F at temperature 1 on retained TRAIN. KL and proximal gradients are zero at the initial teacher/anchor state.",
    "comparison_direction": "Pure CE uses the same initial Adam expression with lambda=0.",
    "primary_condition": "There exists one same reference lambda for which TRAIN and AUDIT H_0.1 derivatives are both negative, both strictly smaller than under pure CE, and TRAIN CE derivative is nonpositive. Select the smallest feasible reference lambda.",
    "numerical_tolerance": 1e-12,
    "basic_population": {"min_SY_cell": 40, "minimum_group_U_task_auc": .6, "minimum_audit_hard_gap": .005},
    "secondary_population": "All settings with TRAIN/AUDIT minimum (S,Y) count at least 40, without the AUC/headroom restriction.",
    "data_access": "Only cached U and retained TRAIN/AUDIT task/group labels for features. Before-deletion predictions are unnecessary. Save features and memberships before attaching existing 200-step Full/Simple development endpoints.",
    "parameter_contract": "All trainable compensation parameters in model.parameters() order. autograd.grad allows unused parameters and replaces None with matching zero arrays. Double-precision vector dot products from the computed parameter gradients.",
    "interpretation": "A local reference direction is not an assurance for finite-step Adam, discrete fairness, or the separately VAL-selected actual lambda. Temperature 0.2 and individual reference lambdas are descriptive; no winner is selected on endpoints.",
    "confirmation_exclusion": "Only the original 72 development requests. No Rice/MIT/Princeton/Yale model, cache or endpoint access.",
}


def feature_metrics(probability, labels, groups, indices):
    counts, aucs = [], []
    for split in ("train", "audit"):
        ids = indices[split]
        for group in (0, 1):
            cell = ids[groups[ids] == group]
            counts.extend([int((labels[cell] == label).sum()) for label in (0, 1)])
            aucs.append(float(roc_auc_score(labels[cell], probability[cell]))
                        if len(np.unique(labels[cell])) == 2 else None)
    audit = indices["audit"]
    prediction = probability > .5
    sp = abs(float(prediction[audit[groups[audit] == 0]].mean())
             - float(prediction[audit[groups[audit] == 1]].mean()))
    positives = [audit[(groups[audit] == group) & (labels[audit] == 1)] for group in (0, 1)]
    eo = abs(float(prediction[positives[0]].mean()) - float(prediction[positives[1]].mean()))
    min_auc = min(aucs) if None not in aucs else None
    minimum = min(counts)
    return dict(min_cell=minimum, minimum_group_task_auc=min_auc, initial_audit_gap=(sp + eo) / 2,
                supported=minimum >= 40,
                basic=minimum >= 40 and min_auc is not None and min_auc >= .6 and (sp + eo) / 2 >= .005)


def cpu_model(key, root, graph, dependencies):
    torch, native, common = dependencies
    dataset, seed, request, ratio = key
    folder = root / "models" / dataset / f"seed_{seed}" / f"{request}_{ratio:g}"
    if not (folder / "GNNDelete.pt").is_file():
        raise ValueError("Missing U checkpoint; CPU probe is forbidden to fit a replacement")
    with np.load(folder.parent / "splits.npz") as saved:
        split = {name: saved[name] for name in saved.files}
    deleted = np.load(folder / "deleted.npy")
    edge = torch.as_tensor(np.stack((graph["row"], graph["col"])), device="cpu")
    delete_tensor = torch.as_tensor(deleted, device="cpu")
    removed = torch.isin(edge[0], delete_tensor) | torch.isin(edge[1], delete_tensor)
    args = copy.deepcopy(native.DEFAULTS)
    args.update(base_model="GCN", hidden_dim=64, out_dim=2)
    context = dict(x=torch.as_tensor(graph["x"], device="cpu"),
                   y=torch.as_tensor(graph["y"], device="cpu").long(),
                   s=torch.as_tensor(graph["s"], device="cpu").long(),
                   edge=edge, redge=edge[:, ~removed], df=removed, deleted=deleted,
                   sp=split, retain=np.setdiff1d(split["train"], deleted), folder=folder, args=args)
    model = native.unlearn(context, "GNNDelete")
    model, fields, error = common.compact(native, model, context)
    kept = np.setdiff1d(np.arange(len(graph["y"])), deleted)
    fields["indices"]["audit"] = torch.as_tensor(np.searchsorted(kept, split["audit"]), device="cpu")
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model.eval(), fields, error


def compute_features(key, root, graph, dependencies):
    torch, native, common = dependencies
    model, fields, compaction_error = cpu_model(key, root, graph, dependencies)
    parameters = tuple(model.parameters())
    logits = model(fields["x"], fields["edge"])
    probability = logits.softmax(1)[:, 1]
    margin = logits[:, 1] - logits[:, 0]
    ids = fields["indices"]["train"]
    ce_loss = torch.nn.functional.cross_entropy(logits[ids], fields["y"][ids])
    members = {split: common.group_indices(fields, split) for split in ("train", "audit")}
    fair = {split: common.gaps(probability, cells).abs().sum() for split, cells in members.items()}

    def gradient(loss, retain):
        values = torch.autograd.grad(loss, parameters, retain_graph=retain, allow_unused=True)
        return torch.cat([(torch.zeros_like(parameter) if value is None else value).detach().flatten()
                          for parameter, value in zip(parameters, values)]).double()

    ce_grad = gradient(ce_loss, True)
    fair_grad = {split: gradient(loss, True) for split, loss in fair.items()}
    ce_direction = -ce_grad / (ce_grad.abs() + 1e-8)
    gradients = {}
    proxy_values = {}
    for temperature in (.1, .2):
        proxy = torch.sigmoid(margin / temperature)
        values = {split: common.gaps(proxy, members[split]) for split in ("train", "audit")}
        proxy_values[format(temperature, "g")] = {split: value.detach().tolist() for split, value in values.items()}
        for split in ("train", "audit"):
            retain = not (temperature == .2 and split == "audit")
            gradients[(temperature, split)] = gradient(values[split].abs().sum(), retain)
    output = dict(cpu_compaction_error=compaction_error, parameter_values=ce_grad.numel(),
                  original_fairness={name: float(value.detach()) for name, value in fair.items()},
                  boundary_signed_gaps=proxy_values, temperatures={})
    for temperature in (.1, .2):
        baseline = {f"{split}_H": float(gradients[(temperature, split)] @ ce_direction)
                    for split in ("train", "audit")}
        baseline["train_CE"] = float(ce_grad @ ce_direction)
        weights = {}
        for weight in (.05, .125, .5):
            combined = ce_grad + weight * fair_grad["train"]
            direction = -combined / (combined.abs() + 1e-8)
            result = {f"{split}_H": float(gradients[(temperature, split)] @ direction)
                      for split in ("train", "audit")}
            result.update({f"{split}_F": float(fair_grad[split] @ direction) for split in ("train", "audit")})
            result["train_CE"] = float(ce_grad @ direction)
            result["H_advantage_over_CE"] = {
                split: baseline[f"{split}_H"] - result[f"{split}_H"] for split in ("train", "audit")}
            result["feasible"] = all(result[f"{split}_H"] < -1e-12
                                      and result["H_advantage_over_CE"][split] > 1e-12
                                      for split in ("train", "audit")) and result["train_CE"] <= 1e-12
            weights[format(weight, "g")] = result
        feasible = [weight for weight in (.05, .125, .5) if weights[format(weight, "g")]["feasible"]]
        output["temperatures"][format(temperature, "g")] = dict(
            pure_CE=baseline, weights=weights, chosen_reference_weight=min(feasible) if feasible else None)
    folder = root / "models" / key[0] / f"seed_{key[1]}" / f"{key[2]}_{key[3]:g}"
    with np.load(folder / "predictions.npz") as saved:
        error = float(np.max(np.abs(probability.detach().numpy() - saved["U"])))
        if error > 1e-4:
            raise ValueError(f"U replay mismatch {error}")
        indices = {name: saved[name] for name in ("train", "audit")}
        output.update(feature_metrics(saved["U"], saved["y"], saved["s"], indices))
    output["cpu_U_probability_error"] = error
    return output


def collect_features(root, output):
    manifest = study.read_json(root / "manifest.json")
    protocol = manifest["protocol"]
    if (manifest["stage"] != "develop" or set(manifest["datasets"]) != set(PLAN["allowed_graphs"])
            or set(protocol["development_graphs"]) != set(PLAN["allowed_graphs"])):
        raise ValueError("This diagnostic only accepts the old development batch")
    dependencies = cpu_support.load_cpu_dependencies(Path(protocol["backend_folder"]))
    source = inspect.getsource(cpu_model) + inspect.getsource(compute_features)
    source_hash = hashlib.sha256(source.encode("utf-8") + Path(dependencies[1].__file__).read_bytes()
                                 + Path(dependencies[2].__file__).read_bytes()
                                 + dependencies[0].__version__.encode("utf-8")).hexdigest()
    cache_file = output / "gradient_cache.json"
    cache = study.read_json(cache_file) if cache_file.is_file() else {}
    rows, graphs = [], {}
    expected = study.expected_keys(protocol, "develop")
    for key in sorted(expected):
        dataset, seed, request, ratio = key
        episode_id = f"{dataset}/{seed}/{request}/{ratio:g}"
        folder = root / "models" / dataset / f"seed_{seed}" / f"{request}_{ratio:g}"
        if dataset not in graphs:
            with np.load(protocol["graph_inputs"][dataset]) as saved:
                graphs[dataset] = {name: saved[name] for name in saved.files}
        input_hash = hashlib.sha256((study.file_sha(folder / "GNNDelete.pt")
                                     + study.file_sha(folder / "predictions.npz")
                                     + study.file_sha(folder / "deleted.npy")
                                     + study.file_sha(folder.parent / "splits.npz")
                                     + study.file_sha(Path(protocol["graph_inputs"][dataset]))).encode("ascii")).hexdigest()
        previous = cache.get(episode_id)
        if previous is None or previous["source_sha256"] != source_hash or previous["input_sha256"] != input_hash:
            values = compute_features(key, root, graphs[dataset], dependencies)
            previous = dict(source_sha256=source_hash, input_sha256=input_hash, features=values)
            cache[episode_id] = previous
            study.write_json(cache_file, cache)
        row = dict(dataset=dataset, seed=seed, request=request, ratio=ratio, episode_id=episode_id,
                   **previous["features"])
        rows.append(row)
        choice = row["temperatures"]["0.1"]["chosen_reference_weight"]
        print(f"BOUNDARY {len(rows)}/{len(expected)} {episode_id} reference={choice}", flush=True)
    return manifest, rows


def attach_outcomes(root, features, protocol):
    rows = []
    for feature in features:
        path = root / "episodes" / feature["dataset"] / f"{feature['seed']}_{feature['request']}_{feature['ratio']:g}.json"
        episode = study.read_json(path)
        for method in ("Full", "Simple"):
            selected = episode["selections"][method]
            candidate = episode["actions"][selected["key"]]["test"]
            changes = {control: study.outcome(candidate, episode["actions"][control]["test"], protocol)
                       for control in ("U", "StableCE")}
            success = all(c["fairness_pass"] and c["utility_pass"] for c in changes.values())
            assert success == selected["test_joint"]
            row = dict(feature, method=method, selected_weight=selected["weight"], success=success,
                       fairness_pass=all(c["fairness_pass"] for c in changes.values()),
                       utility_pass=all(c["utility_pass"] for c in changes.values()))
            row["actual_weight_locally_feasible_primary"] = feature["temperatures"]["0.1"]["weights"][
                format(selected["weight"], "g")]["feasible"]
            for control, change in changes.items():
                row.update({f"{name}_{control}": change[name]
                            for name in ("sp_gain", "eo_gain", "fair_gain", "bacc_change")})
            rows.append(row)
    return rows


def condition(row, temperature, reference):
    values = row["temperatures"][format(temperature, "g")]
    if reference is None:
        return values["chosen_reference_weight"] is not None
    return values["weights"][format(reference, "g")]["feasible"]


def summarize(rows, repeats):
    specifications = [("primary_any_common_lambda", .1, None, "basic"),
                      ("primary_all_supported", .1, None, "supported"),
                      ("descriptive_tau02", .2, None, "basic")]
    specifications += [(f"descriptive_fixed_lambda_{weight:g}", .1, weight, "basic")
                       for weight in (.05, .125, .5)]
    output = []
    for name, temperature, reference, population in specifications:
        for method in ("Full", "Simple"):
            graph_results, informative_rows = [], []
            for (graph,), values in study.grouped([r for r in rows if r["method"] == method], ("dataset",)).items():
                marked = [dict(r, condition=condition(r, temperature, reference)) for r in values if r[population]]
                inside, outside = ([r for r in marked if r["condition"] == side] for side in (True, False))
                informative = (len(inside) >= 4 and len(outside) >= 4
                               and len({r["seed"] for r in inside}) >= 2
                               and len({r["seed"] for r in outside}) >= 2)
                chosen = {str(weight): sum((reference if reference is not None else r["temperatures"][format(temperature, "g")]["chosen_reference_weight"]) == weight
                                           for r in inside) for weight in (.05, .125, .5)}
                actual_feasible = [r for r in inside if r["temperatures"][format(temperature,"g")]["weights"][format(r["selected_weight"],"g")]["feasible"]]
                graph_results.append(dict(dataset=graph, inside=study.counts(inside), outside=study.counts(outside),
                                           excluded=len(values)-len(marked), informative=informative,
                                           chosen_reference_weights=chosen,
                                           actual_selected_weights={str(weight): sum(r["selected_weight"] == weight for r in inside)
                                                                    for weight in (.05, .125, .5)},
                                           reference_matches_actual=sum((reference if reference is not None else r["temperatures"][format(temperature,"g")]["chosen_reference_weight"])
                                                                        == r["selected_weight"] for r in inside),
                                           actual_weight_feasible_n=len(actual_feasible),
                                           actual_weight_feasible_success=sum(r["success"] for r in actual_feasible)))
                if informative:
                    informative_rows.extend(marked)
            output.append(dict(comparison=name, method=method, temperature=temperature,
                               reference_weight=reference, population=population, graphs=graph_results,
                               graph_equal_contrast=study.bootstrap_effect(informative_rows, "condition", repeats)))
    return output


def render(summary):
    lines = ["# 边界敏感公平方向的开发检查", "",
             "仅使用72个旧开发请求，未读任何新图模型或端点。主温度τ=.1，τ=.2只作固定敏感性。",
             "原F与CE在U起点产生三个预定参考Adam方向；KL和近端项在该起点的一阶梯度为零。",
             "共同可行λ要求同一个λ在TRAIN/AUDIT都使Hτ下降、都比纯CE方向更有利，同时不增加TRAIN CE。",
             "选最小共同可行λ，成员表先保存，之后才接入既有VAL选中Full/Simple的200步开发终点。",
             "该条件只刻画参考方向的局部行为，不能保证有限步Adam、测试硬公平或实际VAL选择配置的效果。", "",
             "## 条件内外结果", "",
             "| 比较 | 方法 | 图 | 条件内达标 | 条件外达标 | 基础排除 | 图内覆盖充分 |",
             "|---|---|---|---:|---:|---:|---|"]
    for result in summary["results"]:
        for graph in result["graphs"]:
            a, b = graph["inside"], graph["outside"]
            lines.append("| " + " | ".join([result["comparison"], result["method"], graph["dataset"],
                         f"{a['success']}/{a['n']}", f"{b['success']}/{b['n']}", str(graph["excluded"]),
                         "是" if graph["informative"] else "不足"]) + " |")
    lines += ["", "## 主条件的参考λ与实际VAL配置", "",
              "参考λ来自起点导数，实际配置来自既有VAL选择，二者不能混为同一条优化轨迹。", "",
              "| 图 | 主条件阳性 | 参考.05/.125/.5计数 | 实际.05/.125/.5计数 | 参考与实际相同 | 实际λ也局部可行时最终达标 |",
              "|---|---:|---|---|---:|---:|"]
    for result in summary["results"]:
        if result["comparison"] != "primary_any_common_lambda" or result["method"] != "Full":
            continue
        for graph in result["graphs"]:
            counts = [" / ".join(str(graph[key][str(weight)]) for weight in (.05,.125,.5))
                      for key in ("chosen_reference_weights", "actual_selected_weights")]
            lines.append("| " + " | ".join([graph["dataset"],str(graph["inside"]["n"]),*counts,
                         str(graph["reference_matches_actual"]),
                         f"{graph['actual_weight_feasible_success']}/{graph['actual_weight_feasible_n']}"]) + " |")
    lines += ["", "完整导数、原F及Hτ值、每个λ的可行性与CPU复现误差见JSON及CSV。",
              "每图3个原模型种子，相关请求未作为独立新图。无覆盖、方向相反或Simple同样有效均需如实解释。",
              "未依据本批结果选择τ、修改参考λ或改动论文及既有实验。", ""]
    return "\n".join(lines)


def flatten_rows(rows):
    output = []
    for row in rows:
        flat = {key: value for key, value in row.items() if key not in ("temperatures", "boundary_signed_gaps", "original_fairness")}
        for temperature, values in row["temperatures"].items():
            flat[f"tau_{temperature}_chosen_reference"] = values["chosen_reference_weight"]
            for name, value in values["pure_CE"].items():
                flat[f"tau_{temperature}_CEdir_{name}"] = value
            for weight, derivatives in values["weights"].items():
                for name, value in derivatives.items():
                    if isinstance(value, dict):
                        for split, scalar in value.items():
                            flat[f"tau_{temperature}_lambda_{weight}_{name}_{split}"] = scalar
                    else:
                        flat[f"tau_{temperature}_lambda_{weight}_{name}"] = value
        output.append(flat)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    root, output = args.input.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    study.write_json(output / "plan_before_endpoints.json", PLAN)
    manifest, features = collect_features(root, output)
    member_file = output / "members_before_endpoints.json"
    study.write_json(member_file, dict(plan=PLAN, source_manifest_sha256=study.file_sha(root / "manifest.json"),
                                      script_sha256=study.file_sha(__file__), rows=features))
    rows = attach_outcomes(root, features, manifest["protocol"])
    summary = dict(development_only=True, plan=PLAN, features=features, rows=rows,
                   membership_before_endpoints_sha256=study.file_sha(member_file),
                   results=summarize(rows, args.bootstrap))
    study.write_json(output / "summary.json", summary)
    study.save_csv(output / "records.csv", flatten_rows(rows))
    (output / "report.md").write_text(render(summary), encoding="utf-8")
    print(f"Boundary-direction exploration complete: {len(features)} old development requests")


if __name__ == "__main__":
    main()
