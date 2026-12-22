"""Controlled deletion requests for the pre-compensation scenario study."""

import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order
import torch

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "protocol.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE.parent / "applicability_20261109"))
import run as common
sys.path.insert(0, str(HERE))
import diagnostics


def outcome(candidate, reference):
    return (candidate["sp"] <= reference["sp"] + 1e-12
            and candidate["eo"] <= reference["eo"] + 1e-12
            and (reference["sp"] + reference["eo"] - candidate["sp"] - candidate["eo"]) / 2
            >= PROTOCOL["minimum_fairness_gain"] - 1e-12
            and candidate["bacc"] >= reference["bacc"] - PROTOCOL["maximum_bacc_loss"] - 1e-12)


def select_weight(records, references):
    feasible = [i for i, row in enumerate(records) if all(outcome(row, ref) for ref in references)]
    if feasible:
        def key(index):
            row = records[index]
            gain = min((ref["sp"] + ref["eo"] - row["sp"] - row["eo"]) / 2 for ref in references)
            return -gain, index
        return min(feasible, key=key), True
    utility_ok = [i for i, row in enumerate(records)
                  if all(row["bacc"] >= ref["bacc"] - PROTOCOL["maximum_bacc_loss"] - 1e-12
                         for ref in references)]
    if utility_ok:
        return min(utility_ok, key=lambda i: (records[i]["sp"] + records[i]["eo"], i)), False
    return min(range(len(records)), key=lambda i: (-records[i]["bacc"], i)), False


def make_original(native, core, graph, dataset, seed, output):
    folder = output / "models" / dataset / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    split = native.split(graph, seed)
    device = torch.device("cuda")
    args = copy.deepcopy(native.DEFAULTS)
    args.update(dataset_name=dataset, base_model="GCN", downstream_task="node", hidden_dim=64,
                out_dim=2, cuda=0, unlearning_epochs=PROTOCOL["unlearn_epochs"], test_freq=10,
                num_runs=1, num_epochs=PROTOCOL["train_epochs"], unlearning_model="gnndelete_nodeemb")
    edge = torch.as_tensor(np.stack((graph["row"], graph["col"])), device=device)
    context = dict(sp=split, x=torch.as_tensor(graph["x"], device=device),
                   y=torch.as_tensor(graph["y"], device=device).long(),
                   s=torch.as_tensor(graph["s"], device=device).long(),
                   edge=edge, redge=edge, args=args, folder=folder, dataset=dataset, seed=seed)
    core.seed_all(seed)
    original = native.GCNNet(args, graph["x"].shape[1], 2).to(device)
    native.fit_base(original, context, split["train"], folder / "original.pt", seed,
                    PROTOCOL["train_epochs"])
    context["original"] = original.eval()
    with torch.no_grad():
        context["original_probabilities"] = original(context["x"], edge).softmax(1)[:, 1].cpu().numpy()
    np.savez_compressed(folder / "splits.npz", **split)
    return context


def request_indices(graph, context, request, ratio, adjacency):
    train = context["sp"]["train"]
    count = max(1, round(len(train) * ratio))
    rng = np.random.default_rng(context["seed"] + 781)
    positive_count = round(count * graph["y"][train].mean())
    quotas = (count - positive_count, positive_count)
    pool = train
    anchor = None
    if request in ("group0", "group1"):
        group = int(request[-1])
        pool = train[graph["s"][train] == group]
    if request == "neighborhood":
        anchor = int(rng.choice(train))
        order, predecessors = breadth_first_order(adjacency, anchor, directed=False)
        distances = np.full(len(graph["y"]), len(graph["y"]) + 1, dtype=np.int64)
        distances[anchor] = 0
        for vertex in order[1:]:
            distances[vertex] = distances[predecessors[vertex]] + 1
        jitter = rng.random(len(pool))
        pool = pool[np.lexsort((jitter, distances[pool]))]
    else:
        pool = rng.permutation(pool)
    selected = []
    for label, quota in enumerate(quotas):
        candidates = pool[graph["y"][pool] == label]
        if len(candidates) < quota:
            return None, dict(reason="insufficient_label_pool", requested=count,
                              available_by_label=[int((graph["y"][pool] == y).sum()) for y in (0, 1)])
        selected.extend(candidates[:quota])
    deleted = np.sort(np.asarray(selected, dtype=np.int64))
    degree = np.diff(adjacency.indptr)
    return deleted, dict(count=count, anchor=anchor, class_quotas=list(quotas),
                         group_counts=np.bincount(graph["s"][deleted], minlength=2).tolist(),
                         degree_mean=float(degree[deleted].mean()),
                         degree_sum=int(degree[deleted].sum()))


def make_request(original_context, deleted, request, ratio):
    context = dict(original_context)
    context["args"] = copy.deepcopy(original_context["args"])
    folder = context["folder"] / f"{request}_{ratio:g}"
    folder.mkdir(parents=True, exist_ok=True)
    context["args"]["checkpoint_dir"] = str(folder / "gnndelete_native")
    ids = torch.as_tensor(deleted, device=context["x"].device)
    removed = torch.isin(context["edge"][0], ids) | torch.isin(context["edge"][1], ids)
    context.update(folder=folder, deleted=deleted, retain=np.setdiff1d(context["sp"]["train"], deleted),
                   df=removed, redge=context["edge"][:, ~removed], request=request, ratio=ratio)
    np.save(folder / "deleted.npy", deleted)
    return context


def get_metrics(native, probabilities, fields, split):
    # Reconstruct logits with the same two-class argmax and probabilities.
    p = torch.as_tensor(probabilities, device=fields["x"].device)
    z = torch.stack(((1 - p).log(), p.log()), dim=1)
    return native.metric(z, fields["y"], fields["s"], fields["indices"][split].cpu().numpy())


@torch.no_grad()
def probabilities(model, fields):
    return model.eval()(fields["x"], fields["edge"]).softmax(1)[:, 1].cpu().numpy()


def evaluate_episode(native, core, context, request_info):
    # Native unlearning output is verbose; retain the trace without flooding the console.
    trace = io.StringIO()
    with contextlib.redirect_stdout(trace), contextlib.redirect_stderr(trace):
        unlearned = native.unlearn(context, "GNNDelete")
    (context["folder"] / "unlearning.log").write_text(trace.getvalue(), encoding="utf-8")
    model, fields, compact_error = common.compact(native, unlearned, context)
    kept = np.setdiff1d(np.arange(len(context["y"])), context["deleted"])
    fields["indices"]["audit"] = torch.as_tensor(np.searchsorted(kept, context["sp"]["audit"]),
                                                   device=fields["x"].device)
    labels = fields["y"].cpu().numpy()
    groups = fields["s"].cpu().numpy()
    before = context["original_probabilities"][kept]
    baseline = probabilities(model, fields)
    indices = {name: value.cpu().numpy() for name, value in fields["indices"].items()}
    snapshots = dict(before=before, U=baseline, y=labels, s=groups, original_ids=kept, **indices)
    transitions = {name: diagnostics.describe_transition(before, baseline, labels, groups, indices[name],
                                                         bands=PROTOCOL["bands"])
                   for name in ("train", "audit")}
    features = diagnostics.candidate_features(transitions["train"], transitions["audit"])
    if "precheck_plan" in context:
        import calibration_diagnostic as calibration
        precheck = calibration.diagnose(baseline, labels, groups, indices["train"], indices["audit"],
                                        context["precheck_plan"])
        common.write_json(context["folder"] / "calibration_before_compensation.json", precheck)
    original_model = copy.deepcopy(context["original"])
    snapshots["graph_removal_only"] = probabilities(original_model, fields)
    del original_model
    val_u = get_metrics(native, baseline, fields, "val")
    model_probabilities = {"U": baseline}
    records = {}

    def fit(name, weight, stable):
        candidate = copy.deepcopy(model)
        points, _ = core.fit(candidate, fields["x"], fields["edge"], fields["y"], fields["s"],
                             fields["indices"]["train"], weight, (20, 200),
                             PROTOCOL["kl"] if stable else 0., PROTOCOL["proximal"] if stable else 0.,
                             context["seed"] + 31571,
                             lambda z: {split: native.metric(z, fields["y"], fields["s"], indices[split])
                                        for split in ("val", "audit")}, lr=PROTOCOL["learning_rate"])
        p = probabilities(candidate, fields)
        snapshots[name] = p
        records[name] = points
        model_probabilities[name] = p
        return points[-1]["val"]

    val_stable = fit("StableCE", 0., True)
    selections = {}
    validation_grid = {}
    for method in ("Full", "Simple"):
        keys = [f"{method}_{weight:g}" for weight in PROTOCOL["fairness_weights"]]
        values = [fit(key, weight, method == "Full") for key, weight in zip(keys, PROTOCOL["fairness_weights"])]
        selected, feasible = select_weight(values, (val_u, val_stable))
        selections[method] = dict(key=keys[selected], weight=PROTOCOL["fairness_weights"][selected],
                                   validation_joint=feasible)
        validation_grid[method] = values
    # The selection above is completed before the first test metric is computed.
    selected_keys = ["U", "StableCE", selections["Full"]["key"], selections["Simple"]["key"]]
    actions = {}
    for key in selected_keys:
        actions[key] = {split: get_metrics(native, model_probabilities[key], fields, split)
                        for split in ("train", "val", "audit", "test")}
    result = dict(dataset=context["dataset"], seed=context["seed"], ratio=context["ratio"],
                  request=context["request"], request_info=request_info, compact_error=compact_error,
                  transitions=transitions, features=features, selections=selections,
                  validation_grid=validation_grid, checkpoints=records, actions=actions)
    for method, selected in selections.items():
        candidate = actions[selected["key"]]["test"]
        selected["test_joint"] = all(outcome(candidate, actions[key]["test"]) for key in ("U", "StableCE"))
    np.savez_compressed(context["folder"] / "predictions.npz", **snapshots)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "develop", "confirm"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Cache original/unlearned states without fitting compensation or evaluating TEST")
    parser.add_argument("--rule", type=Path, default=HERE / "frozen_rule.json")
    args = parser.parse_args()
    output = args.output.resolve()
    stage_graphs = PROTOCOL["development_graphs" if args.stage != "confirm" else "confirmation_graphs"]
    datasets = args.datasets or (stage_graphs[:1] if args.stage == "pilot" else stage_graphs)
    if not set(datasets).issubset(stage_graphs):
        raise ValueError("Dataset outside the prelisted stage")
    seed_key = {"pilot": "pilot_seeds", "develop": "development_seeds", "confirm": "confirmation_seeds"}[args.stage]
    seeds = PROTOCOL[seed_key]
    if args.stage == "confirm" and not args.prepare_only:
        rule_file = args.rule.resolve()
        rule = json.loads(rule_file.read_text(encoding="utf-8")) if rule_file.is_file() else {}
        if not (rule.get("frozen") and rule.get("development_complete") and rule.get("selected_rule_id")):
            raise RuntimeError("Freeze a valid selected rule before confirmation endpoints")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    sys.path.insert(0, PROTOCOL["backend_folder"])
    import native_backend as native
    import compensation_core as core
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA environment is required")
    sources = [Path(__file__), PROTOCOL_PATH, Path(diagnostics.__file__), Path(common.__file__),
               Path(native.__file__), Path(core.__file__)]
    if args.stage == "confirm" and not args.prepare_only:
        sources.append(args.rule.resolve())
    input_paths = {name: Path(PROTOCOL["graph_inputs"][name]).resolve() for name in datasets}
    manifest = dict(stage=args.stage, preparation_only=args.prepare_only, seeds=seeds, datasets=datasets, protocol=PROTOCOL,
                    source_sha256={str(path): common.sha(path) for path in sources},
                    input_sha256={name: common.sha(path) for name, path in input_paths.items()},
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    manifest_file = output / ("preparation_manifest.json" if args.prepare_only else "manifest.json")
    if manifest_file.exists() and json.loads(manifest_file.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing output has different inputs or code; use a fresh directory")
    common.write_json(manifest_file, manifest)
    finished = 0
    for dataset in datasets:
        graph = common.load_npz(input_paths[dataset])
        adjacency = sparse.csr_matrix((np.ones(len(graph["row"]), dtype=np.int8),
                                       (graph["row"], graph["col"])), shape=(len(graph["y"]),) * 2)
        print(f"GRAPH {dataset} {common.describe(graph)}", flush=True)
        for seed in seeds:
            original = make_original(native, core, graph, dataset, seed, output)
            for ratio in PROTOCOL["ratios"]:
                for request in PROTOCOL["requests"]:
                    path = output / "episodes" / dataset / f"{seed}_{request}_{ratio:g}.json"
                    if path.exists():
                        continue
                    start = time.perf_counter()
                    deleted, info = request_indices(graph, original, request, ratio, adjacency)
                    if deleted is None:
                        common.write_json(path, dict(dataset=dataset, seed=seed, request=request,
                                                     ratio=ratio, infeasible=info))
                        continue
                    print(f"START {dataset} {seed} {request} {ratio}", flush=True)
                    context = make_request(original, deleted, request, ratio)
                    if args.stage == "confirm" and not args.prepare_only and rule.get("hypothesis_number") == 2:
                        context["precheck_plan"] = rule["plan"]
                    if args.prepare_only:
                        trace = io.StringIO()
                        with contextlib.redirect_stdout(trace), contextlib.redirect_stderr(trace):
                            native.unlearn(context, "GNNDelete")
                        (context["folder"] / "preparation_unlearning.log").write_text(trace.getvalue(), encoding="utf-8")
                        print(f"PREPARED {dataset} {seed} {request} {ratio} without TEST evaluation", flush=True)
                        del context
                        torch.cuda.empty_cache()
                        continue
                    result = evaluate_episode(native, core, context, info)
                    result["seconds"] = time.perf_counter() - start
                    common.write_json(path, result)
                    print(f"DONE {dataset} {seed} {request} {ratio} {result['seconds']:.1f}s "
                          f"Full={result['selections']['Full']['test_joint']} "
                          f"Simple={result['selections']['Simple']['test_joint']}", flush=True)
                    del context
                    torch.cuda.empty_cache()
                    finished += 1
                    if args.max_episodes and finished >= args.max_episodes:
                        return
            del original
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
