"""Prepare the two prelisted historical graphs without running any model."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent / "independent_graph_20261116/run.py"
RAW_ROOT = ROOT / "local_archive/independent_graph_20261116/raw"
DEFAULT_OUTPUT = ROOT / "local_archive/scenario_20261121/reliability_enriched_graphs"
SEEDS = tuple(range(38401, 38407))
FILES = {"compas": ("compas.csv",),
         "twitch": ("large_twitch_features.csv", "large_twitch_edges.csv")}
FUNCTIONS = ("encoded", "graph", "compas", "twitch")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Existing metadata differs; use a fresh output directory: {path}")
    if not path.exists():
        path.write_text(text, encoding="utf-8")


def pure_processors():
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SOURCE))
    definitions = {node.name:node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name in FUNCTIONS}
    if set(definitions) != set(FUNCTIONS):
        raise ValueError("The original pure preprocessing functions are missing")
    module = ast.Module(body=[definitions[name] for name in FUNCTIONS], type_ignores=[])
    namespace = dict(np=np, pd=pd, sparse=sparse, NearestNeighbors=NearestNeighbors,
                     StandardScaler=StandardScaler)
    # Execute only the four unmodified pure function definitions. Importing the
    # training runner would unnecessarily load its model and experiment modules.
    exec(compile(module, filename=str(SOURCE), mode="exec"), namespace)
    function_hashes = {name:hashlib.sha256(ast.get_source_segment(source, definitions[name]).encode("utf-8")).hexdigest()
                       for name in FUNCTIONS}
    return namespace, function_hashes


def describe(graph):
    x, y, s, row, col = (graph[key] for key in ("x", "y", "s", "row", "col"))
    if not np.isfinite(x).all() or set(np.unique(y)) != {0,1} or set(np.unique(s)) != {0,1}:
        raise ValueError("Invalid fixed input features, labels or groups")
    if len(row) != len(col) or (row == col).any() or min(row.min(),col.min()) < 0 or max(row.max(),col.max()) >= len(y):
        raise ValueError("Invalid graph endpoints")
    adjacency = sparse.csr_matrix((np.ones(len(row),dtype=bool),(row,col)),shape=(len(y),len(y)))
    if (adjacency != adjacency.T).nnz:
        raise ValueError("Graph is not symmetric")
    return dict(nodes=len(y),feature_dimensions=x.shape[1],directed_edge_records=len(row),
                undirected_edges=len(row)//2,cell_order=["S0Y0","S0Y1","S1Y0","S1Y1"],
                group_label_counts=np.bincount(2*s+y,minlength=4).tolist(),
                y_positive_rate=float(y.mean()),group1_rate=float(s.mean()),
                label_rate_gap=float(abs(y[s==0].mean()-y[s==1].mean())))


def split_support(graph, seed):
    ids = np.arange(len(graph["y"]))
    strata = graph["y"]*2+graph["s"]
    rest,test = train_test_split(ids,test_size=.2,stratify=strata,random_state=seed)
    train,held = train_test_split(rest,test_size=.375,stratify=strata[rest],random_state=seed+1)
    val,audit = train_test_split(held,test_size=.5,stratify=strata[held],random_state=seed+2)
    partitions = dict(train=train,val=val,audit=audit,test=test)
    cells = {name:np.bincount(2*graph["s"][indices]+graph["y"][indices],minlength=4).tolist()
             for name,indices in partitions.items()}
    requests = []
    for ratio in (.01,.05):
        count = max(1,round(len(train)*ratio))
        positives = round(count*graph["y"][train].mean())
        quotas = [count-positives,positives]
        for group in (0,1):
            available = [int(((graph["s"][train]==group)&(graph["y"][train]==label)).sum()) for label in (0,1)]
            requests.append(dict(group=group,ratio=ratio,count=count,label_quotas=quotas,
                                 available_by_label=available,feasible=all(n>=q for n,q in zip(available,quotas))))
    return dict(seed=seed,split_cells=cells,min_cell={name:min(value) for name,value in cells.items()},
                group_request_feasibility=requests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    processors,function_hashes = pure_processors()
    provenance = dict(purpose="Prespecified known-graph new-seed/request confirmation of the unchanged R4 rule",
                       selection="COMPAS and Twitch were selected because their historical U disparities were substantial, not because of PFComp-G results.",
                       scope="Both graphs have prior model results. This batch is new-seed/request confirmation, not unseen-graph confirmation.",
                       no_models_run=True,no_compensation_run=True,
                       processing_source=str(SOURCE),processing_source_sha256=sha(SOURCE),
                       pure_function_sha256=function_hashes,processing_script_sha256=sha(__file__),
                       software=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                       confirmation_seeds=list(SEEDS),graphs={})
    output.mkdir(parents=True,exist_ok=True)
    for name,filenames in FILES.items():
        old_manifest_path = RAW_ROOT.parent/f"{name}_manifest.json"
        old = read_json(old_manifest_path)
        hashes = {filename:sha(RAW_ROOT/filename) for filename in filenames}
        if hashes != old["inputs"]:
            raise ValueError(f"Cached raw inputs differ from the historical manifest: {name}")
        graph = processors[name](RAW_ROOT)
        description = describe(graph)
        if (description["nodes"] != old["nodes"] or description["directed_edge_records"] != old["edge_records"]
                or description["group_label_counts"] != old["input_cells"]):
            raise ValueError(f"Processed graph dimensions differ from the historical manifest: {name}")
        path = output/f"{name}.npz"
        if path.exists():
            with np.load(path) as saved:
                if set(saved.files) != set(graph) or not all(np.array_equal(saved[key],graph[key]) for key in graph):
                    raise ValueError(f"Existing processed data differ: {path}")
        else:
            np.savez_compressed(path,**graph)
        support = [split_support(graph,seed) for seed in SEEDS]
        provenance["graphs"][name] = dict(raw_files={filename:str(RAW_ROOT/filename) for filename in filenames},
                                           raw_sha256=hashes,historical_manifest=str(old_manifest_path),
                                           historical_manifest_sha256=sha(old_manifest_path),
                                           processed_file=str(path),processed_sha256=sha(path),
                                           **description,support_by_seed=support,
                                           minimum_cell_by_split={split:min(row["min_cell"][split] for row in support)
                                                                  for split in ("train","val","audit","test")},
                                           all_group_requests_feasible=all(request["feasible"] for row in support
                                                                           for request in row["group_request_feasibility"]))
        print(name,description,"min_cells",provenance["graphs"][name]["minimum_cell_by_split"],flush=True)
    write_json(output/"provenance.json",provenance)
    print("Prepared both prelisted graphs from cached raw data without running models")


if __name__ == "__main__":
    main()
