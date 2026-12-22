"""Explore group-positive concentrated deletion with shared original models."""

import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("label_deletion_base", HERE / "run.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
study.PROTOCOL_PATH = HERE / "label_deletion_protocol.json"
study.PROTOCOL = json.loads(study.PROTOCOL_PATH.read_text(encoding="utf-8"))
original_request = study.request_indices


def label_deletion_indices(graph, context, request, ratio, adjacency):
    if request == "random":
        return original_request(graph, context, request, ratio, adjacency)
    if request not in ("group0_positive", "group1_positive"):
        raise ValueError(f"Unknown group-positive deletion policy: {request}")
    group = int(request[5])
    train = context["sp"]["train"]
    count = max(1, round(len(train) * ratio))
    pool = train[(graph["s"][train] == group) & (graph["y"][train] == 1)]
    if count >= len(pool):
        return None, dict(reason="insufficient_positive_group_pool", requested=count,
                          available=int(len(pool)), group=group)
    rng = np.random.default_rng(context["seed"] + 781)
    deleted = np.sort(rng.choice(pool, count, replace=False))
    retained = np.setdiff1d(train, deleted)
    degree = np.diff(adjacency.indptr)
    information = dict(count=count, group=group, targeted_label=1,
                       available_positive_group=int(len(pool)),
                       targeted_positive_fraction_deleted=float(count / len(pool)),
                       label_counts=[0, count],
                       group_counts=np.bincount(graph["s"][deleted], minlength=2).tolist(),
                       retained_SY_cells=np.bincount(2 * graph["s"][retained] + graph["y"][retained], minlength=4).tolist(),
                       degree_mean=float(degree[deleted].mean()), degree_sum=int(degree[deleted].sum()))
    return deleted, information


if __name__ == "__main__":
    study.request_indices = label_deletion_indices
    study.main()
