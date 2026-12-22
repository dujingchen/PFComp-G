"""Prepare the two preselected R4 confirmation campuses without model fitting.

Reuses the original fixed-commit download and transformation functions. Campus
selection is supplied by the experiment owner before any model output exists.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

import prepare_new_graphs as shared


CAMPUSES = {"princeton": "Princeton12", "yale": "Yale4"}
DEFAULT_OUTPUT = shared.ROOT / "local_archive/scenario_20261121/reliability_new_graphs"


def check_graph(data, original_ids):
    n = len(data["y"])
    assert len(data["s"]) == len(data["x"]) == len(original_ids) == n
    assert len(np.unique(original_ids)) == n
    assert np.isfinite(data["x"]).all()
    assert set(np.unique(data["s"])) == {0, 1}
    assert set(np.unique(data["y"])) == {0, 1}
    row, col = data["row"], data["col"]
    assert row.min() >= 0 and col.min() >= 0 and row.max() < n and col.max() < n
    assert (row != col).all()
    encoded = row * n + col
    assert len(np.unique(encoded)) == len(encoded)
    assert np.array_equal(np.sort(encoded), np.sort(col * n + row))
    cells = np.bincount(2 * data["s"] + data["y"], minlength=4)
    support = []
    # Seeds are used only to verify stratified sample support, never to fit or
    # select a model. The prescribed campuses are retained regardless of results.
    for seed in range(38301, 38321):
        ids = np.arange(n)
        strata = 2 * data["y"] + data["s"]
        rest, test = train_test_split(ids, test_size=.2, stratify=strata, random_state=seed)
        train, held = train_test_split(rest, test_size=.375, stratify=strata[rest], random_state=seed + 1)
        val, audit = train_test_split(held, test_size=.5, stratify=strata[held], random_state=seed + 2)
        splits = dict(train=train, val=val, audit=audit, test=test)
        assert len(set(np.concatenate(list(splits.values())))) == n
        support.append(dict(seed=seed, cells={name: np.bincount(2 * data["s"][idx] + data["y"][idx],
                                                              minlength=4).tolist()
                                             for name, idx in splits.items()}))
    minimum = {name: min(min(check["cells"][name]) for check in support)
               for name in ("train", "val", "audit", "test")}
    return dict(nodes=n, cell_order=["S0Y0", "S0Y1", "S1Y0", "S1Y1"],
                group_label_counts=cells.tolist(), feature_dtype=str(data["x"].dtype),
                symmetric_edges=True, self_loops=0, duplicate_arcs=0,
                support_only_seeds=list(range(38301, 38321)),
                split_proportions=[.5, .15, .15, .2], min_cell_across_support_seeds=minimum,
                all_audit_cells_at_least_40=minimum["audit"] >= 40,
                models_fitted=0, split_checks=support)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        purpose="Preselected untouched graphs for reliability-hypothesis confirmation",
        selection="Princeton12 and Yale4 fixed by the experiment owner before model evaluation; no replacement based on outcome",
        no_models_fitted=True, no_confirmation_results_read=True,
        dataset_paper=shared.PAPER_URL,
        academic_catalog=shared.CATALOG_URL,
        original_author_download=shared.ORIGINAL_URL,
        original_archive_record=shared.ARCHIVE_URL,
        retrieval="Fixed-commit original-MAT mirror reused from prepare_new_graphs.py",
        mirror_commit=shared.COMMIT, mirror_root=shared.MIRROR_ROOT,
        task="Years 2008-2009 versus 2006-2007",
        sensitive_group="Original gender code 2 versus 1; no inferred code meaning",
        filtering="Known gender code 1/2 and cohorts 2006-2009",
        features="Same one-hot local_info columns 0,2,3,4 as the original preparation",
        edges="Induced original friendship graph, symmetrized, with self-loops removed",
        processing_code_sha256=shared.sha256(Path(__file__).resolve()),
        shared_processing_code=str(Path(shared.__file__).resolve()),
        shared_processing_code_sha256=shared.sha256(Path(shared.__file__).resolve()),
        graphs={},
    )
    validation = {}
    for name, campus in CAMPUSES.items():
        url = f"{shared.MIRROR_ROOT}/{campus}.mat"
        source = raw / f"{campus}.mat"
        shared.download(url, source)
        data, ids, info = shared.make_graph(source)
        destination = output / f"{name}.npz"
        np.savez_compressed(destination, **data)
        id_file = output / f"{name}_original_node_ids.npy"
        np.save(id_file, ids)
        validation[name] = check_graph(data, ids)
        provenance["graphs"][name] = dict(
            campus=campus, source_url=url, raw_file=str(source), raw_sha256=shared.sha256(source),
            processed_file=str(destination), processed_sha256=shared.sha256(destination),
            original_node_ids_file=str(id_file), original_node_ids_sha256=shared.sha256(id_file), **info,
        )
        # Write after each campus so a completed first input is available even if
        # downloading the second input requires a retry.
        (output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(name, json.dumps(info), "min_audit_cell", validation[name]["min_cell_across_support_seeds"]["audit"], flush=True)


if __name__ == "__main__":
    main()
