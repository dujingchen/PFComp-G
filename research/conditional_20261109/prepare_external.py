"""Convert Qian et al.'s published Sport/Occupation graph files for PFComp-G.

Put the official CSV and edge files listed in DATASETS in the supplied raw
directory, using their original names with optional .download suffixes.
Use a separate output directory to reproduce the staged benchmark files.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE = "https://drive.usercontent.google.com/download?id={}"
DATASETS = {
    "sport": {
        "label": "sport",
        "sensitive": "race",
        "nodes": 3508,
        "csv": "1bkb2dyfFXQXBg8H3TuKsKNAjQHH4N8K_",
        "edges": "1mRsa35_4GAtHX7zRb-f6MYBjev1-iNVQ",
    },
    "occupation": {
        "label": "area",
        "sensitive": "gender",
        "nodes": 6951,
        "csv": "1l_gzDbtmV59WIY0emc2GAMivzGEjiLog",
        "edges": "1cD-GsCoihVsVGIrH_OWnAq_9D34LiHcO",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_path(root, name):
    path = root / name
    return path if path.is_file() else root / f"{name}.download"


def convert(name, spec, raw_root, output_root):
    csv_path = raw_path(raw_root, f"{name}.csv")
    edges_path = raw_path(raw_root, f"{name}_edges.txt")
    fields = [str(i) for i in range(768)]
    label, sensitive = spec["label"], spec["sensitive"]
    frame = pd.read_csv(
        csv_path,
        usecols=["user_id", label, sensitive, *fields],
        dtype={"user_id": np.int64, label: np.int64, sensitive: np.int64},
    )
    source_node_rows = len(frame)
    ambiguous = frame.loc[frame["user_id"].duplicated(keep=False)]
    duplicate_id_count = int(ambiguous["user_id"].nunique())
    if duplicate_id_count and name != "occupation":
        raise ValueError(f"Unexpected duplicate node IDs in {name}")
    conflicting = ambiguous.groupby("user_id")[[label, sensitive]].nunique()
    conflicting_y = int((conflicting[label] > 1).sum())
    conflicting_s = int((conflicting[sensitive] > 1).sum())
    if duplicate_id_count:
        frame = frame.loc[~frame["user_id"].duplicated(keep=False)]
    n = len(frame)
    ids = pd.Index(frame["user_id"])
    x = np.ascontiguousarray(frame[fields].to_numpy(dtype=np.float32))
    y, s = (frame[key].to_numpy(dtype=np.int64) for key in (label, sensitive))
    if source_node_rows != spec["nodes"] or not ids.is_unique or not np.isfinite(x).all():
        raise ValueError(f"Invalid node or feature data in {name}")
    for code in (y, s):
        if set(np.unique(code)) != {0, 1}:
            raise ValueError(f"Nonbinary or missing group in {name}")
        if any(np.array_equal(x[:, j], variant) for j in range(x.shape[1]) for variant in (code, 1 - code)):
            raise ValueError(f"Direct binary code in {name} feature matrix")
    raw_edges = np.loadtxt(edges_path, dtype=np.int64, ndmin=2)
    if raw_edges.shape[1] != 2:
        raise ValueError(f"Edge file lacks two columns for {name}")
    mapped = ids.get_indexer(raw_edges.ravel()).reshape(-1, 2).astype(np.int64)
    known = (mapped >= 0).all(axis=1)
    if not known.all() and not np.isin(raw_edges[mapped < 0], ambiguous["user_id"].to_numpy()).all():
        raise ValueError(f"Unknown edge endpoints for {name}")
    mapped = mapped[known]
    u, v = mapped.T
    nonloop = u != v
    u, v = u[nonloop], v[nonloop]
    arcs = np.unique(np.concatenate((u * n + v, v * n + u)))
    row, col = np.divmod(arcs, n)
    if not np.array_equal(np.sort(col * n + row), arcs):
        raise ValueError(f"Nonreciprocal arc for {name}")

    path = output_root / f"{name}.npz"
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as output:
        np.savez_compressed(output, x=x, y=y, s=s, row=row, col=col)
    tmp.replace(path)
    return {
        "dataset": name,
        "official_repository": "https://github.com/XweiQ/Benchmark-GraphFairness",
        "paper": "https://arxiv.org/abs/2403.06017",
        "raw": {
            key: {"url": SOURCE.format(spec[key]) + "&export=download&confirm=t", "sha256": sha256(file), "bytes": file.stat().st_size}
            for key, file in (("csv", csv_path), ("edges", edges_path))
        },
        "output": {"file": path.name, "sha256": sha256(path), "nodes": n, "features": x.shape[1], "reciprocal_unique_arcs": len(row)},
        "raw_edge_rows": len(raw_edges),
        "raw_loop_rows": int((~nonloop).sum()),
        "raw_node_rows": source_node_rows,
        "removed_duplicate_ids": duplicate_id_count,
        "removed_duplicate_rows": len(ambiguous),
        "duplicate_ids_conflicting_y": conflicting_y,
        "duplicate_ids_conflicting_s": conflicting_s,
        "removed_incident_edge_rows": int((~known).sum()),
        "label_column": label,
        "sensitive_column": sensitive,
        "raw_binary_codes_preserved": True,
        "group_label_counts": {f"s={a},y={b}": int(np.sum((s == a) & (y == b))) for a in (0, 1) for b in (0, 1)},
        "preprocessing": [
            "Use only published BERT embedding coordinate columns 0–767 as unnormalized float32 features.",
            "Exclude user IDs, duplicate serialized embeddings, and direct sensitive and label columns.",
            "Remove all rows and incident edges for duplicated Occupation IDs, which have conflicting source metadata, to preserve one node per person.",
            "Map edge endpoints by user ID and publish reciprocal deduplicated arcs without self-loops; the model applies its own self-loop convention.",
        ],
        "caveats": [
            "Published Twitter BERT embeddings may naturally encode topical and demographic proxies; there is no audit of original tweet text.",
            "Sport and Occupation are both from Twitter and do not represent independent platform families.",
            "The staged Sport IDs overlap with 295 of the 313 labeled users in the earlier NBA graph; the labels, features, and edge sets differ. Occupation shares no IDs with that NBA graph.",
            "Local research use only; author repository and Drive do not establish redistribution rights for derivative Twitter data.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifests = [convert(name, spec, args.raw, args.output) for name, spec in DATASETS.items()]
    (args.output / "provenance.json").write_text(json.dumps(manifests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in manifests:
        print(item["output"], item["group_label_counts"])


if __name__ == "__main__":
    main()
