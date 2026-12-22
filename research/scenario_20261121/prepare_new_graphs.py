"""Prepare the two prespecified Facebook100 graphs without fitting any model.

The task, groups, features and filtering follow screening_20261115/social.py.
The campuses are fixed before inspection of model outcomes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[2]
COMMIT = "a30d7f4601d50f835b8d0c672efc5b6c4bf0d6bc"
MIRROR_ROOT = (
    "https://raw.githubusercontent.com/Pchambet/facebook100-social-structure/"
    + COMMIT
    + "/data/facebook100"
)
CAMPUSES = {"rice": "Rice31", "mit": "MIT8"}
CATALOG_URL = "https://networks.skewed.de/net/facebook100"
ORIGINAL_URL = "http://people.maths.ox.ac.uk/~porterm/data/facebook100.zip"
ARCHIVE_URL = "https://archive.org/details/oxford-2005-facebook-matrix"
PAPER_URL = "https://arxiv.org/abs/1102.2166"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, path):
    if path.exists():
        return
    pending = path.with_suffix(".download")
    with requests.get(url, timeout=60, stream=True) as response:
        response.raise_for_status()
        with pending.open("wb") as destination:
            for block in response.iter_content(1024 * 1024):
                if block:
                    destination.write(block)
    pending.replace(path)


def make_graph(path):
    original = loadmat(path)
    metadata = original["local_info"]
    adjacency = original["A"].tocsr()
    if metadata.shape[0] != adjacency.shape[0] or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("Metadata and adjacency shapes differ")
    if metadata.shape[1] < 7:
        raise ValueError("Expected the original Facebook100 metadata columns")
    year = metadata[:, 5]
    gender = metadata[:, 1]
    keep = np.flatnonzero(np.isin(year, (2006, 2007, 2008, 2009)) & np.isin(gender, (1, 2)))
    selected = pd.DataFrame(metadata[keep][:, (0, 2, 3, 4)].astype(str))
    x = pd.get_dummies(selected, dtype=np.float32).to_numpy(dtype=np.float32)
    induced = adjacency[keep][:, keep]
    induced = induced.maximum(induced.T)
    induced.setdiag(0)
    induced.eliminate_zeros()
    edges = induced.tocoo()
    data = dict(
        x=x,
        y=(year[keep] >= 2008).astype(np.int64),
        s=(gender[keep] == 2).astype(np.int64),
        row=edges.row.astype(np.int64),
        col=edges.col.astype(np.int64),
    )
    if not np.isfinite(x).all() or set(np.unique(data["y"])) != {0, 1}:
        raise ValueError("Invalid feature or target array")
    cells = np.bincount(2 * data["s"] + data["y"], minlength=4)
    if np.any(cells == 0):
        raise ValueError("An (S,Y) cell is empty")
    info = dict(
        raw_nodes=int(metadata.shape[0]),
        raw_undirected_edges=int(adjacency.nnz // 2),
        nodes=len(keep),
        feature_dimensions=int(x.shape[1]),
        directed_edge_records=int(edges.nnz),
        undirected_edges=int(edges.nnz // 2),
        cell_order=["S0Y0", "S0Y1", "S1Y0", "S1Y1"],
        group_label_counts=cells.tolist(),
        smallest_group_label_count=int(cells.min()),
    )
    return data, keep, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "local_archive/scenario_20261121/new_graphs",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    previous_transform = ROOT / "research/screening_20261115/social.py"
    provenance = dict(
        purpose="Two prespecified raw-relationship graphs for held-out scenario confirmation",
        selection="Rice31 and MIT8 fixed before model fitting; no outcome-based graph selection",
        no_models_fitted=True,
        dataset_paper=PAPER_URL,
        original_author_download=ORIGINAL_URL,
        original_archive_record=ARCHIVE_URL,
        academic_catalog=CATALOG_URL,
        retrieval="Public fixed-commit original-MAT mirror linked by the academic catalog",
        mirror_commit=COMMIT,
        data_rights="Preserve original Facebook100 access and reuse terms; local research copy only",
        task="Cohort classification: years 2008-2009 versus 2006-2007",
        sensitive_group="Original gender code 2 versus code 1; code meanings are not inferred",
        filtering="Keep only years 2006-2009 and gender codes 1/2",
        features="One-hot local_info columns 0,2,3,4; exclude gender, year and high-school column",
        edges="Induced original friendship edges; symmetrize and remove self-loops",
        processing_code_sha256=sha256(Path(__file__).resolve()),
        previous_transform_code_sha256=sha256(previous_transform),
        graphs={},
    )
    for name, campus in CAMPUSES.items():
        url = f"{MIRROR_ROOT}/{campus}.mat"
        path = raw / f"{campus}.mat"
        download(url, path)
        data, original_ids, info = make_graph(path)
        destination = output / f"{name}.npz"
        np.savez_compressed(destination, **data)
        np.save(output / f"{name}_original_node_ids.npy", original_ids)
        provenance["graphs"][name] = dict(
            campus=campus, source_url=url, raw_file=str(path),
            raw_sha256=sha256(path), processed_file=str(destination),
            processed_sha256=sha256(destination), **info,
        )
        print(name, json.dumps(info), flush=True)
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
