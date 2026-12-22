"""External screening on two Facebook100 campus graphs with original edges."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch

import analyze
import probe

# Select campuses by archive availability, graph size, and audit cell support.
# Use each campus in full after filtering to the four prespecified cohorts.
CAMPUSES = ('amherst', 'johns_hopkins')
SEEDS = tuple(range(37101, 37107))


def make_graph(path):
    mat = loadmat(path)
    metadata = mat['local_info']
    year = metadata[:, 5]
    gender = metadata[:, 1]
    keep = np.flatnonzero(np.isin(year, [2006, 2007, 2008, 2009]) & np.isin(gender, [1, 2]))
    selected = pd.DataFrame(metadata[keep][:, [0, 2, 3, 4]].astype(str))
    x = pd.get_dummies(selected, dtype=np.float32).to_numpy(dtype=np.float32)
    adjacency = mat['A'].tocsr()[keep][:, keep]
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    edges = adjacency.tocoo()
    return dict(x=x, y=(year[keep] >= 2008).astype(np.int64),
                s=(gender[keep] == 2).astype(np.int64),
                row=edges.row.astype(np.int64), col=edges.col.astype(np.int64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    real = probe.real
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(probe.BACKEND))
    import native_backend as native
    import compensation_core as core

    torch.set_num_threads(4)
    paths = {name: out / f'{name}.mat' for name in CAMPUSES}
    sources = [Path(__file__), Path(probe.__file__), Path(analyze.__file__),
               Path(real.__file__), real.PROTOCOL, Path(core.__file__), Path(native.__file__)]
    manifest = dict(seeds=list(SEEDS), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                    deterministic=True, data_sha256={k: real.common.sha(p) for k, p in paths.items()},
                    source_sha256={p.name: real.common.sha(p) for p in sources})
    record = out / 'manifest.json'
    if record.exists() and json.loads(record.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Existing manifest mismatch')
    real.common.write_json(record, manifest)
    result = {}
    for name, path in paths.items():
        data = make_graph(path)
        cells = np.bincount(2 * data['s'] + data['y']).tolist()
        print(name, len(data['y']), len(data['row']), cells, flush=True)
        rows = []
        for seed in SEEDS:
            episode_path = out / 'episodes' / name / f'{seed}.json'
            if not episode_path.exists():
                context = real.prepare(native, core, data, name, seed, out)
                real.common.write_json(episode_path, probe.episode(native, core, context))
            row = json.loads(episode_path.read_text(encoding='utf-8'))
            assert (row['dataset'], row['seed']) == (name, seed)
            rows.append(row)
            print(f'DONE {name} {seed}', flush=True)
        result[name] = dict(analyze.summarize(rows), nodes=len(data['y']), edge_records=len(data['row']),
                            input_cells=cells)
        real.common.write_json(out / 'summary.json', result)


if __name__ == '__main__':
    main()
