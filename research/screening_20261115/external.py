"""Run the frozen short screening rule on two external similarity graphs."""

import argparse
import io
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch

import analyze
import probe

SEEDS = tuple(range(37001, 37009))
DATASETS = ('bank', 'diabetes')


def read_bank(path):
    with zipfile.ZipFile(path) as archive:
        if 'bank-full.csv' in archive.namelist():
            frame = pd.read_csv(archive.open('bank-full.csv'), sep=';')
        else:
            name = next(name for name in archive.namelist() if name.endswith('bank.zip'))
            with zipfile.ZipFile(io.BytesIO(archive.read(name))) as nested:
                frame = pd.read_csv(nested.open('bank-full.csv'), sep=';')
    return (frame, (frame['age'] >= 35).astype(int), (frame['y'] == 'yes').astype(int),
            ('balance', 'pdays', 'previous'),
            ('job', 'marital', 'education', 'default', 'housing', 'loan', 'poutcome'))


def read_diabetes(path):
    with zipfile.ZipFile(path) as archive:
        name = next(name for name in archive.namelist() if name.endswith('diabetic_data.csv'))
        frame = pd.read_csv(archive.open(name), low_memory=False)
    frame = frame.sort_values('encounter_id').drop_duplicates('patient_nbr')
    frame = frame.loc[frame['race'].isin(('AfricanAmerican', 'Caucasian'))].reset_index(drop=True)
    return (frame, (frame['race'] == 'Caucasian').astype(int),
            (frame['readmitted'] == '<30').astype(int),
            ('time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
             'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses'),
            ('age', 'gender', 'admission_type_id', 'diabetesMed'))


def make_graph(loader, path):
    frame, group, label, numeric, categorical = loader(path)
    rng = np.random.default_rng(811)
    ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(group == g), 4000, replace=False)
                                  for g in (0, 1)]))
    sample = frame.iloc[ids]
    features = np.hstack((StandardScaler().fit_transform(sample[list(numeric)]),
                          pd.get_dummies(sample[list(categorical)].astype(str), dtype=np.float32)))
    x = features.astype(np.float32)
    s, y = group.to_numpy()[ids], label.to_numpy()[ids]
    adj = NearestNeighbors(n_neighbors=5, algorithm='brute').fit(x).kneighbors_graph()
    adj = adj.maximum(adj.T).tocoo()
    assert not (adj.row == adj.col).any()
    return dict(x=x, y=y.astype(np.int64), s=s.astype(np.int64),
                row=adj.row.astype(np.int64), col=adj.col.astype(np.int64))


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
    paths = {name: out / f'{name}.zip' for name in DATASETS}
    sources = [Path(__file__), Path(probe.__file__), Path(analyze.__file__),
               Path(real.__file__), real.PROTOCOL, Path(core.__file__), Path(native.__file__),
               Path(__file__).with_name('external_protocol.md')]
    manifest = dict(seeds=SEEDS, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                    deterministic=True, data_sha256={k: real.common.sha(p) for k, p in paths.items()},
                    source_sha256={p.name: real.common.sha(p) for p in sources})
    previous = out / 'manifest.json'
    if previous.exists() and json.loads(previous.read_text(encoding='utf-8')) != json.loads(json.dumps(manifest)):
        raise ValueError('Existing manifest mismatch')
    real.common.write_json(previous, manifest)
    result = {}
    for name, loader in zip(DATASETS, (read_bank, read_diabetes)):
        data = make_graph(loader, paths[name])
        print(name, len(data['y']), len(data['row']), np.bincount(2 * data['s'] + data['y']), flush=True)
        rows = []
        for seed in SEEDS:
            path = out / 'episodes' / name / f'{seed}.json'
            if not path.exists():
                context = real.prepare(native, core, data, name, seed, out)
                real.common.write_json(path, probe.episode(native, core, context))
            row = json.loads(path.read_text(encoding='utf-8'))
            assert (row['dataset'], row['seed']) == (name, seed)
            rows.append(row)
            print(f'DONE {name} {seed}', flush=True)
        result[name] = dict(analyze.summarize(rows), nodes=len(data['y']), edge_records=len(data['row']),
                            input_cells=np.bincount(2*data['s'] + data['y']).tolist())
        real.common.write_json(out / 'summary.json', result)


if __name__ == '__main__':
    main()
