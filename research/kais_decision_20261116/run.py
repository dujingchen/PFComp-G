"""Independent-graph matched evaluation for PFComp-G."""

import argparse
import copy
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch

HERE = Path(__file__).resolve().parent
EXISTING = HERE.parent / 'screening_20261115'
sys.path.insert(0, str(EXISTING))
from analyze import improvement, screen, threshold_pass
import probe

WEIGHTS = (.125, .25, .5, 1.)
SEEDS = list(range(37201, 37217))
DATASETS = ('compas', 'twitch')
METRICS = ('sp', 'eo', 'bacc')


def encoded(frame, continuous, categorical=()):
    x = StandardScaler().fit_transform(frame[list(continuous)])
    if categorical:
        x = np.column_stack((x, pd.get_dummies(frame[list(categorical)].astype(str), dtype=np.float32)))
    return x.astype(np.float32)


def graph(x, y, s, edges):
    edges = edges.maximum(edges.T).tocsr()
    edges.setdiag(0)
    edges.eliminate_zeros()
    edges = edges.tocoo()
    return dict(x=x, y=y.to_numpy(dtype=np.int64), s=s.to_numpy(dtype=np.int64),
                row=edges.row.astype(np.int64), col=edges.col.astype(np.int64))


def compas(path):
    records = pd.read_csv(path / 'compas.csv')
    frame = records.loc[(records['days_b_screening_arrest'].abs() <= 30)
                        & (records['is_recid'] != -1) & (records['c_charge_degree'] != 'O')
                        & records['score_text'].notna()
                        & records['race'].isin(('African-American', 'Caucasian'))]
    x = encoded(frame, ('age', 'priors_count', 'juv_fel_count', 'juv_misd_count', 'juv_other_count'),
                ('sex', 'c_charge_degree'))
    edges = NearestNeighbors(n_neighbors=5, algorithm='brute').fit(x).kneighbors_graph()
    return graph(x, frame['two_year_recid'], frame['race'] == 'Caucasian', edges)


def twitch(path):
    frame = pd.read_csv(path / 'large_twitch_features.csv')
    rng = np.random.default_rng(811)
    indices = np.concatenate([rng.choice(frame.index[frame['language'] == lang], 4000, replace=False)
                              for lang in ('EN', 'ES')])
    sample = frame.loc[indices].sort_values('numeric_id').copy()
    sample['views'] = np.log1p(sample['views'])
    sample['life_time'] = np.log1p(sample['life_time'])
    x = encoded(sample, ('views', 'life_time', 'dead_account', 'affiliate'))
    ids = np.full(frame['numeric_id'].max() + 1, -1, dtype=np.int64)
    ids[sample['numeric_id']] = np.arange(len(sample))
    source, target = ids[pd.read_csv(path / 'large_twitch_edges.csv').to_numpy(dtype=np.int64).T]
    kept = (source >= 0) & (target >= 0)
    edges = sparse.csr_matrix((np.ones(kept.sum(), dtype=bool), (source[kept], target[kept])),
                              shape=(len(x), len(x)))
    return graph(x, sample['mature'], sample['language'] == 'ES', edges)


def compare(audit, references):
    feasible = [i for i, m in enumerate(audit) if all(threshold_pass(m, r) for r in references)]
    if feasible:
        return min(feasible, key=lambda i: (-min(improvement(audit[i], r)[2] for r in references), i)), feasible
    useful = [i for i, m in enumerate(audit) if all(m['bacc'] >= r['bacc'] - .01 - 1e-12 for r in references)]
    if useful:
        return min(useful, key=lambda i: (audit[i]['sp'] + audit[i]['eo'], i)), feasible
    return min(range(len(audit)), key=lambda i: (-audit[i]['bacc'], i)), feasible


def select(audit, references):
    full, simple = audit['Full'], audit['Simple']
    a, af = compare(full, references)
    b, bf = compare(simple, references)
    pairs = []
    for i, j in itertools.product(af, bf):
        differences = [abs(full[i][key] - simple[j][key]) for key in METRICS]
        if max(differences) <= .005 + 1e-12:
            gain = min(improvement(m, r)[2] for m in (full[i], simple[j]) for r in references)
            pairs.append((-gain, max(differences), sum(differences), i, j))
    return (a, b), min(pairs)[-2:] if pairs else None


@torch.no_grad()
def logits(model, data):
    return model.eval()(data['x'], data['edge'])


def evaluate(native, core, context):
    real = probe.real
    model, data, error = real.common.compact(native, native.unlearn(context, 'GNNDelete'), context)
    real.add_audit(data, context)
    seed = context['seed']
    train = data['indices']['train']
    audit = data['indices']['audit'].cpu().numpy()
    test = data['indices']['test'].cpu().numpy()
    u = logits(model, data)
    baseline = probe.measure_short(native, u, data)
    cells = {split: probe.support(data, split) for split in ('train', 'audit')}
    ua = baseline['audit']
    eligible = (min(cells.values()) >= 40 and 0 < ua['positive_rate'] < 1
                and ua['bacc'] >= .55 and (ua['sp'] + ua['eo']) / 2 >= .005)

    def fit(weight, stable, checkpoints):
        candidate = copy.deepcopy(model)
        records, _ = core.fit(candidate, data['x'], data['edge'], data['y'], data['s'], train,
                              weight, checkpoints, .1 if stable else 0., .0001 if stable else 0.,
                              seed + 31571, lambda z: probe.measure_short(native, z, data), lr=.001)
        return candidate, records

    stable, stable_points = fit(0., True, (20, 200))
    models, audits = {}, {}
    for name in ('Full', 'Simple'):
        models[name] = [fit(w, name == 'Full', (20, 200) if name == 'Full' and w == .5 else (200,))
                        for w in WEIGHTS]
        audits[name] = [points[-1]['audit'] for _, points in models[name]]
    fixed_model, fixed_points = models['Full'][WEIGHTS.index(.5)]
    references = (ua, stable_points[-1]['audit'])
    tuned, matched = select(audits, references)
    screened = dict(features={'min_cell': cells},
                    actions={'U': {'baseline': baseline},
                             'StableCE': {'short': {'20': stable_points[0]}},
                             'C': {'short': {'20': fixed_points[0]}}})
    screen_status = screen(screened, 20)

    retrain = native.GCNNet(context['args'], data['x'].shape[1], 2).to(data['x'].device)
    compact_context = dict(data, sp={'train': train, 'val': data['indices']['val']}, redge=data['edge'])
    native.fit_base(retrain, compact_context, train, context['folder'] / 'retained_retrain.pt',
                    seed, real.P['train_epochs'])
    reference = logits(retrain, data)[test].softmax(1)

    def read(candidate, metrics, weight=None):
        z = logits(candidate, data)
        distance = float((z[test].softmax(1) - reference).abs().sum(1).mean())
        return dict(test=native.metric(z, data['y'], data['s'], test),
                    audit=metrics, l1=distance, weight=weight)

    def compare_selected(pair):
        return {name: read(models[name][i][0], audits[name][i], WEIGHTS[i])
                for name, i in zip(('Full', 'Simple'), pair)}

    return dict(dataset=context['dataset'], seed=seed, eligible=eligible, support=cells,
                short20=screen_status == 'pass', short_status=screen_status, compact_error=error,
                actions={'U': read(model, ua), 'StableCE': read(stable, references[1], 0.),
                         'C': read(fixed_model, fixed_points[-1]['audit'], .5)},
                audit_grid=audits, tuned=compare_selected(tuned),
                matched=compare_selected(matched) if matched is not None else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('dataset', choices=DATASETS)
    args = cli.parse_args()
    out, dataset = args.output.resolve(), args.dataset
    real = probe.real
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    sys.path.insert(0, str(probe.BACKEND))
    import native_backend as native
    import compensation_core as core

    raw = out / 'raw'
    inputs = ('compas.csv',) if dataset == 'compas' else ('large_twitch_features.csv', 'large_twitch_edges.csv')
    sources = [Path(__file__), HERE / 'protocol.md', Path(probe.__file__), EXISTING / 'analyze.py',
               Path(real.__file__), real.PROTOCOL, Path(native.__file__), Path(core.__file__)]
    data = {'compas': compas, 'twitch': twitch}[dataset](raw)
    manifest = dict(dataset=dataset, seeds=SEEDS, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                    inputs={name: real.common.sha(raw / name) for name in inputs},
                    sources={path.name: real.common.sha(path) for path in sources},
                    nodes=len(data['y']), edge_records=len(data['row']),
                    input_cells=np.bincount(2 * data['s'] + data['y']).tolist())
    path = out / f'{dataset}_manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Existing manifest mismatch')
    real.common.write_json(path, manifest)
    print(f'GRAPH {dataset}: {manifest["nodes"]} nodes, {manifest["edge_records"]} edge records', flush=True)
    for seed in SEEDS:
        path = out / 'episodes' / dataset / f'{seed}.json'
        if not path.exists():
            context = real.prepare(native, core, data, dataset, seed, out)
            real.common.write_json(path, evaluate(native, core, context))
        print(f'DONE {dataset} {seed}', flush=True)


if __name__ == '__main__':
    main()
