"""GPU study of observable conditions for PFComp-G; see protocol.json."""
import argparse
import copy
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'protocol.json'
P = json.loads(PROTOCOL.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    pending.replace(path)


def load_npz(path):
    with np.load(path) as data:
        return dict(data)


def stage_inputs(archive, raw, dest):
    dest.mkdir(parents=True, exist_ok=True)
    native = archive / 'research/carfgu_compensation_20261023'
    sources = {}
    for name in P['archive_graphs']:
        source = native / f'{name}.npz'
        shutil.copyfile(source, dest / source.name)
        sources[name] = [source]

    credit = archive / 'research/carfgu_redesign_20261023/sources/FairGU/lib_dataset/temp_data/raw_data/credit'
    datasets = {
        'german': (raw, 'Gender', 'GoodCustomer', ['PurposeOfLoan', 'OtherLoansAtStore']),
        'bail': (raw, 'WHITE', 'RECID', ['TIME', 'FOLLOW']),
        'credit': (credit, 'Age', 'NoDefaultNextMonth', ['Single']),
    }
    for name, (folder, sensitive, target, excluded) in datasets.items():
        table_path, edge_path = folder / f'{name}.csv', folder / f'{name}_edges.txt'
        sources[name] = [table_path] if name == 'bail' else [table_path, edge_path]
        frame = pd.read_csv(table_path)
        group = frame[sensitive].map({'Male': 0, 'Female': 1}) if name == 'german' else frame[sensitive]
        y = frame[target].replace({-1: 0}).clip(upper=1).to_numpy(dtype=np.int64)
        s = group.to_numpy(dtype=np.int64)
        x = frame.drop(columns=[target, sensitive, *excluded]).to_numpy(dtype=np.float32)
        x = MinMaxScaler(feature_range=(-1, 1)).fit_transform(x)
        # Rebuild Bail topology without the outcome proxies present in the original graph input.
        if name == 'bail':
            neighbors = NearestNeighbors(n_neighbors=P['bail_knn'], n_jobs=6).fit(x).kneighbors(return_distance=False)
            arcs = np.column_stack([np.repeat(np.arange(len(x)), P['bail_knn']), neighbors.ravel()])
        else:
            arcs = np.loadtxt(edge_path).astype(np.int64)
        # The native GNNDelete adapter requires reciprocal arcs for deletion endpoint bookkeeping.
        arcs = np.concatenate([arcs, arcs[:, ::-1]])
        row, col = np.unique(arcs[arcs[:, 0] != arcs[:, 1]], axis=0).T
        np.savez_compressed(dest / f'{name}.npz', x=x, y=y, s=s, row=row, col=col)

    nba = archive / 'research/carfgu_redesign_20261023/gpu_probe/full_nba.npz'
    sources['nba'] = [nba]
    data = load_npz(nba)
    known = np.flatnonzero(np.isin(data['y'], [0, 1]) & np.isin(data['s'], [0, 1]))
    mapped = np.full(len(data['y']), -1, dtype=np.int64)
    mapped[known] = np.arange(len(known))
    row, col = mapped[data['row']], mapped[data['col']]
    keep = (row >= 0) & (col >= 0) & (row != col)
    x = MinMaxScaler(feature_range=(-1, 1)).fit_transform(data['x'][known])
    np.savez_compressed(dest / 'nba.npz', x=x, y=data['y'][known], s=data['s'][known], row=row[keep], col=col[keep])
    return {name: {str(path): sha(path) for path in paths} for name, paths in sources.items()}


def describe(data):
    y, s, row, col = (data[key] for key in ('y', 's', 'row', 'col'))
    assert set(np.unique(y)) == {0, 1} and set(np.unique(s)) == {0, 1}
    assert np.isfinite(data['x']).all()
    assert row.min() >= 0 and col.min() >= 0 and row.max() < len(y) and col.max() < len(y)
    edge = row != col
    return dict(nodes=len(y), arcs=int(edge.sum()), s_minor=float(min(s.mean(), 1 - s.mean())),
                label_rate_gap=float(abs(y[s == 0].mean() - y[s == 1].mean())),
                s_homophily=float((s[row[edge]] == s[col[edge]]).mean()),
                label_homophily=float((y[row[edge]] == y[col[edge]]).mean()),
                min_positive_cell=min(int(((s == group) & (y == 1)).sum()) for group in [0, 1]))


def compact(native, model, context):
    device = context['x'].device
    kept = np.setdiff1d(np.arange(len(context['y'])), context['deleted'])
    ids = torch.as_tensor(kept, device=device)
    index = torch.full((len(context['y']),), -1, device=device, dtype=torch.long)
    index[ids] = torch.arange(len(kept), device=device)
    edge = index[context['redge']]
    assert (edge >= 0).all()
    fields = {key: context[key][ids].clone() for key in ('x', 'y', 's')}
    fields['edge'] = edge
    fields['indices'] = {key: index[torch.as_tensor(value, device=device)] for key, value in {
        'train': context['retain'], 'val': context['sp']['val'], 'test': context['sp']['frozen_test'],
    }.items()}
    for indices in fields['indices'].values():
        assert (indices >= 0).all()
    result = copy.deepcopy(model).eval()
    for key in ('deletion1', 'deletion2'):
        if hasattr(result, key):
            getattr(result, key).mask = getattr(model, key).mask[ids].clone()
    with torch.no_grad():
        difference = float((result(fields['x'], edge) - native.predict(model, context)[ids]).abs().max())
    if difference > 1e-4:
        raise ValueError(f'Compaction changed logits by {difference}')
    return result, fields, difference


def group_indices(fields, split):
    ids = fields['indices'][split]
    groups = [ids[fields['s'][ids] == group] for group in [0, 1]]
    positives = [indices[fields['y'][indices] == 1] for indices in groups]
    if any(len(indices) == 0 for indices in groups + positives):
        raise ValueError(f'Empty group or positive cell in {split}')
    return groups + positives


def gaps(probabilities, groups):
    values = [probabilities[indices].mean() for indices in groups]
    return torch.stack([values[0] - values[1], values[2] - values[3]])


def vector_cosine(left, right):
    left = torch.cat([value.flatten() for value in left])
    right = torch.cat([value.flatten() for value in right])
    return float(F.cosine_similarity(left, right, dim=0))


def before_compensation(model, fields, val):
    train, validation = [group_indices(fields, split) for split in ['train', 'val']]
    model.eval()
    logits = model(fields['x'], fields['edge'])
    probability = logits.softmax(dim=1)[:, 1]
    train_soft, val_soft = gaps(probability, train), gaps(probability, validation)
    hard_val = gaps(logits.argmax(dim=1).float(), validation)
    train_ids = fields['indices']['train']
    ce = F.cross_entropy(logits[train_ids], fields['y'][train_ids])
    params = tuple(param for param in model.parameters() if param.requires_grad)
    grad_train = torch.autograd.grad(train_soft.abs().sum(), params, retain_graph=True)
    grad_val = torch.autograd.grad(val_soft.abs().sum(), params, retain_graph=True)
    grad_ce = torch.autograd.grad(ce, params)
    return dict(val_gap=(val['sp'] + val['eo']) / 2,
                min_val_cell=min(len(cell) for cell in validation[2:]),
                train_val_signed_alignment=float(((train_soft * val_soft) > 0).float().mean()),
                val_soft_hard_alignment=float(((val_soft * hard_val) > 0).float().mean()),
                grad_cosine=vector_cosine(grad_train, grad_val),
                ce_fair_cosine=vector_cosine(grad_train, grad_ce),
                near_threshold=float(((probability[fields['indices']['val']] - 0.5).abs()
                                      <= P['near_threshold_band']).float().mean()))


@torch.no_grad()
def evaluate(native, model, fields):
    model.eval()
    logits = model(fields['x'], fields['edge'])
    p = logits.softmax(dim=1)[:, 1]
    values = {}
    for split in ('train', 'val', 'test'):
        values[f'{split}_soft'] = float(gaps(p, group_indices(fields, split)).abs().sum())
        if split != 'train':
            indices = fields['indices'][split].cpu().numpy()
            values[split] = native.metric(logits, fields['y'], fields['s'], indices)
    return values


def run_episode(native, core, context, backend):
    unlearned, fields, difference = compact(native, native.unlearn(context, backend), context)
    actions = {'U': evaluate(native, unlearned, fields)}
    features = before_compensation(unlearned, fields, actions['U']['val'])
    for action in ('StableCE', 'CE', 'C', 'Mild'):
        model = copy.deepcopy(unlearned)
        weight = P['weights'].get(action, {}).get(backend, 0.0)
        kl, prox = (0.0, 0.0) if action == 'CE' else (P['kl'], P['prox'])
        core.fit(model, fields['x'], fields['edge'], fields['y'], fields['s'], fields['indices']['train'],
                 weight, (P['steps'],), kl, prox, context['seed'] + 31571, lambda _: {}, lr=P['lr'])
        actions[action] = evaluate(native, model, fields)
    return dict(features=features, actions=actions, compact_max_error=difference)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--inputs', type=Path, required=True)
    cli.add_argument('--datasets', nargs='+', choices=P['fresh_graphs'] + P['archive_graphs'])
    args = cli.parse_args()
    archive, output, inputs = (path.resolve() for path in (args.archive, args.output, args.inputs))
    base = archive / 'research/carfgu_compensation_20261023'
    sys.path.insert(0, str(base))
    import native_backend as native
    sys.path.insert(0, str(HERE.parent / 'carfgu_compensation_20261023'))
    import compensation_core as core

    if not torch.cuda.is_available():
        raise RuntimeError('This protocol requires a CUDA device')
    torch.set_num_threads(6)
    stage = output / 'staged_data'
    manifest = output / 'manifest.json'
    code_hashes = {str(path): sha(path) for path in [PROTOCOL, Path(__file__).resolve(), Path(native.__file__), Path(core.__file__)]}
    if manifest.exists():
        expected = json.loads(manifest.read_text(encoding='utf-8'))
        if expected['code_sha256'] != code_hashes:
            raise ValueError('Code or protocol changed; use a new output directory')
    else:
        sources = stage_inputs(archive, inputs, stage)
        write_json(manifest, dict(code_sha256=code_hashes, raw_sha256=sources,
                                  staged_sha256={path.stem: sha(path) for path in stage.glob('*.npz')},
                                  torch=torch.__version__, gpu=torch.cuda.get_device_name(0), protocol=P))
    native.ROOT = stage
    datasets = args.datasets or P['fresh_graphs'] + P['archive_graphs']
    structures = {name: describe(load_npz(stage / f'{name}.npz')) for name in datasets}
    print(f'GPU: {torch.cuda.get_device_name(0)}. Data: {structures}', flush=True)
    archived_models = archive / 'research/kais_submission_20261024/experiments/replication/models'
    for name in datasets:
        fresh = name in P['fresh_graphs']
        for seed in P['fresh_seeds' if fresh else 'archive_seeds']:
            result_path = output / 'episodes' / name / f'{seed}.json'
            if result_path.exists():
                continue
            start = time.perf_counter()
            print(f'START {name} {seed}', flush=True)
            if not fresh:
                cached = Path(name) / f'seed_{seed}' / 'random_0.01'
                target = output / 'models' / cached
                target.mkdir(parents=True, exist_ok=True)
                for state in ['original', 'retrain', *P['backends'][name]]:
                    for ext in ['.pt', '.json']:
                        shutil.copyfile(archived_models / cached / (state + ext), target / (state + ext))
            context = native.prepare(name, seed, output / 'models', P['ratio'], P['request'],
                                     train_epochs=P['train_epochs'], unlearn_epochs=P['unlearn_epochs'])
            if not fresh:
                assert np.array_equal(context['deleted'], np.load(archived_models / cached / 'deleted.npy'))
                source_splits = load_npz(archived_models / cached / 'splits.npz')
                assert all(np.array_equal(value, source_splits[key]) for key, value in context['sp'].items())
            backends = {backend: run_episode(native, core, context, backend) for backend in P['backends'][name]}
            wall = time.perf_counter() - start
            write_json(result_path, dict(dataset=name, seed=seed, fresh=fresh, structure=structures[name],
                                         backends=backends, wall_seconds=wall))
            del context
            torch.cuda.empty_cache()
            print(f'DONE {name} {seed}: {wall:.1f}s', flush=True)


if __name__ == '__main__':
    main()
