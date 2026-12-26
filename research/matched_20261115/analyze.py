"""Paired metrics and held-out-seed deletion/retained-member diagnostics."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_1samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get('PFCOMP_ARCHIVE', HERE.parents[1]))
DATASETS = ('pokec_z', 'pokec_n', 'income')
BACKENDS = ('FIM', 'GNNDelete')
SEEDS = range(23001, 23021)
METRICS = ('sp', 'eo', 'eod', 'bacc', 'worst_group_bacc', 'R_l1', 'R_kl', 'matched_l1', 'matched_kl')


def paired(left, right):
    a, b = np.asarray(left), np.asarray(right)
    d = a-b
    m = d.mean()
    se = d.std(ddof=1) / np.sqrt(len(d))
    margin = t.ppf(.975, len(d)-1) * se
    p = float(ttest_1samp(d, 0).pvalue) if se else (1.0 if m == 0 else 0.0)
    return dict(full=float(a.mean()), simple=float(b.mean()), delta=float(m),
                lower=float(m-margin), upper=float(m+margin), p=p,
                positive=int((d>0).sum()), negative=int((d<0).sum()), n=len(d))


def get_rows(root):
    all_rows = {}
    for ds in DATASETS:
        for seed in SEEDS:
            path = root/ds/ds/str(seed)/'complete.json'
            for row in json.loads(path.read_text(encoding='utf-8')):
                cell = row['dataset'], row['backend'], row['seed'], row['state']
                if cell in all_rows:
                    raise ValueError(f'Duplicate row: {cell}')
                all_rows[cell] = row
    expected = {(ds, be, seed, st) for ds in DATASETS for be in BACKENDS for seed in SEEDS
                for st in ('U', 'R', 'Full', 'Simple', 'RFull', 'RSimple')}
    if all_rows.keys() != expected:
        raise ValueError('Incomplete paired cohort')
    return all_rows


def summarize(root):
    rows = get_rows(root)
    groups = {}
    primary = []
    for ds in DATASETS:
        for be in BACKENDS:
            results = {}
            for metric in METRICS:
                series = [[rows[ds,be,s,k][metric] for s in SEEDS] for k in ('Full', 'Simple')]
                results[metric] = paired(*series)
                if metric in ('sp', 'eo', 'bacc'):
                    primary.append(results[metric])
            results['baseline_U'] = {metric: float(np.mean([rows[ds,be,s,'U'][metric] for s in SEEDS]))
                                     for metric in ('sp', 'eo', 'eod', 'bacc', 'R_l1')}
            groups[f'{ds}/{be}'] = results
    cumulative = 0.
    for i, p in enumerate(sorted(primary, key=lambda item: item['p'])):
        cumulative = max(cumulative, min(1., (len(primary)-i)*p['p']))
        p['holm_p'] = cumulative
    (root/'metrics.json').write_text(json.dumps(groups, indent=2, allow_nan=False), encoding='utf-8')


def xy(cell, state, pair):
    if pair.shape[1] == 0:
        raise ValueError('Empty matched set')
    ids = pair.ravel()
    indices = np.searchsorted(cell['ids'], ids)
    assert np.array_equal(cell['ids'][indices], ids)
    return cell[state][indices], np.repeat([1, 0], pair.shape[1])


def mia(root, dataset):
    target = root/f'mia_{dataset}.json'
    cells = {}
    for seed in SEEDS:
        with np.load(root/dataset/dataset/str(seed)/'features.npz') as src:
            cells[seed] = dict(src)
    results = []
    for be in BACKENDS:
        for seed, cell in cells.items():
            # The inherited extractor excludes this seed's test nodes. Also exclude
            # those IDs from other seeds' fitted shadow pairs, alongside target IDs.
            blocked = np.unique(np.concatenate([cell['deleted'].ravel(), cell['retained'].ravel()]))
            model_dir = ARCHIVE/'research'/'replication_20261024'/'experiments'/'replication'/'models'
            with np.load(model_dir/dataset/f'seed_{seed}'/'random_0.01'/'splits.npz') as split:
                blocked = np.union1d(blocked, split['frozen_test'])
            for name in ('U', 'Full', 'Simple'):
                state = f'{be}_{name}'
                for role in ('deleted', 'retained'):
                    all_x, all_y = [], []
                    for other_seed, shadow in cells.items():
                        if seed == other_seed:
                            continue
                        pair = shadow[f'shadow_{role}']
                        pair = pair[:, ~np.isin(pair, blocked).any(axis=0)]
                        if pair.shape[1]:
                            x, y = xy(shadow, state, pair)
                            all_x.append(x)
                            all_y.append(y)
                    model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7, l2_regularization=1., random_state=712)
                    x, y = xy(cell, state, cell[role])
                    fitted = np.concatenate(all_y)
                    with threadpool_limits(limits=1):
                        model.fit(np.concatenate(all_x), fitted)
                        prob = model.predict_proba(x)[:,1]
                    results.append(dict(dataset=dataset, backend=be, seed=seed, state=name, role=role,
                                        auc=float(roc_auc_score(y, prob)), loss_auc=float(roc_auc_score(y, -x[:,0])),
                                        evaluation_pairs=len(y)//2, shadow_pairs=len(fitted)//2))
            print(f'MIA {dataset} {be} {seed}', flush=True)
    target.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')


def summarize_mia(root):
    groups = defaultdict(dict)
    for ds in DATASETS:
        for row in json.loads((root/f'mia_{ds}.json').read_text(encoding='utf-8')):
            key = row['dataset'], row['backend'], row['role']
            pair = row['seed'], row['state']
            if pair in groups[key]:
                raise ValueError(f'Duplicate attack result: {key} {pair}')
            groups[key][pair] = row
    expected = {(seed, state) for seed in SEEDS for state in ('U', 'Full', 'Simple')}
    if len(groups) != 12 or any(rows.keys() != expected for rows in groups.values()):
        raise ValueError('Incomplete MIA cohort')
    output = {}
    for key, rows in groups.items():
        output['/'.join(key)] = {}
        for metric in ('auc', 'loss_auc'):
            a, b = ([rows[s,st][metric] for s in SEEDS] for st in ('Full', 'Simple'))
            summary = paired(a, b)
            summary.pop('p')
            summary['U'] = float(np.mean([rows[s,'U'][metric] for s in SEEDS]))
            summary['above_chance_abs_full'] = float(np.mean(np.abs(np.asarray(a) - .5)))
            summary['above_chance_abs_simple'] = float(np.mean(np.abs(np.asarray(b) - .5)))
            output['/'.join(key)][metric] = summary
    (root/'mia_summary.json').write_text(json.dumps(output, indent=2, allow_nan=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--stage', choices=('metrics', 'mia', 'mia-summary'), required=True)
    parser.add_argument('--dataset', choices=DATASETS)
    args = parser.parse_args()
    if args.stage == 'metrics':
        summarize(args.root)
    elif args.stage == 'mia':
        if args.dataset is None:
            parser.error('--dataset is required for MIA')
        mia(args.root, args.dataset)
    else:
        summarize_mia(args.root)


if __name__ == '__main__':
    main()
