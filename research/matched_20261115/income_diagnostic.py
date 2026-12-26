"""Income/GNNDelete: isolate feature access in the fixed 20-seed replay."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from analyze import SEEDS, paired, xy


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, help='Root of the matched 20-seed run')
    cli.add_argument('--models', type=Path, required=True, help='Archived replication model root')
    args = cli.parse_args()
    cells = {}
    blocked = {}
    for seed in SEEDS:
        with np.load(args.root/'income'/'income'/str(seed)/'features.npz') as saved:
            cells[seed] = dict(saved)
        with np.load(args.models/'income'/f'seed_{seed}'/'random_0.01'/'splits.npz') as split:
            blocked[seed] = np.unique(np.concatenate([split['frozen_test'], cells[seed]['deleted'].ravel(),
                                                      cells[seed]['retained'].ravel()]))
    results = {}
    states = ('U', 'Full', 'Simple', 'R', 'RFull', 'RSimple')
    access = dict(posterior=[0, 1, 2, 3, 6], whitebox=list(range(7)))
    for seed, cell in cells.items():
        results[seed] = {mode: {} for mode in access}
        for state in states:
            key = f'GNNDelete_{state}'
            xs, ys = [], []
            for other, shadow in cells.items():
                if other == seed:
                    continue
                pairs = shadow['shadow_deleted']
                pairs = pairs[:, ~np.isin(pairs, blocked[seed]).any(axis=0)]
                if pairs.shape[1]:
                    x, y = xy(shadow, key, pairs)
                    xs.append(x)
                    ys.append(y)
            x, y = xy(cell, key, cell['deleted'])
            x_fit, y_fit = np.concatenate(xs), np.concatenate(ys)
            for mode, cols in access.items():
                attacker = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7,
                                                           l2_regularization=1., random_state=712)
                with threadpool_limits(limits=1):
                    attacker.fit(x_fit[:, cols], y_fit)
                    pred = attacker.predict_proba(x[:, cols])[:, 1]
                results[seed][mode][state] = float(roc_auc_score(y, pred))

    # The full-feature recomputation must reproduce the published 20-seed diagnostic.
    archived = json.loads((args.root/'mia_income.json').read_text(encoding='utf-8'))
    for row in archived:
        if row['backend'] == 'GNNDelete' and row['role'] == 'deleted':
            assert abs(results[row['seed']]['whitebox'][row['state']] - row['auc']) < 1e-12
    summary = {}
    for mode in access:
        series = {state: [row[mode][state] for row in results.values()] for state in states}
        summary[mode] = dict(mean_auc={state: float(np.mean(values)) for state, values in series.items()},
                             full_vs_u=paired(series['Full'], series['U']),
                             full_vs_simple=paired(series['Full'], series['Simple']))
        for contrast in ('full_vs_u', 'full_vs_simple'):
            summary[mode][contrast].pop('p')
    path = args.root/'income_diagnostic.json'
    path.write_text(json.dumps(dict(summary=summary, by_seed=results), indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
