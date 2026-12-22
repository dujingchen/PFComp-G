"""Separate graph removal and backend updates on the same frozen test nodes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from run import ARCHIVE_HELPERS, BACKENDS, DATASETS, predict, write_json

METRICS = ('sp', 'eo', 'bacc')


@torch.no_grad()
def run_seed(g, dataset, seed):
    c, q = g.load_context(dataset, seed)
    ids = c['sp']['frozen_test']
    test = q['splits']['frozen_test']
    assert np.array_equal(c['keep'][test], ids)
    assert not np.intersect1d(c['deleted'], ids).size
    original = g.n.GCNNet(c['args'], c['x'].shape[1], 2).cuda().eval()
    original.load_state_dict(torch.load(c['folder'] / 'original.pt', map_location='cuda', weights_only=True))
    before = original(c['x'], c['edge'])[c['ids']]
    after_graph = predict(original, q)
    stages = {'Original': before, 'GraphOnly': after_graph}
    for backend in BACKENDS:
        stages[backend] = predict(g.load_model(c, backend), q)
        with np.load(g.REP / dataset / f'seed_{seed}' / backend / 'predictions.npz') as cached:
            assert np.array_equal(cached['test_idx'], test)
            assert np.max(np.abs(cached['U'] - stages[backend].cpu().numpy())) <= 1e-4
    results = {key: g.n.metric(z, q['y'], q['s'], test) for key, z in stages.items()}
    return dict(dataset=dataset, seed=seed,
                stages={key: {m: float(row[m]) for m in METRICS} for key, row in results.items()})


def summarize(rows):
    result = {}
    for dataset in DATASETS:
        cohort = [r['stages'] for r in rows if r['dataset'] == dataset]
        result[dataset] = {'n': len(cohort), 'means': {}, 'transitions': {}}
        for stage in ('Original', 'GraphOnly', *BACKENDS):
            result[dataset]['means'][stage] = {
                k: float(np.mean([r[stage][k] for r in cohort])) for k in METRICS
            }
        for a, b in [('Original', 'GraphOnly'),
                     *((source, backend) for source in ('Original', 'GraphOnly') for backend in BACKENDS)]:
            deltas = {k: np.array([r[b][k] - r[a][k] for r in cohort]) for k in METRICS}
            result[dataset]['transitions'][f'{a}_to_{b}'] = {
                **{k: dict(mean=float(x.mean()), increased=int((x > 1e-12).sum()),
                           decreased=int((x < -1e-12).sum())) for k, x in deltas.items()},
                'either_gap_increased': int(((deltas['sp'] > 1e-12) | (deltas['eo'] > 1e-12)).sum()),
                'both_gaps_increased': int(((deltas['sp'] > 1e-12) & (deltas['eo'] > 1e-12)).sum()),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    sys.path.insert(0, str(ARCHIVE_HELPERS))
    import run_gradient_probe as g

    rows = [run_seed(g, dataset, seed) for dataset in DATASETS for seed in g.P['seeds']]
    summary = summarize(rows)
    write_json(output, dict(rows=rows, summary=summary,
                            seeds=g.P['seeds'], gpu=torch.cuda.get_device_name(0),
                            protocol_sha256=g.digest(g.PROJECT / 'experiments' / 'preregistered_protocol.json')))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
