"""Audit-matched GNNDelete compensation weight sensitivity, then held-out evaluation."""

import argparse
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from run import ARCHIVE_HELPERS, DATASETS, HERE, distance, fit, predict, write_json

MULTIPLIERS = (.25, .5, 1., 2.)
SEEDS = tuple(range(23001, 23009))
METRICS = ('sp', 'eo', 'bacc')
TOLERANCE = .005
EPSILON = 1e-12


def differences(a, b):
    return tuple(abs(a[name] - b[name]) for name in METRICS)


def deviation(a, b):
    gaps = differences(a, b)
    return max(gaps), sum(gaps)


def meets_gain(candidate, baseline):
    return (all(candidate[k] <= baseline[k] + EPSILON for k in ('sp', 'eo'))
            and gain(candidate, baseline) >= .005 - EPSILON
            and candidate['bacc'] >= baseline['bacc'] - .01 - EPSILON)


def gain(candidate, baseline):
    return ((baseline['sp'] - candidate['sp']) + (baseline['eo'] - candidate['eo'])) / 2


def choose(audit, baseline):
    full, simple = audit['Full'], audit['Simple']
    original = MULTIPLIERS.index(1.)
    nearest = min(range(len(simple)), key=lambda j: (*deviation(full[original], simple[j]), j))
    valid = []
    for i, j in itertools.product(range(len(full)), range(len(simple))):
        a, b = full[i], simple[j]
        gap, total = deviation(a, b)
        if gap <= TOLERANCE + EPSILON and meets_gain(a, baseline) and meets_gain(b, baseline):
            valid.append((-min(gain(a, baseline), gain(b, baseline)), gap, total, i, j))
    return {'joint': min(valid)[-2:] if valid else None, 'anchor': (original, nearest)}


def measure(g, logits, q, ids):
    metrics = g.n.metric(logits, q['y'], q['s'], ids)
    return {name: float(metrics[name]) for name in METRICS}


def run_seed(g, dataset, seed):
    context, q = g.load_context(dataset, seed)
    audit_ids = q['splits']['audit']
    test_ids = q['splits']['frozen_test']
    assert not np.intersect1d(audit_ids, test_ids).size
    assert not np.intersect1d(audit_ids, q['retain'].cpu().numpy()).size
    start = g.load_model(context, 'GNNDelete')
    u_logits = predict(start, q)
    baseline = measure(g, u_logits, q, audit_ids)
    recipe = g.P['recipes'][dataset]['GNNDelete']
    models, audit = {}, {}
    for method in ('Full', 'Simple'):
        models[method] = []
        audit[method] = []
        for multiplier in MULTIPLIERS:
            option = dict(recipe, weight=recipe['weight'] * multiplier)
            candidate, _ = fit(g.core, start, q, option, seed, method == 'Full')
            models[method].append(candidate)
            audit[method].append(measure(g, predict(candidate, q), q, audit_ids))
    pairs = choose(audit, baseline)

    retrain = g.n.GCNNet(context['args'], q['x'].shape[1], 2).cuda().eval()
    retrain.load_state_dict(torch.load(context['folder'] / 'retrain.pt', map_location='cuda', weights_only=True))
    r_logits = predict(retrain, q)
    test_baseline = measure(g, u_logits, q, test_ids)
    test_baseline['l1'] = distance(u_logits, r_logits, test_ids)['l1']
    selected = {}
    for name, pair in pairs.items():
        if pair is None:
            selected[name] = None
            continue
        a, b = pair
        audit_diff = differences(audit['Full'][a], audit['Simple'][b])
        row = dict(indices=pair, audit_differences=audit_diff,
                   audit_match=max(audit_diff) <= TOLERANCE + EPSILON)
        for method, position in zip(('Full', 'Simple'), pair):
            logits = predict(models[method][position], q)
            row[method] = measure(g, logits, q, test_ids)
            row[method]['l1'] = distance(logits, r_logits, test_ids)['l1']
        selected[name] = row
    return dict(dataset=dataset, seed=seed, multipliers=MULTIPLIERS, audit=audit,
                baseline_audit=baseline, baseline_test=test_baseline, selected=selected)


def summarize(rows):
    result = {}
    for dataset in DATASETS:
        cohort = [r for r in rows if r['dataset'] == dataset]
        if not cohort:
            continue
        result[dataset] = {'total': len(cohort)}
        for key in ('joint', 'anchor', 'anchor_matched'):
            kind = 'joint' if key == 'joint' else 'anchor'
            eligible = [(r['selected'][kind], r['baseline_test']) for r in cohort
                        if r['selected'][kind] is not None
                        and (key != 'anchor_matched' or r['selected'][kind]['audit_match'])]
            stats = dict(n=len(eligible))
            if eligible:
                for name in (*METRICS, 'l1'):
                    u = np.array([base[name] for _, base in eligible])
                    a = np.array([pair['Full'][name] for pair, _ in eligible])
                    b = np.array([pair['Simple'][name] for pair, _ in eligible])
                    stats[name] = dict(u=float(u.mean()), full=float(a.mean()), simple=float(b.mean()),
                                       delta=float((a - b).mean()), mean_abs=float(np.abs(a - b).mean()),
                                       full_lower=int((a < b - EPSILON).sum()))
                stats['test_match'] = sum(max(differences(pair['Full'], pair['Simple'])) <= TOLERANCE + EPSILON
                                          for pair, _ in eligible)
                for method in ('Full', 'Simple'):
                    stats[method + '_gain'] = sum(meets_gain(pair[method], base) for pair, base in eligible)
                stats['both_gain'] = sum(all(meets_gain(pair[method], base) for method in ('Full', 'Simple'))
                                         for pair, base in eligible)
            result[dataset][key] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    out = args.output.resolve()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(ARCHIVE_HELPERS))
    import run_gradient_probe as g

    sources = (Path(__file__), HERE / 'weight_sweep_protocol.md', HERE / 'run.py',
               Path(g.__file__), Path(g.core.__file__), Path(g.n.__file__),
               g.PROJECT / 'experiments' / 'preregistered_protocol.json')
    manifest = dict(sha256={p.name: g.digest(p) for p in sources}, seeds=list(SEEDS),
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    manifest_path = out / 'manifest.json'
    if manifest_path.exists() and manifest != json.loads(manifest_path.read_text(encoding='utf-8')):
        raise ValueError('Manifest differs from existing run')
    write_json(manifest_path, manifest)
    for dataset in args.datasets:
        for seed in SEEDS:
            path = out / dataset / f'{seed}.json'
            if not path.is_file():
                write_json(path, run_seed(g, dataset, seed))
            print(f'DONE {dataset} {seed}', flush=True)
        rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('*/*.json'))]
        write_json(out / 'summary.json', summarize(rows))


if __name__ == '__main__':
    main()
