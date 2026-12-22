"""Evaluate frozen short screening rules without using test data for decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


COHORTS = {
    'retro': (('pokec_z', 'pokec_n', 'income', 'bail', 'credit', 'sport', 'occupation'), range(36001, 36017)),
    'fresh': (('pokec_z', 'pokec_n', 'income', 'occupation'), range(36501, 36507)),
}
TOL = 1e-12


def improvement(candidate, reference):
    sp, eo = (reference[key] - candidate[key] for key in ('sp', 'eo'))
    return sp, eo, (sp + eo) / 2, candidate['bacc'] - reference['bacc']


def threshold_pass(candidate, reference):
    sp, eo, average, bacc = improvement(candidate, reference)
    return min(sp, eo) >= -TOL and average >= 0.005 - TOL and bacc >= -0.01 - TOL


def adequate(row):
    return min(row['features']['min_cell'].values()) >= 40


def screen(row, steps, *, check_soft=True, check_stable=True):
    if not adequate(row):
        return 'insufficient_support'
    actions = row['actions']
    u = actions['U']['baseline']
    c, stable = (actions[name]['short'][str(steps)] for name in ('C', 'StableCE'))
    sp, eo, average, bacc = improvement(c['audit'], u['audit'])
    _, _, extra, relative_bacc = improvement(c['audit'], stable['audit'])
    if bacc < -0.01 - TOL or (check_stable and relative_bacc < -0.01 - TOL):
        return 'utility_loss'
    if min(sp, eo) < -TOL or average < 0.005 - TOL or (check_stable and extra <= TOL):
        return 'hard_fairness_gain_insufficient'
    if check_soft and c['train_soft'] >= u['train_soft'] - TOL:
        return 'train_proxy_not_improved'
    return 'pass'


def outcome(row):
    actions = row['actions']
    return all(threshold_pass(actions['C']['test'], actions[name]['test']) for name in ('U', 'StableCE'))


def performance(rows, rule, steps=None):
    shortlisted = [bool(rule(row)) for row in rows]
    passed = [outcome(row) for row in rows]
    tp = sum(a and b for a, b in zip(shortlisted, passed))
    fp = sum(a and not b for a, b in zip(shortlisted, passed))
    fn = sum(not a and b for a, b in zip(shortlisted, passed))
    tn = len(rows) - tp - fp - fn
    return dict(n=len(rows), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
                candidate_step_equivalent=(2 * steps * len(rows) + (200 - steps) * (tp + fp)) / len(rows)
                if steps is not None and rows else None)


def summarize(rows):
    pool = [row for row in rows if adequate(row)]
    return dict(total=len(rows), supported=len(pool), successes_all=sum(map(outcome, rows)),
                successes_supported=sum(map(outcome, pool)),
                methods={
                    'all': performance(pool, lambda _: True),
                    'gap4': performance(pool, lambda r: mean(r['actions']['U']['baseline']['audit'][m] for m in ('sp', 'eo')) >= .04),
                    'aligned': performance(pool, lambda r: r['features']['train_audit_cosine'] > 0),
                    'probe20': performance(pool, lambda r: screen(r, 20) == 'pass', 20),
                    'probe50': performance(pool, lambda r: screen(r, 50) == 'pass', 50),
                    'probe20_audit_only': performance(pool, lambda r: screen(r, 20, check_soft=False, check_stable=False) == 'pass'),
                    'probe20_without_train_soft': performance(pool, lambda r: screen(r, 20, check_soft=False) == 'pass'),
                },
                reasons={str(t): dict(Counter(screen(row, t) for row in rows)) for t in (20, 50)},
                conflict_count=sum(row['features']['fair_ce_cosine'] < -0.5 for row in pool),
                conflict_utility_fail=sum(row['features']['fair_ce_cosine'] < -0.5 and
                                          min(improvement(row['actions']['C']['test'], row['actions'][name]['test'])[3]
                                              for name in ('U', 'StableCE')) < -.01 - TOL for row in pool),
                other_utility_fail=sum(row['features']['fair_ce_cosine'] >= -0.5 and
                                       min(improvement(row['actions']['C']['test'], row['actions'][name]['test'])[3]
                                           for name in ('U', 'StableCE')) < -.01 - TOL for row in pool))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--phase', required=True, choices=COHORTS)
    cli.add_argument('--require-complete', action='store_true')
    args = cli.parse_args()
    datasets, seeds = COHORTS[args.phase]
    rows = {}
    for path in sorted(args.root.glob(f'{args.phase}_*/episodes/*/*.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        key = row['dataset'], row['seed']
        if key in rows:
            raise ValueError(f'Duplicate episode {key}')
        rows[key] = row
    planned = {(dataset, seed) for dataset in datasets for seed in seeds}
    if args.require_complete and rows.keys() != planned:
        raise ValueError(f'Missing {sorted(planned - rows.keys())}, extra {sorted(rows.keys() - planned)}')
    summary = {name: summarize([row for (dataset, _), row in rows.items() if dataset == name]) for name in datasets}
    summary['all'] = summarize(list(rows.values()))
    summary['complete'] = rows.keys() == planned
    path = args.root / f'{args.phase}_summary.json'
    path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for dataset in (*datasets, 'all'):
        result = summary[dataset]
        print(dataset, result['supported'], '/', result['total'],
              {rule: (m['tp'], m['fp'], m['fn'], m['tn']) for rule, m in result['methods'].items()},
              result['reasons'])


if __name__ == '__main__':
    main()
