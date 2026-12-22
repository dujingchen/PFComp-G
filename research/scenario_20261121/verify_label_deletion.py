"""Independent reconstruction of the complete positive-deletion study."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'local_archive/scenario_20261121'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(p, y, s):
    h = p > .5
    sp = abs(h[s == 0].mean() - h[s == 1].mean())
    eo = abs(h[(s == 0) & (y == 1)].mean() - h[(s == 1) & (y == 1)].mean())
    bacc = .5 * (h[y == 1].mean() + (~h[y == 0]).mean())
    return np.array([sp, eo, bacc])


def main():
    source = ROOT / 'label_deletion_analysis/summary.json'
    summary = json.loads(source.read_text(encoding='utf8'))
    assert summary['status']['complete'] and len(summary['rows']) == 90
    max_error = 0.
    records = []
    for row in summary['rows']:
        graph, seed, request, ratio = (row[k] for k in ('dataset','seed','request','ratio'))
        folder = ROOT / 'label_deletion_development/models' / graph / f'seed_{seed}' / f'{request}_{ratio:g}'
        episode_path = ROOT / 'label_deletion_development/episodes' / graph / f'{seed}_{request}_{ratio:g}.json'
        episode = json.loads(episode_path.read_text(encoding='utf8'))
        with np.load(folder / 'predictions.npz') as data:
            ids = data['test']
            y, s = data['y'][ids], data['s'][ids]
            keys = {'U':'U','StableCE':'StableCE',**{m:episode['selections'][m]['key'] for m in ('Full','Simple')}}
            metrics = {m:metric(data[key][ids],y,s) for m,key in keys.items()}
        for method, values in metrics.items():
            cached = row['test_metrics'][method]
            error = abs(values - [cached['sp'],cached['eo'],cached['bacc']]).max()
            max_error = max(max_error,float(error))
        outcomes = {}
        for method in ('Full','Simple'):
            change = [metrics[c]-metrics[method] for c in ('U','StableCE')]
            fair = all(v[0] >= -1e-12 and v[1] >= -1e-12 and v[:2].mean() >= .005-1e-12 for v in change)
            budgets = {str(b):bool(fair and all(v[2]<=b+1e-12 for v in change)) for b in (0,.005,.01,.02,.03,.05)}
            assert budgets['0.01'] == row['outcomes'][method]['success']
            assert fair == row['outcomes'][method]['fairness']
            outcomes[method] = {'fairness_only':fair,'joint_by_budget':budgets}
        records.append({'dataset':graph,'seed':seed,'request':request,'ratio':ratio,'outcomes':outcomes,
                        'prediction_sha256':sha(folder / 'predictions.npz')})
    assert max_error < 1e-10
    grouped = []
    for graph in ('pokec_z','pokec_n','income','compas','twitch'):
        for request in ('random','group0_positive','group1_positive'):
            rows = [r for r in records if r['dataset']==graph and r['request']==request]
            for method in ('Full','Simple'):
                grouped.append({'dataset':graph,'request':request,'method':method,'n':len(rows),
                                'fairness_only':sum(r['outcomes'][method]['fairness_only'] for r in rows),
                                'joint_by_budget':{str(b):sum(r['outcomes'][method]['joint_by_budget'][str(b)] for r in rows)
                                                   for b in (0,.005,.01,.02,.03,.05)}})
    output = {'independently_reconstructed':90,'max_metric_error':max_error,
              'summary_sha256':sha(source),'script_sha256':sha(Path(__file__)),
              'scope':'Descriptive reconstruction; no new rule selection, no retuning, no manuscript edit.',
              'groups':grouped,'records':records}
    target = ROOT / 'label_deletion_analysis/independent_reconstruction.json'
    target.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    print('Independent reconstruction:',len(records),'max error',max_error)
    for r in grouped:
        if r['method']=='Full':
            print(r['dataset'],r['request'],'fairness',r['fairness_only'],'joint',r['joint_by_budget'])


if __name__ == '__main__':
    main()
