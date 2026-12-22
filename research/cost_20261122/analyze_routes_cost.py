"""Six-route fixed-recipe system comparison: only analyze the complete roster."""
import csv,json,statistics
from pathlib import Path
from collections import defaultdict

ROOT=Path('D:/PFComp-G/local_archive/routes_cost_20261123')
METHODS=('FIM','FIM+PFComp-G','GNNDelete','GNNDelete+PFComp-G','FairGU','FGU-R')

def main():
    plan=json.loads((ROOT/'protocol.json').read_text(encoding='utf8'))
    files=list((ROOT/'episodes').glob('*/*.json'))
    if len(files)!=180:raise SystemExit(f'Incomplete: {len(files)}/180 stages; no final comparison')
    rows=[r for p in files for r in json.loads(p.read_text(encoding='utf8'))]
    keys={(r['dataset'],r['seed'],r['method']) for r in rows}
    expected={(ds,s,m) for ds in plan['datasets'] for s in plan['seeds'] for m in METHODS}
    assert keys==expected and len(rows)==len(keys)==360
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['method']].append(r)
    metrics=('initial_train_s','unlearn_s','compensation_s','deployed_update_s','from_scratch_total_s',
             'shared_input_prepare_s','peak_allocated_bytes','bacc','sp','eo','eod')
    summary=[]
    for ds in plan['datasets']:
      for method in METHODS:
        records=groups[ds,method];assert len(records)==20
        item=dict(dataset=ds,method=method,seeds=20,
                  native_training_reused_by_compensation=method.endswith('+PFComp-G'))
        for metric in metrics:
            values=[r[metric] for r in records]
            item[metric+'_mean']=statistics.mean(values);item[metric+'_seed_sd']=statistics.stdev(values)
        summary.append(item)
    with (ROOT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    notes=['System routes have different architectures/training mechanisms; costs alone do not establish matched-quality superiority.',
           'Full and bare native routes share one original model and actual deletion; never sum their training times as independent work.',
           'Initial training measured from scratch, deployed update excludes sunk initial training; native Full adds measured compensation.',
           'Cold totals sum input preparation, initial training, actual deletion and compensation; not a single continuous request stopwatch.',
           'Validation and publication checkpoints included, test evaluation and parameter search excluded.',
           'FGU-R is independent reimplementation, FairGU Income is prior default transfer, not fully tuned.',
           'No fallback-U policy or human engineering-cost estimate is introduced.']
    (ROOT/'analysis.json').write_text(json.dumps(dict(complete=True,notes=notes,results=summary),ensure_ascii=False,indent=2),encoding='utf8')
    print('Complete six-route analysis saved')

if __name__=='__main__':main()
