"""Analyze a complete cost panel, retaining model seeds as statistical units."""
from pathlib import Path
from collections import defaultdict
import csv,json,statistics

ROOT=Path('D:/PFComp-G/local_archive/cost_20261122_full')
METRICS=('data_load_prepare_s','original_model_load_s','unlearn_s','compact_and_check_s','clone_s',
         'teacher_s','anchor_s','optimizer_group_s','optimize_s','fit_wall_s','validation_s','save_s',
         'post_ready_s','post_with_compaction_s','request_pipeline_s','post_peak_delta_bytes',
         'test_bacc','test_sp','test_eo')


def main():
    plan=json.loads((ROOT/'protocol.json').read_text(encoding='utf8'))
    paths=list((ROOT/'episodes').glob('*/*.json'))
    if len(paths)!=plan['expected_cells']:raise SystemExit(f'Incomplete panel: {len(paths)}/120; no final analysis')
    records=[r for p in paths for r in json.loads(p.read_text(encoding='utf8'))]
    assert len(records)==plan['expected_timing_rows']
    by_seed=defaultdict(list)
    for row in records:by_seed[(row['dataset'],row['backend'],row['method'],row['seed'])].append(row)
    seed_rows=[]
    for (ds,backend,method,seed),values in by_seed.items():
        assert len(values)==plan['repeats']
        result=dict(dataset=ds,backend=backend,method=method,seed=seed)
        result.update({m:statistics.median(v[m] for v in values) for m in METRICS})
        result['post_to_native_ratio']=result['post_with_compaction_s']/result['unlearn_s']
        seed_rows.append(result)
    groups=defaultdict(list)
    for row in seed_rows:groups[(row['dataset'],row['backend'],row['method'])].append(row)
    summary=[]
    for (ds,backend,method),values in sorted(groups.items()):
        assert len(values)==20
        row=dict(dataset=ds,backend=backend,method=method,seeds=20,repeats_per_seed=plan['repeats'])
        for metric in (*METRICS,'post_to_native_ratio'):
            numbers=[v[metric] for v in values]
            row[metric+'_mean']=statistics.mean(numbers)
            row[metric+'_seed_sd']=statistics.stdev(numbers)
        summary.append(row)
    for name,rows in [('per_seed_medians.csv',seed_rows),('summary.csv',summary)]:
        with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (ROOT/'analysis.json').write_text(json.dumps(dict(complete=True,cells=len(paths),timing_rows=len(records),
        notes=['First aggregate the five timing repetitions by median within seed, then mean/SD across 20 seeds.',
               'request_pipeline_s sums separately measured components; not a single uninterrupted request stopwatch.',
               'Fresh unlearning executed once per model/seed, shared across replay timings; no diagnostic R training.',
               'Costs do not establish comparative efficiency against FairGU/FGU-R or human development effort.'],
        results=summary),ensure_ascii=False,indent=2),encoding='utf8')
    print('Complete-panel cost analysis saved')


if __name__=='__main__':main()
