"""Freeze a dataset's configuration from all prelisted development cells."""
from pathlib import Path
import argparse,csv,datetime,json,math,statistics
from benchmark_common import ROOT,OLD,DATASETS,dump,sha,write_csv

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=DATASETS,required=True);args=ap.parse_args();ds=args.dataset
    protocol=json.loads((ROOT/'development_protocol.json').read_text(encoding='utf-8'))
    hashes=protocol['source_hashes']
    for p,h in hashes.items():assert sha(p)==h,f'Implementation/adapter changed: {p}'
    assert sha(OLD/f'{ds}.npz')==protocol['data_hashes'][ds]
    candidates=[]
    for a in protocol['alpha_candidates']:
        for p in protocol['alignment_period_candidates']:
            name=f'a{a:g}_p{p}';records=[]
            for seed in protocol['development_seeds']:
                file=ROOT/'fgu'/'development'/ds/f'seed_{seed}'/name/'complete.json'
                if not file.exists():raise RuntimeError('Development incomplete: '+str(file))
                record=json.loads(file.read_text(encoding='utf-8'))
                assert record['code_sha256']['fgu_reimplementation.py']==sha(ROOT/'fgu'/'fgu_reimplementation.py')
                assert record['code_sha256']['run_fgu_benchmark.py']==sha(ROOT/'run_fgu_benchmark.py')
                assert record['code_sha256']['benchmark_common.py']==sha(ROOT/'benchmark_common.py')
                row=next(r for r in record['rows'] if r['aggregation_mode']=='parameter')
                assert not any(k in row for k in ['bacc','sp','eo']),'Development must not contain TEST metrics'
                records.append((row,record['config']))
            vals=dict(dataset=ds,config_name=name,alpha=a,period=p,n=len(records),
                      val_bacc=statistics.mean(r['val_bacc'] for r,c in records),
                      val_sp=statistics.mean(r['val_sp'] for r,c in records),
                      val_eo=statistics.mean(r['val_eo'] for r,c in records),
                      val_fairgap=statistics.mean(r['val_fairgap'] for r,c in records),
                      nonconstant_all_seeds=all(not r['val_constant_prediction'] for r,c in records))
            candidates.append((vals,records[0][1]))
    valid=[x for x in candidates if x[0]['nonconstant_all_seeds']]
    if not valid:raise RuntimeError('No nonconstant candidate across all development seeds')
    best=max(x[0]['val_bacc'] for x in valid)
    eligible=[x for x in valid if x[0]['val_bacc']>=best-.01-1e-12]
    selected=min(eligible,key=lambda x:(x[0]['val_fairgap'],-x[0]['val_bacc'],x[0]['alpha'],x[0]['period']))
    rows=[]
    for stats,config in candidates:
        rows.append(dict(**stats,utility_eligible=stats['nonconstant_all_seeds'] and stats['val_bacc']>=best-.01-1e-12,selected=stats['config_name']==selected[0]['config_name']))
    target=ROOT/'fgu'/'frozen'/f'{ds}.json'
    frozen=dict(method='FGU-reimplementation',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                selection_source='All prelisted development seeds, only VAL labels outside training core',
                main_inference_mode='parameter',secondary_inference_mode='posterior from same state; no TEST selection',
                implementation_sha256=sha(ROOT/'fgu'/'fgu_reimplementation.py'),source_hashes=hashes,
                dataset_data_hashes={ds:sha(OLD/f'{ds}.npz')},protocol_sha256=sha(ROOT/'development_protocol.json'),
                confirmation_seeds=protocol['confirmation_seeds'],
                input_contract_hashes={str(ROOT/'inputs'/ds/f'seed_{seed}'/'contract.json'):sha(ROOT/'inputs'/ds/f'seed_{seed}'/'contract.json') for seed in protocol['confirmation_seeds']},
                datasets={ds:dict(config=selected[1],development_summary=selected[0])},
                candidates=rows)
    if target.exists():
        old=json.loads(target.read_text(encoding='utf-8'));frozen['created_utc']=old['created_utc'];assert old==frozen,'Existing frozen configuration differs'
    else:dump(target,frozen)
    write_csv(ROOT/'fgu'/'frozen'/f'{ds}_development_summary.csv',rows)
    print(json.dumps(dict(frozen=str(target),selected=selected[0]),ensure_ascii=False))

if __name__=='__main__':main()
