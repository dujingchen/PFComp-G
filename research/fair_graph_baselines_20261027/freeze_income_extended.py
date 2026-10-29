"""Freeze Income from the complete original + declared VAL-only extension grid."""
from pathlib import Path
import datetime,hashlib,json,statistics
from benchmark_common import ROOT,OLD,dump,sha,write_csv

def main():
    p=json.loads((ROOT/'development_protocol.json').read_text('utf-8'))
    assert sha(OLD/'income.npz')==p['data_hashes']['income'],'Income data changed since original development protocol'
    ap=ROOT/'income_development_amendment.json';a=json.loads(ap.read_text('utf-8'))
    assert not list((ROOT/'fgu'/'confirmation'/'income').glob('seed_*/*/complete.json')),'Income confirmation already evaluated'
    for file,h in a['source_hashes'].items():assert sha(file)==h,file
    for file,h in p['source_hashes'].items():assert sha(file)==h,file
    specs=[dict(shards=20,alpha=alpha,period=period,stage='development') for alpha in p['alpha_candidates'] for period in p['alignment_period_candidates']]
    specs += [dict(**x,stage='development_extension') for x in a['added_candidates']]
    candidates=[]
    for spec in specs:
        rows=[];config=None
        name=f'a{spec["alpha"]:g}_p{spec["period"]}'
        if spec['stage']=='development_extension':name=f'k{spec["shards"]}_'+name
        sourcepaths=[]
        for seed in [9101,9102,9103]:
            file=ROOT/'fgu'/spec['stage']/'income'/f'seed_{seed}'/name/'complete.json'
            d=json.loads(file.read_text('utf-8'));sourcepaths.append(str(file))
            if spec['stage']=='development_extension':
                assert d['amendment_sha256']==sha(ap)
                for path,h in d['source_hashes'].items():assert sha(path)==h,path
            else:
                assert d['code_sha256']=={Path(x).name:h for x,h in p['source_hashes'].items()}
            cc=d['config'];assert cc['shards']==spec['shards'] and cc['alpha_global']==spec['alpha'] and cc['alignment_period']==spec['period']
            if config is None:config=cc
            else:assert cc==config
            row=next(x for x in d['rows'] if x['aggregation_mode']=='parameter')
            assert not any(x in row for x in ['bacc','sp','eo']),'TEST metric in development artifact'
            rows.append(row)
        stats=dict(dataset='income',config_name=name,shards=spec['shards'],alpha=spec['alpha'],period=spec['period'],stage=spec['stage'],n=3,
                   val_bacc=statistics.mean(x['val_bacc'] for x in rows),val_sp=statistics.mean(x['val_sp'] for x in rows),
                   val_eo=statistics.mean(x['val_eo'] for x in rows),val_fairgap=statistics.mean(x['val_fairgap'] for x in rows),
                   nonconstant_all_seeds=all(not x['val_constant_prediction'] for x in rows))
        candidates.append((stats,config,sourcepaths))
    assert len(candidates)==13
    valid=[x for x in candidates if x[0]['nonconstant_all_seeds']]
    if not valid:raise RuntimeError('No valid nonconstant Income candidate')
    best=max(x[0]['val_bacc'] for x in valid)
    eligible=[x for x in valid if x[0]['val_bacc']>=best-.01-1e-12]
    sel=min(eligible,key=lambda x:(x[0]['val_fairgap'],-x[0]['val_bacc'],x[0]['alpha'],x[0]['period'],-x[0]['shards']))
    rr=[dict(**x,utility_eligible=x['nonconstant_all_seeds'] and x['val_bacc']>=best-.01-1e-12,selected=x['config_name']==sel[0]['config_name']) for x,c,src in candidates]
    frozen=dict(method='FGU-reimplementation',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        selection_source='Complete Income development plus its pre-TEST VAL-only amendment; 39 cells across three development seeds',
        main_inference_mode='parameter',secondary_inference_mode='posterior from same state; no TEST selection',
        implementation_sha256=sha(ROOT/'fgu'/'fgu_reimplementation.py'),source_hashes=p['source_hashes'],
        additional_source_hashes=a['source_hashes'],protocol_amendments={str(ap):sha(ap)},
        dataset_data_hashes={'income':sha(OLD/'income.npz')},protocol_sha256=sha(ROOT/'development_protocol.json'),
        confirmation_seeds=p['confirmation_seeds'],
        input_contract_hashes={str(ROOT/'inputs'/'income'/f'seed_{seed}'/'contract.json'):sha(ROOT/'inputs'/'income'/f'seed_{seed}'/'contract.json') for seed in p['confirmation_seeds']},
        datasets={'income':dict(config=sel[1],development_summary=sel[0])},candidates=rr,
        development_artifact_hashes={file:sha(file) for stats,cfg,src in candidates for file in src})
    file=ROOT/'fgu'/'frozen'/'income.json'
    if file.exists():
        old=json.loads(file.read_text('utf-8'));frozen['created_utc']=old['created_utc'];assert old==frozen,'Frozen Income manifest already differs'
    else:dump(file,frozen)
    write_csv(file.with_name('income_development_summary.csv'),rr)
    print(json.dumps(dict(frozen=str(file),selected=sel[0]),ensure_ascii=False))

if __name__=='__main__':main()
