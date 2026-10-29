"""Matched external baseline experiment; official implementation is unavailable.

All outputs identify the method as FGU-reimplementation. Test labels are hidden
in development, and final evaluation accepts a frozen configuration file only.
"""
from pathlib import Path
from dataclasses import asdict
import argparse, copy, gc, hashlib, json, sys, time, traceback
import numpy as np
import torch
from benchmark_common import ROOT, DATASETS, seed_all, dump, write_csv, sha, graph_objects, score
sys.path.insert(0,str(ROOT/'fgu'))
from fgu_reimplementation import GraphData, FGUConfig, FGUReimplementation

torch.set_num_threads(6)

def timed():
    torch.cuda.synchronize();return time.perf_counter()

def elapsed(t):
    torch.cuda.synchronize();return time.perf_counter()-t

def filehashes():
    return {p.name:sha(p) for p in [Path(__file__),ROOT/'benchmark_common.py',ROOT/'fgu'/'fgu_reimplementation.py']}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=['smoke','development','confirmation'],required=True)
    ap.add_argument('--dataset',nargs='+',choices=DATASETS,default=DATASETS)
    ap.add_argument('--seeds',type=int,nargs='+')
    ap.add_argument('--alpha',type=float,nargs='+',default=[.1,.5,1.])
    ap.add_argument('--period',type=int,nargs='+',default=[10])
    ap.add_argument('--frozen',type=Path)
    args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('GPU is required for this run')
    seeds=args.seeds or ([9101] if args.phase=='smoke' else [9101,9102,9103] if args.phase=='development' else list(range(12001,12011)))
    if args.phase=='confirmation':
        if args.frozen is None:raise ValueError('Confirmation requires a frozen manifest')
        frozen=json.loads(args.frozen.read_text(encoding='utf-8'))
        if frozen['implementation_sha256']!=sha(ROOT/'fgu'/'fgu_reimplementation.py'):raise ValueError('Frozen implementation changed')
        assert seeds==list(range(12001,12011)),'Run every prelisted confirmation seed'
    out=ROOT/'fgu'/args.phase;out.mkdir(parents=True,exist_ok=True)
    invocation=dict(phase=args.phase,seeds=seeds,datasets=args.dataset,code_sha256=filehashes(),device=torch.cuda.get_device_name(0),torch=torch.__version__,
                    frozen_manifest=str(args.frozen) if args.frozen else None,alphas=args.alpha,periods=args.period)
    dump(out/'invocation.json',invocation)
    allrows=[];status=[]
    for ds in args.dataset:
        configs=[frozen['datasets'][ds]['config']] if args.phase=='confirmation' else [asdict(FGUConfig(
            epochs_original=100 if args.phase=='smoke' else 500,
            epochs_aggregation=20 if args.phase=='smoke' else 100,
            epochs_unlearn=50 if args.phase=='smoke' else 500,
            alpha_global=a,alpha_local=a,beta_local=1.,alignment_period=p,device='cuda',log_every=50))
            for a in args.alpha for p in args.period]
        for seed in seeds:
            original,retained,data=graph_objects(ds,seed,GraphData,'cuda')
            for cd in configs:
                c=FGUConfig(**cd);name=f'a{c.alpha_global:g}_p{c.alignment_period}'
                folder=out/ds/f'seed_{seed}'/name;folder.mkdir(parents=True,exist_ok=True)
                done=folder/'complete.json';confighash=hashlib.sha256(json.dumps(cd,sort_keys=True).encode()).hexdigest()
                if done.exists():
                    d=json.loads(done.read_text('utf-8'))
                    assert d['config_sha256']==confighash and d['code_sha256']==filehashes()
                    allrows.extend(d['rows']);status.append(dict(dataset=ds,seed=seed,config=name,status='cached'));continue
                print(f'START {args.phase} {ds} seed={seed} {name}',flush=True)
                t=timed()
                try:
                    basecfg={k:v for k,v in cd.items() if k not in ['alpha_global','alpha_local','alignment_period','epochs_unlearn']}
                    cachehash=hashlib.sha256(json.dumps(dict(config=basecfg,implementation_sha256=sha(ROOT/'fgu'/'fgu_reimplementation.py')),sort_keys=True).encode()).hexdigest()[:16]
                    cache=ROOT/'fgu'/'original_cache'/ds/f'seed_{seed}'/cachehash;cache.mkdir(parents=True,exist_ok=True)
                    model=FGUReimplementation(c,seed=seed)
                    def progress(row):
                        if row['epoch']%100==1 or row['epoch']==c.epochs_unlearn:
                            print(f'  {ds}/{seed}/{name} {row["phase"]} epoch={row["epoch"]}',flush=True)
                    if (cache/'original.pt').exists():
                        state=torch.load(cache/'original.pt',map_location='cpu',weights_only=False)
                        model.load_state_dict(state);original_seconds=json.loads((cache/'info.json').read_text('utf-8'))['seconds']
                    else:
                        seed_all(seed);t0=timed();model.fit_original(original,on_epoch=progress);original_seconds=elapsed(t0)
                        state=model.state_dict();torch.save(state,cache/'original.pt');dump(cache/'info.json',dict(seconds=original_seconds,config=basecfg,implementation_sha256=sha(ROOT/'fgu'/'fgu_reimplementation.py')))
                    original_scores={}
                    for mode in ['parameter','posterior']:
                        prob=model.predict_proba(original,mode=mode).cpu().numpy()
                        original_scores[mode]=score(prob,data['q']['y'],data['q']['s'],data['sp']['val'])
                    t1=timed();model.unlearn(retained,data['deleted'].tolist(),on_epoch=progress);unlearn_seconds=elapsed(t1)
                    torch.save(model.state_dict(),folder/'final.pt')
                    np.save(folder/'assignment.npy',np.array([model.assignment_by_id[i] for i in range(len(original.x))]))
                    dump(folder/'history.json',model.history)
                    dump(folder/'unlearn_metadata.json',model.unlearn_metadata)
                    rows=[];saved={}
                    for mode in ['parameter','posterior']:
                        prob=model.predict_proba(retained,mode=mode).cpu().numpy()
                        assert np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all()
                        saved[mode]=prob
                        yy=data['q']['y'][data['keep']];ss=data['q']['s'][data['keep']]
                        row=dict(method='FGU-reimplementation',implementation_status='independent; not official reproduction',dataset=ds,seed=seed,
                                 aggregation_mode=mode,training_aggregation_mode=c.aggregation_mode,alpha=c.alpha_global,period=c.alignment_period,
                                 shards=c.shards,epochs_original=c.epochs_original,epochs_unlearn=c.epochs_unlearn,
                                 original_seconds=original_seconds,unlearn_seconds=unlearn_seconds,
                                 partition_source=model.partition_source,phase=args.phase,**{'original_val_'+k:v for k,v in original_scores[mode].items()},
                                 **{'val_'+k:v for k,v in score(prob,yy,ss,data['retained_splits']['val']).items()})
                        if args.phase=='confirmation':row.update(score(prob,yy,ss,data['retained_splits']['frozen_test']))
                        rows.append(row)
                    np.savez_compressed(folder/'predictions.npz',**saved,retained_original_ids=data['keep'],
                                        val_idx=data['retained_splits']['val'],test_idx=data['retained_splits']['frozen_test'])
                    record=dict(config=cd,config_sha256=confighash,code_sha256=filehashes(),rows=rows,wall_seconds=elapsed(t))
                    dump(done,record);allrows.extend(rows)
                    status.append(dict(dataset=ds,seed=seed,config=name,status='complete',seconds=record['wall_seconds']))
                    print(f'DONE {ds} seed={seed} {name} {record["wall_seconds"]:.1f}s VAL '+str([(x['aggregation_mode'],round(x['val_bacc'],4),round(x['val_sp'],4),round(x['val_eo'],4)) for x in rows]),flush=True)
                    del model,state;gc.collect();torch.cuda.empty_cache()
                except Exception as e:
                    trace=traceback.format_exc();print(trace,flush=True)
                    dump(folder/'failure.json',dict(error=repr(e),traceback=trace));status.append(dict(dataset=ds,seed=seed,config=name,status='failed',error=repr(e)))
                write_csv(out/'results.csv',allrows);dump(out/'status.json',status)
            del original,retained,data;gc.collect();torch.cuda.empty_cache()
    failed=[s for s in status if s['status']=='failed']
    if failed:raise RuntimeError(f'{len(failed)} failed cells retained in status.json')
    print(f'COMPLETE {args.phase}: {len(allrows)} rows',flush=True)

if __name__=='__main__':main()
