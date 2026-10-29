"""VAL-only Income extension, specified before any Income confirmation TEST.

Preserve the original K20 grid, add smaller alpha and K5 sensitivity rather than
presenting a visibly underfit shard baseline as authoritative FGU performance.
"""
from dataclasses import asdict
import gc,hashlib,json,sys,time,traceback
import numpy as np
import torch
from benchmark_common import ROOT,OLD,dump,sha,seed_all,graph_objects,score,write_csv
sys.path.insert(0,str(ROOT/'fgu'))
from fgu_reimplementation import GraphData,FGUConfig,FGUReimplementation
torch.set_num_threads(6)

def timed():torch.cuda.synchronize();return time.perf_counter()
def elapsed(t):torch.cuda.synchronize();return time.perf_counter()-t
def hashes():return {str(p):sha(p) for p in [ROOT/'run_fgu_benchmark.py',ROOT/'benchmark_common.py',ROOT/'fgu'/'fgu_reimplementation.py',__file__]}

def plan():
    old=json.loads((ROOT/'development_protocol.json').read_text('utf-8'))
    for p,h in old['source_hashes'].items():assert sha(p)==h
    assert not list((ROOT/'fgu'/'confirmation'/'income').glob('seed_*/*/complete.json')),'Income TEST was already evaluated; extension disallowed'
    p=ROOT/'income_development_amendment.json'
    d=dict(reason='Only Income development VAL exposed weak K20 utility (seed9101 original parameter-aggregate BAcc about .551); extend baseline tuning before Income confirmation TEST.',
           dataset='income',development_seeds=[9101,9102,9103],
           added_candidates=[dict(shards=20,alpha=a,period=10) for a in [.001,.01]]+[dict(shards=5,alpha=a,period=10) for a in [.001,.01,.1,.5,1.]],
           retain_original_candidates=True,total_income_candidate_cells=39,
           selection='Same rule: among candidates nonconstant on all three VAL seeds and within1pp of the best mean VAL BAcc, minimize mean VAL (SP+EOpp)/2; tie-break higher BAcc, smaller alpha, smaller period, then more shards.',
           unchanged='No Pokec-z/Pokec-n frozen configuration or completed confirmation is changed; no Income TEST-based choice.',
           main_training_and_inference='parameter; posterior is always retained as sensitivity',
           original_protocol_sha256=sha(ROOT/'development_protocol.json'),source_hashes=hashes())
    if p.exists():assert json.loads(p.read_text('utf-8'))==d,'Existing amendment differs'
    else:dump(p,d)
    return d

def main():
    p=plan();out=ROOT/'fgu'/'development_extension'/'income';out.mkdir(parents=True,exist_ok=True)
    allrows=[];states=[]
    for seed in p['development_seeds']:
        original,retained,data=graph_objects('income',seed,GraphData,'cuda')
        for v in p['added_candidates']:
            c=FGUConfig(shards=v['shards'],alpha_global=v['alpha'],alpha_local=v['alpha'],alignment_period=v['period'],device='cuda',log_every=50)
            cd=asdict(c);name=f'k{c.shards}_a{c.alpha_global:g}_p{c.alignment_period}';folder=out/f'seed_{seed}'/name;folder.mkdir(parents=True,exist_ok=True)
            done=folder/'complete.json'
            if done.exists():
                d=json.loads(done.read_text('utf-8'));assert d['config']==cd and d['source_hashes']==hashes();allrows.extend(d['rows']);continue
            t=timed();print(f'START income extension seed={seed} {name}',flush=True)
            try:
                basecfg={k:v for k,v in cd.items() if k not in ['alpha_global','alpha_local','alignment_period','epochs_unlearn']}
                ch=hashlib.sha256(json.dumps(dict(config=basecfg,implementation_sha256=sha(ROOT/'fgu'/'fgu_reimplementation.py')),sort_keys=True).encode()).hexdigest()[:16]
                cache=ROOT/'fgu'/'original_cache'/'income'/f'seed_{seed}'/ch;cache.mkdir(parents=True,exist_ok=True)
                m=FGUReimplementation(c,seed=seed)
                if (cache/'original.pt').exists():
                    state=torch.load(cache/'original.pt',map_location='cpu',weights_only=False);m.load_state_dict(state)
                else:
                    seed_all(seed);t0=timed();m.fit_original(original);state=m.state_dict();torch.save(state,cache/'original.pt');dump(cache/'info.json',dict(seconds=elapsed(t0),config=basecfg,implementation_sha256=sha(ROOT/'fgu'/'fgu_reimplementation.py')))
                old={mode:score(m.predict_proba(original,mode=mode).cpu().numpy(),data['q']['y'],data['q']['s'],data['sp']['val']) for mode in ['parameter','posterior']}
                m.unlearn(retained,data['deleted'].tolist())
                torch.save(m.state_dict(),folder/'final.pt');dump(folder/'unlearn_metadata.json',m.unlearn_metadata);dump(folder/'history.json',m.history)
                rows=[];preds={}
                for mode in ['parameter','posterior']:
                    prob=m.predict_proba(retained,mode=mode).cpu().numpy();preds[mode]=prob
                    vals=score(prob,data['q']['y'][data['keep']],data['q']['s'][data['keep']],data['retained_splits']['val'])
                    rows.append(dict(dataset='income',seed=seed,method='FGU-reimplementation',phase='development_extension',aggregation_mode=mode,
                                     shards=c.shards,alpha=c.alpha_global,period=c.alignment_period,
                                     **{'original_val_'+k:v for k,v in old[mode].items()},**{'val_'+k:v for k,v in vals.items()}))
                np.savez_compressed(folder/'predictions.npz',**preds,retained_original_ids=data['keep'],val_idx=data['retained_splits']['val'])
                d=dict(config=cd,rows=rows,source_hashes=hashes(),amendment_sha256=sha(ROOT/'income_development_amendment.json'),seconds=elapsed(t))
                dump(done,d);allrows.extend(rows);states.append(dict(seed=seed,config=name,status='complete',seconds=d['seconds']))
                print(f'DONE income extension {seed} {name} {d["seconds"]:.1f}s VAL '+str([(r['aggregation_mode'],round(r['val_bacc'],4),round(r['val_fairgap'],4)) for r in rows]),flush=True)
                del m,state;gc.collect();torch.cuda.empty_cache()
            except Exception as e:
                tr=traceback.format_exc();print(tr,flush=True);dump(folder/'failure.json',dict(error=repr(e),traceback=tr));states.append(dict(seed=seed,config=name,status='failed'))
            write_csv(out/'results.csv',allrows);dump(out/'status.json',states)
        del original,retained,data;gc.collect();torch.cuda.empty_cache()
    if len(allrows)!=42:raise RuntimeError(f'Extension incomplete: {len(allrows)}/42 rows')
    print('COMPLETE Income VAL-only extension: 21 cells, 42 rows',flush=True)

if __name__=='__main__':main()
