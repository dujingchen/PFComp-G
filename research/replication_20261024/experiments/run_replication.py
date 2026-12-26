"""Prospectively frozen, compact-retained-graph replication; see protocol JSON."""
from pathlib import Path
import sys,json,copy,hashlib,time,traceback,gc,csv
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'carfgu_compensation_20261023'
sys.path.insert(0,str(BASE))
import torch,numpy as np
import native_backend as n
from native_evaluation import distance
import compensation_core as core
torch.set_num_threads(6)
P=json.loads((HERE/'preregistered_protocol.json').read_text('utf-8'))
OUT=HERE/'replication';OUT.mkdir(exist_ok=True)

def compact(model,c):
    ids=np.setdiff1d(np.arange(len(c['y'])),c['deleted'])
    it=torch.as_tensor(ids,device='cuda')
    mapping=torch.full((len(c['y']),),-1,device='cuda',dtype=torch.long)
    mapping[it]=torch.arange(len(it),device='cuda')
    edge=mapping[c['redge']]
    assert (edge>=0).all()
    q=dict(x=c['x'][it].clone(),y=c['y'][it].clone(),s=c['s'][it].clone(),edge=edge.clone(),
           retain=mapping[torch.as_tensor(c['retain'],device='cuda')],
           splits={k:mapping[torch.as_tensor(v,device='cuda')].cpu().numpy() for k,v in c['sp'].items() if k!='train'},ids=ids)
    m=copy.deepcopy(model)
    if hasattr(m,'deletion1'):
        m.deletion1.mask=model.deletion1.mask[it].clone();m.deletion2.mask=model.deletion2.mask[it].clone()
    m.eval()
    with torch.no_grad():
        z=m(q['x'],q['edge']);old=n.predict(model,c)[it]
    delta=float((z-old).abs().max())
    if delta>1e-4:raise ValueError(f'Compact mismatch {delta}')
    return m,q,delta

def predict(m,q):
    m.eval()
    with torch.no_grad():return m(q['x'],q['edge'])

def scores(z,q,split):return n.metric(z,q['y'],q['s'],q['splits'][split])

def fit(m,q,c,r,name,folder):
    model=copy.deepcopy(m);path=folder/(name+'.pt');meta=folder/(name+'.json')
    if path.exists() and meta.exists():
        model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));info=json.loads(meta.read_text('utf-8'))
    else:
        w=r['weight'] if name=='C' else 0.
        d=r.get('distill',.1) if name!='CE' else 0.
        p=r.get('prox',.0001) if name!='CE' else 0.
        records,_=core.fit(model,q['x'],q['edge'],q['y'],q['s'],q['retain'],w,(r['epoch'],),d,p,
                           c['seed']+31571,lambda z:scores(z,q,'val'),lr=r['lr'])
        info=records[-1];torch.save({k:v.cpu() for k,v in model.state_dict().items()},path);n.dump(meta,info)
    return model,info

manifest=dict(protocol=P,protocol_sha256=hashlib.sha256((HERE/'preregistered_protocol.json').read_bytes()).hexdigest(),
 code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),BASE/'native_backend.py',BASE/'native_evaluation.py',BASE/'compensation_core.py']})
if (OUT/'manifest.json').exists():
    assert json.loads((OUT/'manifest.json').read_text('utf-8'))==manifest,'Changed code/protocol; use a new result directory'
else:n.dump(OUT/'manifest.json',manifest)
allrows=[];states=[]
for ds in P['datasets']:
    for seed in P['seeds']:
        folder=OUT/ds/f'seed_{seed}';done=folder/'complete.json';folder.mkdir(parents=True,exist_ok=True)
        if done.exists():
            rows=json.loads(done.read_text('utf-8'))['rows'];allrows.extend(rows);continue
        t=time.perf_counter();state=dict(dataset=ds,seed=seed,status='running');states.append(state);n.dump(OUT/'status.json',states)
        print(f'START {ds} seed={seed}',flush=True)
        try:
            c=n.prepare(ds,seed,OUT/'models','0.01' if False else .01,'random',backbone='GCN',train_epochs=P['train_epochs'],unlearn_epochs=P['unlearn_epochs'])
            rows=[]
            for backend in P['backends']:
                bf=folder/backend;bf.mkdir(exist_ok=True)
                start=n.unlearn(c,backend);m,q,delta=compact(start,c)
                ref,_,_=compact(c['reference'],c);zr=predict(ref,q)
                r=P['recipes'][ds][backend]
                rc,rcinfo=fit(ref,q,c,r,'C',bf/'reference') if False else (None,None)
                (bf/'reference').mkdir(exist_ok=True)
                rc,rcinfo=fit(ref,q,c,r,'C',bf/'reference');zrc=predict(rc,q)
                zu=predict(m,q);val_u=scores(zu,q,'val');preds={'U':zu.detach().cpu().numpy(),'R':zr.detach().cpu().numpy(),'RC':zrc.detach().cpu().numpy()}
                for name in ['U','CE','StableCE','C']:
                    if name=='U':z=zu;info=dict(seconds=0.)
                    else:
                        model,info=fit(m,q,c,r,name,bf);z=predict(model,q)
                    v=scores(z,q,'val');gate=P['gate']
                    take=bool(name!='U' and v['bacc']>=val_u['bacc']-gate['bacc_loss_max'] and v['sp']<=val_u['sp'] and v['eo']<=val_u['eo'] and
                              .5*(val_u['sp']+val_u['eo']-v['sp']-v['eo'])>=gate['min_mean_gap_gain'])
                    base=dict(dataset=ds,seed=seed,backend=backend,action=name,ratio=.01,request='random',backbone='GCN',compact_logit_error=delta,
                              seconds=info['seconds'],selected_gate=take,**{'val_'+k:v[k] for k in ['bacc','sp','eo','eod']})
                    rows.append(dict(**base,**scores(z,q,'frozen_test'),**{'raw_'+k:v for k,v in distance(z,zr,torch.as_tensor(q['splits']['frozen_test'],device='cuda')).items()},
                                     **{'composite_'+k:v for k,v in distance(z,zrc,torch.as_tensor(q['splits']['frozen_test'],device='cuda')).items()}))
                    preds[name]=z.detach().cpu().numpy()
                    if name!='U':
                        zg=z if take else zu
                        rows.append(dict(**{**base,'action':'Gate'+name},**scores(zg,q,'frozen_test'),
                          **{'raw_'+k:v for k,v in distance(zg,zr,torch.as_tensor(q['splits']['frozen_test'],device='cuda')).items()},
                          **{'composite_'+k:v for k,v in distance(zg,zrc,torch.as_tensor(q['splits']['frozen_test'],device='cuda')).items()}))
                for name,z in [('R',zr),('RC',zrc)]:
                    rows.append(dict(dataset=ds,seed=seed,backend=backend,action=name,ratio=.01,request='random',backbone='GCN',compact_logit_error=delta,
                                     seconds=rcinfo['seconds'] if name=='RC' else 0.,selected_gate=False,**scores(z,q,'frozen_test')))
                np.savez_compressed(bf/'predictions.npz',**preds,test_idx=q['splits']['frozen_test'],val_idx=q['splits']['val'],y=q['y'].cpu().numpy(),s=q['s'].cpu().numpy(),retained_original_ids=q['ids'])
                del m,q,ref,rc,zr,zrc,start;gc.collect()
            n.dump(done,dict(rows=rows,wall_seconds=time.perf_counter()-t));allrows.extend(rows)
            state.update(status='complete',wall_seconds=time.perf_counter()-t)
            print(f'DONE {ds} seed={seed} seconds={state["wall_seconds"]:.1f}',flush=True)
            del c;gc.collect();torch.cuda.empty_cache()
        except Exception as e:
            state.update(status='failed',error=repr(e));n.dump(folder/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
        keys=list(dict.fromkeys(k for row in allrows for k in row))
        if allrows:
            with (OUT/'results.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(allrows)
        n.dump(OUT/'status.json',states)
print('COMPLETE all prelisted cells; inspect completeness and failures',flush=True)
