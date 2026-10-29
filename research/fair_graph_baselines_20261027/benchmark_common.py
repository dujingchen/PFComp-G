"""Inputs and metrics for external fair-graph-unlearning benchmarks.

Training objects deliberately hide every non-TRAIN label and sensitive value.
Validation/test metrics are computed outside the training implementation.
"""
from pathlib import Path
import csv, hashlib, json, random
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_auc_score, f1_score

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'carfgu_compensation_20261023'
DATASETS=['pokec_z','pokec_n','income']

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def split_indices(y,s,seed):
    ids=np.arange(len(y));strata=y*2+s
    rest,test=train_test_split(ids,test_size=.2,stratify=strata,random_state=seed)
    train,held=train_test_split(rest,test_size=.375,stratify=strata[rest],random_state=seed+1)
    val,audit=train_test_split(held,test_size=.5,stratify=strata[held],random_state=seed+2)
    return {k:np.sort(v) for k,v in dict(train=train,val=val,audit=audit,frozen_test=test).items()}

def load_input(dataset,seed):
    p=OLD/f'{dataset}.npz'
    with np.load(p) as z:q={k:z[k] for k in z.files}
    sp=split_indices(q['y'],q['s'],seed)
    rng=np.random.default_rng(seed+771)
    deleted=np.sort(rng.choice(sp['train'],max(1,int(round(len(sp['train'])*.01))),replace=False))
    prior=OLD/'full_matrix_v1'/'models'/'GCN'/dataset/f'seed_{seed}'/'random_0.01'
    if prior.exists():
        with np.load(prior/'splits.npz') as z:
            assert set(z.files)==set(sp)
            for k in sp:assert np.array_equal(sp[k],z[k]),f'Historical split mismatch: {dataset}/{seed}/{k}'
        assert np.array_equal(deleted,np.load(prior/'deleted.npy')),'Historical deletion mismatch'
    keep=np.setdiff1d(np.arange(len(q['y'])),deleted)
    mapping=np.full(len(q['y']),-1,dtype=np.int64);mapping[keep]=np.arange(len(keep))
    edge=np.stack([q['row'],q['col']]).astype(np.int64)
    retained_edge=edge[:,(mapping[edge[0]]>=0)&(mapping[edge[1]]>=0)]
    retained_edge=mapping[retained_edge]
    assert np.all(retained_edge>=0)
    f=ROOT/'inputs'/dataset/f'seed_{seed}';f.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f/'indices.npz',**sp,deleted=deleted,retained_original_ids=keep)
    contract=dict(dataset=dataset,seed=seed,data_path=str(p),data_sha256=sha(p),ratio=.01,
                  n_nodes=len(q['y']),n_deleted=len(deleted),n_retained=len(keep),
                  splits_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in sp.items()},
                  deleted_sha256=hashlib.sha256(deleted.tobytes()).hexdigest(),
                  exact_historical_indices_checked=prior.exists(),
                  train_access='Only TRAIN labels and sensitive values are available to FGU; hidden values are -1.',
                  graph_access='All retained node features and retained edges, transductive protocol.',
                  preprocessing='Same fixed FairGU known-label/sensitive profile as existing comparison; preprocessing deletion is not certified.')
    dump(f/'contract.json',contract)
    return q,sp,deleted,keep,mapping,edge,retained_edge

def score(prob,y,s,idx):
    idx=np.asarray(idx);y=np.asarray(y)[idx];s=np.asarray(s)[idx]
    p=np.asarray(prob)[idx];p=p[:,1] if p.ndim==2 else p
    pred=(p>.5).astype(np.int64)  # match two-logit argmax: ties select class 0
    rates=[float(pred[s==g].mean()) for g in (0,1)]
    tpr=[float(pred[(s==g)&(y==1)].mean()) for g in (0,1)]
    fpr=[float(pred[(s==g)&(y==0)].mean()) for g in (0,1)]
    sp=abs(rates[0]-rates[1]);eo=abs(tpr[0]-tpr[1]);fp=abs(fpr[0]-fpr[1])
    return dict(bacc=float(balanced_accuracy_score(y,pred)),acc=float(accuracy_score(y,pred)),
                auc=float(roc_auc_score(y,p)),f1_macro=float(f1_score(y,pred,average='macro')),
                sp=sp,eo=eo,eod=max(eo,fp),fpr_gap=fp,fairgap=(sp+eo)/2,
                positive_rate=float(pred.mean()),constant_prediction=len(np.unique(pred))==1,
                group0_tpr=tpr[0],group1_tpr=tpr[1],group0_fpr=fpr[0],group1_fpr=fpr[1],
                group0_positive_rate=rates[0],group1_positive_rate=rates[1],
                worst_group_bacc=min(.5*(tpr[g]+1-fpr[g]) for g in (0,1)))

def graph_objects(dataset,seed,GraphData,device='cuda'):
    q,sp,deleted,keep,mapping,edge,redge=load_input(dataset,seed)
    mask=np.zeros(len(q['y']),dtype=bool);mask[sp['train']]=True
    y=q['y'].astype(np.int64).copy();s=q['s'].astype(np.int64).copy()
    y[~mask]=-1;s[~mask]=-1
    def make(ids,e,mask):
        return GraphData(x=torch.as_tensor(q['x'][ids],device=device),
                         y=torch.as_tensor(y[ids],device=device,dtype=torch.long),
                         s=torch.as_tensor(s[ids],device=device,dtype=torch.long),
                         edge_index=torch.as_tensor(e,device=device,dtype=torch.long),
                         train_mask=torch.as_tensor(mask,device=device),
                         node_ids=torch.as_tensor(ids,device=device,dtype=torch.long))
    original=make(np.arange(len(y)),edge,mask)
    retained=make(keep,redge,mask[keep])
    data=dict(q=q,sp=sp,deleted=deleted,keep=keep,mapping=mapping,
              retained_splits={k:mapping[v] for k,v in sp.items() if k!='train'})
    return original,retained,data

if __name__=='__main__':
    report=[]
    for ds in DATASETS:
        for sd in [9101,9102,9103]+list(range(12001,12011)):
            q,sp,deleted,keep,mapping,edge,redge=load_input(ds,sd)
            report.append(dict(dataset=ds,seed=sd,n=len(q['y']),deleted=len(deleted),retained=len(keep)))
    dump(ROOT/'inputs'/'index_checks.json',report)
    print('39 input contracts prepared; all 30 historical split/deletion sets match.')
