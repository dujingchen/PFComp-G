"""Prospective cost measurement; independent outputs, unchanged model objectives."""
from pathlib import Path
import argparse, copy, csv, gc, hashlib, json, os, sys, time, contextlib, traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get('PFCOMP_BACKEND_DIR', HERE.parent/'carfgu_compensation_20261023'))
REP=BASE.parent/'replication_20261024/experiments/replication'
PROTOCOL=BASE.parent/'replication_20261024/experiments/preregistered_protocol.json'
OUT=Path(os.environ.get('PFCOMP_LOCAL_ARCHIVE', HERE.parents[1]/'local_archive'))/'cost_20261122_full'
sys.path.insert(0,str(BASE))
import native_backend as n
import compensation_core as core


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def context(dataset,seed):
    start=stamp()
    folder=REP/'models'/dataset/f'seed_{seed}'/'random_0.01'
    with np.load(BASE/(dataset+'.npz')) as f: raw={k:f[k] for k in f.files}
    with np.load(folder/'splits.npz') as f: sp={k:f[k] for k in f.files}
    deleted=np.load(folder/'deleted.npy');retain=np.setdiff1d(sp['train'],deleted)
    x=torch.as_tensor(raw['x'],device='cuda');y=torch.as_tensor(raw['y'],device='cuda').long()
    s=torch.as_tensor(raw['s'],device='cuda').long()
    edge=torch.as_tensor(np.stack([raw['row'],raw['col']]),device='cuda')
    ids=torch.as_tensor(deleted,device='cuda');df=torch.isin(edge[0],ids)|torch.isin(edge[1],ids)
    args=copy.deepcopy(n.DEFAULTS)
    args.update(dataset_name=dataset,base_model='GCN',downstream_task='node',hidden_dim=64,out_dim=2,cuda=0,
                unlearning_epochs=200,test_freq=10,num_runs=1,num_epochs=1000,unlearning_model='gnndelete_nodeemb')
    c=dict(q=raw,sp=sp,deleted=deleted,retain=retain,args=args,folder=folder,dataset=dataset,seed=seed,
           x=x,y=y,s=s,edge=edge,redge=edge[:,~df],df=df)
    prepare_seconds=stamp()-start
    start=stamp();core.seed_all(seed)
    orig=n.GCNNet(args,x.shape[1],2).cuda()
    orig.load_state_dict(torch.load(folder/'original.pt',map_location='cuda',weights_only=True));orig.eval()
    c['original']=orig
    return c,dict(data_load_prepare_s=prepare_seconds,original_model_load_s=stamp()-start)


def compact(model,c):
    start=stamp();keep=np.setdiff1d(np.arange(len(c['y'])),c['deleted'])
    it=torch.as_tensor(keep,device='cuda')
    mapping=torch.full((len(c['y']),),-1,device='cuda',dtype=torch.long)
    mapping[it]=torch.arange(len(it),device='cuda');edge=mapping[c['redge']]
    assert bool((edge>=0).all())
    q=dict(x=c['x'][it].clone(),y=c['y'][it].clone(),s=c['s'][it].clone(),edge=edge.clone(),
           retain=mapping[torch.as_tensor(c['retain'],device='cuda')],
           splits={k:mapping[torch.as_tensor(v,device='cuda')].cpu().numpy() for k,v in c['sp'].items() if k!='train'})
    m=copy.deepcopy(model)
    if hasattr(m,'deletion1'):
        m.deletion1.mask=model.deletion1.mask[it].clone();m.deletion2.mask=model.deletion2.mask[it].clone()
    m.eval();model.eval()
    with torch.no_grad(): error=float((m(q['x'],q['edge'])-model(c['x'],c['redge'])[it]).abs().max())
    assert error<=1e-4
    return m,q,dict(compact_and_check_s=stamp()-start,compact_logit_error=error)


def fit(model,q,seed,weight,method,steps=200):
    """Equivalent nonzero terms only; timing synchronization outside each phase."""
    core.seed_all(seed+31571);model.eval()
    pars=[p for p in model.parameters() if p.requires_grad]
    stable=method=='Full';fair=method!='CE'
    start=stamp();teacher=None;anchors=[]
    if stable:
        with torch.no_grad(): teacher=model(q['x'],q['edge']).softmax(1).detach()
    teacher_s=stamp()-start;start=stamp()
    if stable: anchors=[p.detach().clone() for p in pars]
    anchor_s=stamp()-start;start=stamp()
    opt=torch.optim.Adam(pars,lr=.001)
    train=q['retain'];groups=[train[q['s'][train]==g] for g in (0,1)]
    positive=[v[q['y'][v]==1] for v in groups]
    if any(len(v)==0 for v in groups+positive): raise ValueError('Empty fairness support')
    optimizer_group_s=stamp()-start;start=stamp()
    for _ in range(steps):
        model.train();opt.zero_grad();z=model(q['x'],q['edge'])
        if fair:p=z.softmax(1)[:,1]
        loss=F.cross_entropy(z[train],q['y'][train])
        if fair:
            pen=(p[groups[0]].mean()-p[groups[1]].mean()).abs()+(p[positive[0]].mean()-p[positive[1]].mean()).abs()
            loss=loss+weight*pen
        if stable:
            kl=F.kl_div(z[train].log_softmax(1),teacher[train],reduction='batchmean')
            near=torch.zeros((),device='cuda')
            for p,a in zip(pars,anchors):near=near+torch.sum((p-a)**2)
            loss=loss+.1*kl+.0001*near
        loss.backward();opt.step()
    optimize_s=stamp()-start
    return dict(teacher_s=teacher_s,anchor_s=anchor_s,optimizer_group_s=optimizer_group_s,optimize_s=optimize_s)


def validation(model,q):
    model.eval()
    with torch.no_grad(): z=model(q['x'],q['edge'])
    return {part:n.metric(z,q['y'],q['s'],q['splits'][part]) for part in ('val','frozen_test')},z.detach()


def check_equivalence(m,q,c,backend,weight):
    rows=[]
    for method in ('Full','Simple','CE'):
        a=copy.deepcopy(m);b=copy.deepcopy(m)
        fit(a,q,c['seed'],weight,method)
        core.fit(b,q['x'],q['edge'],q['y'],q['s'],q['retain'],weight if method!='CE' else 0.,(200,),
                 .1 if method=='Full' else 0.,.0001 if method=='Full' else 0.,c['seed']+31571,lambda z:{},lr=.001)
        a.eval();b.eval()
        with torch.no_grad():error=float((a(q['x'],q['edge'])-b(q['x'],q['edge'])).abs().max())
        rows.append(dict(method=method,max_logit_error=error))
        if error>1e-4: raise RuntimeError(f'Objective-equivalence check failed: {method} {error}')
        del a,b
    write(OUT/'equivalence'/f"{c['dataset']}_{backend}.json",rows)


def episode(dataset,seed,backend,recipe,repeats):
    c,setup=context(dataset,seed)
    folder=OUT/'work'/dataset/f'seed_{seed}'/backend
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/(backend+'.pt')).exists():
        raise RuntimeError('Fresh unlearning checkpoint already exists; never time a cache load. Use a new run output.')
    c['folder']=folder;c['args']['checkpoint_dir']=str(folder/'gnndelete_native')
    baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    start=stamp()
    with (folder/'unlearn.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        u=n.unlearn(c,backend)
    unlearn_s=stamp()-start
    unlearn_memory=torch.cuda.max_memory_allocated()-baseline
    m,q,compaction=compact(u,c)
    for p in m.parameters():p.requires_grad_(True)
    weight=recipe['weight']
    if seed==23001:check_equivalence(m,q,c,backend,weight)
    # A fixed, discarded ten-step warm-up for each method; no result-based selection.
    for method in ('Full','Simple','CE'):
        warm=copy.deepcopy(m);fit(warm,q,seed,weight,method,steps=10);del warm
    rows=[];metrics={}
    for repeat in range(repeats):
        methods=list(np.random.default_rng(seed+repeat+1901).permutation(['Full','Simple','CE']))
        for method in methods:
            gc.collect();base_memory=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            start=stamp();candidate=copy.deepcopy(m);clone_s=stamp()-start
            start=stamp();phases=fit(candidate,q,seed,weight,method);fit_wall=stamp()-start
            start=stamp();candidate.eval()
            with torch.no_grad():z=candidate(q['x'],q['edge'])
            val=n.metric(z,q['y'],q['s'],q['splits']['val']);validate_s=stamp()-start
            start=stamp();state={k:v.detach().cpu().clone() for k,v in candidate.state_dict().items()}
            torch.save(state,folder/f'{method}_{repeat}.pt');save_s=stamp()-start
            peak_delta=torch.cuda.max_memory_allocated()-base_memory
            # TEST endpoints are evaluated outside all timing and never select methods.
            test=n.metric(z,q['y'],q['s'],q['splits']['frozen_test'])
            post=clone_s+fit_wall+validate_s+save_s
            total=setup['data_load_prepare_s']+setup['original_model_load_s']+unlearn_s+compaction['compact_and_check_s']+post
            row=dict(dataset=dataset,seed=seed,backend=backend,repeat=repeat,method=method,steps=200,
                     fairness_weight=weight if method!='CE' else 0.,**setup,**compaction,unlearn_s=unlearn_s,
                     clone_s=clone_s,**phases,fit_wall_s=fit_wall,validation_s=validate_s,save_s=save_s,
                     post_ready_s=post,post_with_compaction_s=post+compaction['compact_and_check_s'],request_pipeline_s=total,
                     unlearn_peak_delta_bytes=unlearn_memory,post_peak_delta_bytes=peak_delta,
                     val_bacc=val['bacc'],val_sp=val['sp'],val_eo=val['eo'],
                     test_bacc=test['bacc'],test_sp=test['sp'],test_eo=test['eo'])
            rows.append(row);del candidate,state,z
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--max-cells',type=int);args=parser.parse_args()
    torch.set_num_threads(6);torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    p=json.loads(PROTOCOL.read_text(encoding='utf8'))
    protocol=dict(datasets=['pokec_z','pokec_n','income'],backends=['FIM','GNNDelete'],seeds=list(range(23001,23021)),
                  repeats=args.repeats,steps=200,expected_cells=120,expected_timing_rows=120*3*args.repeats,
                  deterministic=True,threads=6,warmup='10 discarded steps per method/cell; libraries/process already initialized',
                  units='Seed is experimental unit; repetitions are timing measurements, not new seeds',
                  estimand='Fresh native unlearning once/cell, replay additional maintenance five times/method; pipeline sums components, not 5 independent deletion requests.',
                  excludes='Original model training, hyperparameter search, test evaluation, experiment logging; ordinary R diagnostic is never trained.',
                  comparison_scope='Full versus efficient Simple/CE and native U; no FairGU/FGU-R cost rank or human engineering-cost claim.',
                  sources={str(x):digest(x) for x in [Path(__file__),BASE/'native_backend.py',BASE/'compensation_core.py',PROTOCOL]},
                  gpu=torch.cuda.get_device_name(0),torch=torch.__version__)
    plan=OUT/'protocol.json'
    if plan.exists() and json.loads(plan.read_text(encoding='utf8'))!=protocol:raise RuntimeError('Frozen protocol differs')
    write(plan,protocol);allrows=[];completed=0
    for dataset in protocol['datasets']:
        for seed in protocol['seeds']:
            for backend in protocol['backends']:
                path=OUT/'episodes'/dataset/f'{seed}_{backend}.json'
                if path.exists():allrows.extend(json.loads(path.read_text(encoding='utf8')));continue
                print(f'START {dataset} {seed} {backend}',flush=True)
                rows=episode(dataset,seed,backend,p['recipes'][dataset][backend],args.repeats)
                write(path,rows);allrows.extend(rows);completed+=1
                with (OUT/'timings.csv').open('w',encoding='utf-8-sig',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(allrows[0]));writer.writeheader();writer.writerows(allrows)
                write(OUT/'status.json',dict(completed_cells=len(list((OUT/'episodes').glob('*/*.json'))),expected_cells=120,
                                             timing_rows=len(allrows),last=[dataset,seed,backend]))
                print(f'DONE {dataset} {seed} {backend} unlearn={rows[0]["unlearn_s"]:.3f}s rows={len(rows)}',flush=True)
                gc.collect();torch.cuda.empty_cache()
                if args.max_cells and completed>=args.max_cells:return
    print('COMPLETE all 120 cells',flush=True)


if __name__=='__main__':main()
