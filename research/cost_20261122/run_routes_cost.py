"""Six-route system cost comparison; fixed configurations, no test selection."""
from pathlib import Path
import os,sys,json,copy,time,gc,argparse,importlib.util,contextlib,hashlib,csv
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch,numpy as np
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get('PFCOMP_BACKEND_DIR', HERE.parent/'carfgu_compensation_20261023'))
FGU=BASE.parent/'fair_graph_baselines_20261027'
OUT=Path(os.environ.get('PFCOMP_LOCAL_ARCHIVE', HERE.parents[1]/'local_archive'))/'routes_cost_20261123'
spec=importlib.util.spec_from_file_location('post_cost',HERE/'run_cost.py')
post=importlib.util.module_from_spec(spec);spec.loader.exec_module(post)
n=post.n;core=post.core
sys.path.insert(0,str(BASE));import common
f=common.fair
sys.path.insert(0,str(FGU/'fgu'))
from fgu_reimplementation import GraphData,FGUConfig,FGUReimplementation

def stamp():torch.cuda.synchronize();return time.perf_counter()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):post.write(p,obj)
def publish(model,q,path,fgu=False):
    model.eval() if not fgu else None
    with torch.no_grad():
        z=model.predict_proba(q,mode='parameter') if fgu else model(q['x'],q['edge'])
    if fgu:
        state=model.state_dict()
    else:
        state=dict(weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        if hasattr(model,'deletion1'):state['deletion_masks']=[model.deletion1.mask.cpu(),model.deletion2.mask.cpu()]
    torch.save(state,path)
    return z.detach()

def row(method,train,forget,comp,prep,metrics,peak):
    return dict(method=method,initial_train_s=train,unlearn_s=forget,compensation_s=comp,
                deployed_update_s=forget+comp,from_scratch_total_s=prep+train+forget+comp,
                shared_input_prepare_s=prep,overhead_percent=100*comp/forget if forget else None,
                peak_allocated_bytes=peak,**metrics)

def native(c,folder,recipes,prep):
    original_dir=folder/'native';original_dir.mkdir(parents=True,exist_ok=True)
    assert not (original_dir/'original.pt').exists(),'Unrecorded partial stage: do not time cached training'
    start=stamp();core.seed_all(c['seed'])
    orig=n.GCNNet(c['args'],c['x'].shape[1],2).cuda();c['original']=orig
    n.fit_base(orig,c,c['sp']['train'],original_dir/'original.pt',c['seed'],epochs=1000)
    train=stamp()-start;rows=[]
    for backend in ('FIM','GNNDelete'):
        target=original_dir/backend;target.mkdir(exist_ok=True)
        c['folder']=target;c['args']=copy.deepcopy(c['args']);c['args']['checkpoint_dir']=str(target/'gnndelete_native')
        assert not (target/(backend+'.pt')).exists()
        torch.cuda.reset_peak_memory_stats();start=stamp()
        u=n.unlearn(c,backend);m,q,info=post.compact(u,c)
        # Ready-to-publish retained state; VAL only inside the timed boundary.
        z=publish(m,q,target/'U_published.pt');n.metric(z,q['y'],q['s'],q['splits']['val'])
        delete=stamp()-start;peak=torch.cuda.max_memory_allocated()
        metrics=n.metric(z,q['y'],q['s'],q['splits']['frozen_test'])
        rows.append(row(backend,train,delete,0.,prep,metrics,peak))
        for p in m.parameters():p.requires_grad_(True)
        torch.cuda.reset_peak_memory_stats();start=stamp();candidate=copy.deepcopy(m)
        phases=post.fit(candidate,q,c['seed'],recipes[backend]['weight'],'Full')
        z=publish(candidate,q,target/'C_published.pt');n.metric(z,q['y'],q['s'],q['splits']['val'])
        comp=stamp()-start;peak=torch.cuda.max_memory_allocated()
        metrics=n.metric(z,q['y'],q['s'],q['splits']['frozen_test'])
        item=row(backend+'+PFComp-G',train,delete,comp,prep,metrics,peak);item['compensation_phases']=phases
        rows.append(item);del u,m,q,candidate,z;gc.collect();torch.cuda.empty_cache()
    del c['original'];return rows

def fairgu(c,folder,prep,template,recipe):
    args=SimpleNamespace(**template)
    args.dataset=c['dataset'];args.seed=c['seed'];args.ratio=.01;args.output=str(folder)
    args.epochs=2000;args.sens_epochs=2000;args.patience=0;args.sens_patience=0
    args.alpha=recipe['alpha'];args.beta=recipe['beta']
    train_ids=torch.as_tensor(c['sp']['train'],device='cuda');val=torch.as_tensor(c['sp']['val'],device='cuda')
    start=stamp()
    model,si=f.build_and_pretrain(args,c['q'],c['x'],c['edge'],train_ids,val,c['x'].device,c['seed'])
    info=f.fit_fair(args,model,c['x'],c['edge'],c['y'],c['s'],train_ids,val,torch.arange(len(c['y']),device='cuda'),c['x'].device)
    torch.save(model.state_dict(),folder/'fairgu_original.pt');train=stamp()-start
    torch.cuda.reset_peak_memory_stats();start=stamp();model=copy.deepcopy(model);model.return_all=False
    data=f.Data(x=c['x'],edge_index=c['edge'],y=c['y']) if hasattr(f,'Data') else n.Data(x=c['x'],edge_index=c['edge'],y=c['y'])
    fm=torch.zeros(len(c['y']),dtype=torch.bool,device='cuda');rm=fm.clone();fm[c['deleted']]=True;rm[c['retain']]=True
    unlearner=f.FIMUnlearner(model,dict(selection_weighting=1.,dampening_constant=1.,lower_bound=1.,exponent=1.),c['x'].device)
    fi=unlearner.calc_importance(fm,data);ri=unlearner.calc_importance(rm,data);unlearner.modify_weight(ri,fi)
    # Parameterized FGNN has no node-ID masks; physically retain graph rows.
    keep=np.setdiff1d(np.arange(len(c['y'])),c['deleted']);it=torch.as_tensor(keep,device='cuda')
    mapping=torch.full((len(c['y']),),-1,device='cuda',dtype=torch.long);mapping[it]=torch.arange(len(it),device='cuda')
    x=c['x'][it];edge=mapping[c['redge']];z=f.predict(model,x,edge)
    vi=mapping[val].cpu().numpy();yi=c['y'][it];ss=c['s'][it]
    n.metric(z,yi,ss,vi);torch.save(model.state_dict(),folder/'fairgu_published.pt')
    delete=stamp()-start;peak=torch.cuda.max_memory_allocated()
    ti=mapping[torch.as_tensor(c['sp']['frozen_test'],device='cuda')].cpu().numpy()
    metrics=n.metric(z,yi,ss,ti)
    item=row('FairGU',train,delete,0.,prep,metrics,peak)
    item['training_details']=dict(sensitive=si,fair_model=info)
    return [item]

def fgu(c,folder,prep,config):
    start=stamp();train_mask=torch.zeros(len(c['y']),dtype=torch.bool,device='cuda');train_mask[c['sp']['train']]=True
    yy=c['y'].clone();ss=c['s'].clone();yy[~train_mask]=-1;ss[~train_mask]=-1
    original=GraphData(c['x'],yy,ss,c['edge'],train_mask)
    model=FGUReimplementation(FGUConfig(**config),seed=c['seed'])
    core.seed_all(c['seed']);model.fit_original(original)
    torch.save(model.state_dict(),folder/'fgu_original.pt');train=stamp()-start
    torch.cuda.reset_peak_memory_stats();start=stamp()
    keep=np.setdiff1d(np.arange(len(c['y'])),c['deleted']);it=torch.as_tensor(keep,device='cuda')
    mapping=torch.full((len(c['y']),),-1,device='cuda',dtype=torch.long);mapping[it]=torch.arange(len(it),device='cuda')
    retained=GraphData(c['x'][it],yy[it],ss[it],mapping[c['redge']],train_mask[it],node_ids=it)
    model.unlearn(retained,c['deleted'].tolist())
    prob=publish(model,retained,folder/'fgu_published.pt',fgu=True)
    # FGU returns P(Y=1) as [N], not a two-class probability matrix.
    if prob.ndim==1:prob=torch.stack((1-prob,prob),dim=1)
    if prob.ndim!=2 or prob.shape[1]!=2:raise ValueError('Unexpected FGU probability shape')
    logits=torch.log(prob.clamp_min(1e-30))
    vi=mapping[torch.as_tensor(c['sp']['val'],device='cuda')].cpu().numpy()
    n.metric(logits,c['y'][it],c['s'][it],vi)
    delete=stamp()-start;peak=torch.cuda.max_memory_allocated()
    ti=mapping[torch.as_tensor(c['sp']['frozen_test'],device='cuda')].cpu().numpy()
    return [row('FGU-R',train,delete,0.,prep,n.metric(logits,c['y'][it],c['s'][it],ti),peak)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--max-stages',type=int);opt=ap.parse_args()
    torch.set_num_threads(6);torch.use_deterministic_algorithms(True)
    p=json.loads(post.PROTOCOL.read_text(encoding='utf8'))
    template_path=common.ROUTES/'confirmation/alpha_1/models/pokec_z/seed_5011/command.json'
    template=json.loads(template_path.read_text(encoding='utf8'))['args']
    fairrecipe_path=BASE/'fairgu_direct/frozen_recipe.json'
    fairrecipes=json.loads(fairrecipe_path.read_text(encoding='utf8'))['recipes']
    configs={};frozenfiles=[]
    for ds in ('pokec_z','pokec_n','income'):
        fp=FGU/'fgu/frozen'/(ds+'.json');frozenfiles.append(fp)
        frozen=json.loads(fp.read_text(encoding='utf8'));configs[ds]=frozen['datasets'][ds]['config']
    plan=dict(datasets=['pokec_z','pokec_n','income'],seeds=list(range(23001,23021)),stages=['native','fairgu','fgu'],
              expected_stages=180,expected_routes=360,deterministic=True,threads=6,
              scope='Fixed-recipe system routes with different architectures, not matched-quality algorithm speed ranking.',
              timing='Each initial training actually executed once; native original shared by FIM/GNNDelete; deletion actually executed once per seed. Post=delete+comp, cold total=input preparation+train+delete+comp. Validation and checkpoint save inside timing; test metrics outside.',
              excludes='No ordinary R diagnostic, hyperparameter search or human development-cost measurement.',
              fairgu_income='Frozen prior default alpha=1,beta=1, not fully tuned.',
              fgu_configs=configs,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
              sources={str(x):sha(x) for x in [Path(__file__),HERE/'run_cost.py',BASE/'native_backend.py',Path(f.__file__),FGU/'fgu/fgu_reimplementation.py',fairrecipe_path,template_path,*frozenfiles]})
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text(encoding='utf8'))==plan
    write(OUT/'protocol.json',plan);completed=0
    for ds in plan['datasets']:
      for seed in plan['seeds']:
       for stage in plan['stages']:
        result=OUT/'episodes'/ds/f'{seed}_{stage}.json'
        if result.exists():continue
        print(f'START {ds} {seed} {stage}',flush=True)
        folder=OUT/'work'/ds/f'seed_{seed}'/stage
        if folder.exists():raise RuntimeError('Partial stage exists; preserve it and explicitly restart in a fresh directory')
        folder.mkdir(parents=True);c,setup=post.context(ds,seed);prep=setup['data_load_prepare_s']
        with (folder/'stage.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            if stage=='native':rows=native(c,folder,p['recipes'][ds],prep)
            elif stage=='fairgu':rows=fairgu(c,folder,prep,template,fairrecipes.get(ds,dict(alpha=1.,beta=1.)))
            else:rows=fgu(c,folder,prep,configs[ds])
        for r in rows:r.update(dataset=ds,seed=seed,stage=stage)
        write(result,rows);completed+=1
        files=list((OUT/'episodes').glob('*/*.json'))
        write(OUT/'status.json',dict(completed_stages=len(files),expected_stages=180,last=[ds,seed,stage]))
        flat=[row for path in files for row in json.loads(path.read_text(encoding='utf8'))]
        numeric=[{k:v for k,v in row.items() if not isinstance(v,dict)} for row in flat]
        keys=list(dict.fromkeys(k for r in numeric for k in r))
        with (OUT/'routes.csv').open('w',encoding='utf-8-sig',newline='') as out:
            w=csv.DictWriter(out,fieldnames=keys);w.writeheader();w.writerows(numeric)
        print(f'DONE {ds} {seed} {stage} rows={len(rows)}',flush=True)
        del c;gc.collect();torch.cuda.empty_cache()
        if opt.max_stages and completed>=opt.max_stages:return
    print('COMPLETE all 180 stages, 360 route rows',flush=True)

if __name__=='__main__':main()
