"""Native OpenGU GCN/GNNDelete operators, disjoint VAL; no TEST evaluation."""
from pathlib import Path
import copy,csv,importlib.util,json,os,sys,types,shutil
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,f1_score,accuracy_score,recall_score
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph
import compensation_core as core
ROOT=Path(__file__).resolve().parent;OPENGU=ROOT.parents[1]/'CARFGU_20261022'/'OpenGU'/'GULib-master'
sys.path.insert(0,str(ROOT/'dependencies'));sys.path.insert(0,str(OPENGU));os.chdir(OPENGU)
saved_argv=sys.argv;sys.argv=[sys.argv[0]]
from parameter_parser import parameter_parser
from model.base_gnn.gcn import GCNNet
from model.base_gnn.gat import GATNet
from model.base_gnn.deletion import GCNDelete,GATDelete
from task.GNNDeleteTrainer import GNNDeleteTrainer
DEFAULTS=parameter_parser();sys.argv=saved_argv
spec=importlib.util.spec_from_file_location('isolated_fim',ROOT.parent/'carfgu_redesign_20261023'/'sources'/'FairGU'/'exp'/'fim_graph.py')
fim_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(fim_module)

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def split(q,seed):
    ids=np.arange(len(q['y']));rest,test=train_test_split(ids,test_size=.2,stratify=q['y']*2+q['s'],random_state=seed)
    train,held=train_test_split(rest,test_size=.375,stratify=(q['y']*2+q['s'])[rest],random_state=seed+1)
    val,audit=train_test_split(held,test_size=.5,stratify=(q['y']*2+q['s'])[held],random_state=seed+2)
    return {k:np.sort(v) for k,v in dict(train=train,val=val,audit=audit,frozen_test=test).items()}
def metric(z,y,s,idx):
    idx=np.asarray(idx);yt=y.detach().cpu().numpy()[idx];st=s.detach().cpu().numpy()[idx]
    prob=z.detach().softmax(1).cpu().numpy()[idx,1];pred=z.detach().argmax(1).cpu().numpy()[idx]
    rates=[pred[st==g].mean() for g in [0,1]];tpr=[pred[(st==g)&(yt==1)].mean() for g in [0,1]];fpr=[pred[(st==g)&(yt==0)].mean() for g in [0,1]]
    sp=float(abs(rates[0]-rates[1]));eo=float(abs(tpr[0]-tpr[1]));fp=float(abs(fpr[0]-fpr[1]))
    return dict(bacc=float(balanced_accuracy_score(yt,pred)),acc=float(accuracy_score(yt,pred)),auc=float(roc_auc_score(yt,prob)),f1_macro=float(f1_score(yt,pred,average='macro')),
        sp=sp,eo=eo,fpr_gap=fp,eod=max(eo,fp),fairgap=.5*(sp+eo),positive_rate=float(pred.mean()),constant_prediction=bool(np.unique(pred).size==1),
        group0_n=int((st==0).sum()),group1_n=int((st==1).sum()),group0_pos_n=int(((st==0)&(yt==1)).sum()),group1_pos_n=int(((st==1)&(yt==1)).sum()),
        group0_tpr=float(tpr[0]),group1_tpr=float(tpr[1]),group0_fpr=float(fpr[0]),group1_fpr=float(fpr[1]),
        group0_positive_rate=float(rates[0]),group1_positive_rate=float(rates[1]),
        group0_bacc=float(.5*(tpr[0]+1-fpr[0])),group1_bacc=float(.5*(tpr[1]+1-fpr[1])),
        worst_group_bacc=float(min(.5*(tpr[0]+1-fpr[0]),.5*(tpr[1]+1-fpr[1]))))
def predict(m,c,original=False):
    m.eval()
    with torch.no_grad():return m(c['x'],c['edge'] if original else c['redge'])
class Log:
    def info(self,*args):pass

def fit_base(model,c,train,path,seed,epochs=1000):
    meta=path.with_suffix('.json')
    if path.exists() and meta.exists():model.load_state_dict(torch.load(path,weights_only=True,map_location=c['x'].device));return json.loads(meta.read_text(encoding='utf-8'))
    core.seed_all(seed);opt=torch.optim.Adam(model.parameters(),lr=.005,weight_decay=1e-6);best=float('inf');best_epoch=0;history=[];t=core.start(c['x'].device)
    edge=c['edge'] if len(train)==len(c['sp']['train']) else c['redge']
    it=torch.as_tensor(train,device=c['x'].device);iv=torch.as_tensor(c['sp']['val'],device=c['x'].device)
    for epoch in range(1,epochs+1):
        model.train();opt.zero_grad();z=model(c['x'],edge);loss=F.cross_entropy(z[it],c['y'][it]);loss.backward();opt.step()
        if epoch%10==0:
            model.eval()
            with torch.no_grad():out=model(c['x'],edge);value=float(F.cross_entropy(out[iv],c['y'][iv]))
            history.append(dict(epoch=epoch,val_ce=value))
            if value<best:best=value;best_epoch=epoch;state=copy.deepcopy(model.state_dict())
    seconds=core.elapsed(t,c['x'].device);model.load_state_dict(state);torch.save(state,path)
    info=dict(seconds=seconds,executed_epochs=epochs,best_epoch=best_epoch,best_val_ce=best,history=history);dump(meta,info);return info

def prepare(dataset,seed,output,ratio=.01,request='random',device_name='cuda',backbone='GCN',train_epochs=1000,unlearn_epochs=200):
    if backbone not in ['GCN','GAT']:raise ValueError('Unsupported backbone: '+backbone)
    if not 0<ratio<1:raise ValueError('Deletion ratio must lie in (0,1)')
    if request not in ['random','group0','group1','group0_positive','group1_positive']:raise ValueError('Unknown request distribution: '+request)
    folder=output/dataset/f'seed_{seed}'/f'{request}_{ratio:g}';folder.mkdir(parents=True,exist_ok=True)
    file=np.load(ROOT/f'{dataset}.npz');q={k:file[k] for k in file.files};sp=split(q,seed)
    rng=np.random.default_rng(seed+771);n=max(1,int(round(len(sp['train'])*ratio)));pool=sp['train']
    if request.startswith('group'):
        group=int(request[5]);pool=pool[q['s'][pool]==group]
        if request.endswith('_positive'):pool=pool[q['y'][pool]==1]
    if n>len(pool):raise ValueError(f'Insufficient request pool: need{n}, available{len(pool)}; not truncating request')
    deleted=np.sort(rng.choice(pool,n,replace=False));retain=np.setdiff1d(sp['train'],deleted)
    device=torch.device(device_name);edge=torch.as_tensor(np.stack([q['row'],q['col']]),device=device);deletedt=torch.as_tensor(deleted,device=device)
    df=torch.isin(edge[0],deletedt)|torch.isin(edge[1],deletedt);redge=edge[:,~df]
    args=copy.deepcopy(DEFAULTS);args.update(dataset_name=dataset,base_model=backbone,downstream_task='node',hidden_dim=64,out_dim=2,cuda=0,
        unlearning_epochs=unlearn_epochs,test_freq=10,num_runs=1,num_epochs=train_epochs,checkpoint_dir=str(folder/'gnndelete_native'),unlearning_model='gnndelete_nodeemb')
    c=dict(q=q,sp=sp,deleted=deleted,retain=retain,x=torch.as_tensor(q['x'],device=device),y=torch.as_tensor(q['y'],device=device).long(),s=torch.as_tensor(q['s'],device=device).long(),
           edge=edge,redge=redge,df=df,args=args,folder=folder,dataset=dataset,seed=seed,ratio=ratio,request=request)
    model_class=GCNNet if backbone=='GCN' else GATNet
    shared=folder.parent/'original_shared.pt'
    if not (folder/'original.pt').exists() and shared.exists():
        shutil.copy2(shared,folder/'original.pt');shutil.copy2(shared.with_suffix('.json'),folder/'original.json')
    core.seed_all(seed);orig=model_class(args,q['x'].shape[1],2).to(device)
    fit_base(orig,c,sp['train'],folder/'original.pt',seed,epochs=train_epochs)
    if not shared.exists():shutil.copy2(folder/'original.pt',shared);shutil.copy2(folder/'original.json',shared.with_suffix('.json'))
    core.seed_all(seed);ref=model_class(args,q['x'].shape[1],2).to(device)
    fit_base(ref,c,retain,folder/'retrain.pt',seed,epochs=train_epochs)
    c['original']=orig;c['reference']=ref
    np.savez_compressed(folder/'splits.npz',**sp);np.save(folder/'deleted.npy',deleted)
    dump(folder/'contract.json',dict(dataset=dataset,seed=seed,ratio=ratio,request=request,n_deleted=len(deleted),backbone=backbone,profile='Official FairGU known-fixed data, native OpenGU '+backbone+'64/dropout.5',
        test='Frozen TEST labels/performance never used in development; full transductive graph forward is permitted',original_selection=f'VAL CE, every10/{train_epochs}epochs',
        gnndelete='Native class and native layerwise loss/trainer; VAL callback fixed to VAL, not legacy TEST; backbone gradient computation frozen only during deletion, then task parameters trainable for compensation',
        preprocessing='Original fixed features; no full preprocessing or full-state erasure certificate'))
    return c

def unlearn(c,backend):
    path=c['folder']/(backend+'.pt');infofile=path.with_suffix('.json');args=c['args'];device=c['x'].device
    if backend=='FIM':
        m=copy.deepcopy(c['original'])
        if path.exists():m.load_state_dict(torch.load(path,weights_only=True,map_location=device));return m
        t=core.start(device);d=Data(x=c['x'],edge_index=c['edge'],y=c['y']);fm=torch.zeros(len(c['y']),dtype=torch.bool,device=device);rm=fm.clone();fm[c['deleted']]=True;rm[c['retain']]=True
        u=fim_module.FIMUnlearner(m,dict(selection_weighting=1.,dampening_constant=1.,exponent=1.,lower_bound=1.),device)
        fi=u.calc_importance(fm,d);ri=u.calc_importance(rm,d);u.modify_weight(ri,fi)
        changes=sum(int((p!=q).sum()) for p,q in zip(m.parameters(),c['original'].parameters()))
        torch.save(m.state_dict(),path);dump(infofile,dict(seconds=core.elapsed(t,device),changed_values=changes,gamma=1,lam=1));return m
    endpoints=c['edge'][:,c['df']].flatten().unique();masks=[];edge_masks=[]
    for hops in [1,2]:
        _,local,_,mask=k_hop_subgraph(endpoints,hops,c['edge'],num_nodes=len(c['y']));nodes=torch.zeros(len(c['y']),dtype=torch.bool,device=device);nodes[local.flatten().unique()]=True;masks.append(nodes);edge_masks.append(mask)
    deletion_class=GATDelete if args['base_model']=='GAT' else GCNDelete
    m=deletion_class(args,c['x'].shape[1],2,mask_1hop=masks[0],mask_2hop=masks[1]).to(device)
    if path.exists():m.load_state_dict(torch.load(path,weights_only=True,map_location=device));return m
    m.load_state_dict(c['original'].state_dict(),strict=False)
    for name,p in m.named_parameters():p.requires_grad_('deletion' in name)
    data=Data(x=c['x'],y=c['y'],edge_index=c['edge'],df_mask=c['df'],dr_mask=~c['df'],sdf_mask=edge_masks[1],
        sdf_node_1hop_mask=masks[0],sdf_node_2hop_mask=masks[1])
    de=c['edge'][:,c['df']];data.directed_df_edge_index=de[:,de[0]<de[1]]
    for label in ['train','val','test']:
        mask=torch.zeros(len(c['y']),dtype=torch.bool,device=device)
        if label!='test':mask[torch.as_tensor(c['sp'][label],device=device)]=True
        setattr(data,label+'_mask',mask)
    trainer=GNNDeleteTrainer(args,Log(),m,data);(c['folder']/'gnndelete_native').mkdir(exist_ok=True)
    def validation(self,stage='val'):
        assert stage=='val';z=predict(self.model,c);v=metric(z,c['y'],c['s'],c['sp']['val']);idx=torch.as_tensor(c['sp']['val'],device=device)
        loss=float(F.cross_entropy(z[idx],c['y'][idx]));return loss,v['acc'],0.,v['f1_macro'],dict(val_loss=loss,val_acc=v['acc'],val_f1=v['f1_macro'])
    trainer.eval_node_fullbatch_del=types.MethodType(validation,trainer)
    core.seed_all(c['seed']+7181);opt=[torch.optim.Adam(m.deletion1.parameters(),lr=.01),torch.optim.Adam(m.deletion2.parameters(),lr=.01)]
    t=core.start(device);trainer.train_node_fullbatch_del(np.zeros(1),0,opt)
    selected=c['folder']/'gnndelete_native'/'model_best.pt';m.load_state_dict(torch.load(selected,weights_only=True,map_location=device)['model_state'])
    for p in m.parameters():p.requires_grad_(True)
    torch.save(m.state_dict(),path);dump(infofile,dict(seconds=core.elapsed(t,device),executed_epochs=args['unlearning_epochs'],selection='native VAL accuracy+macroF1 every10',
        native_model_source=str(OPENGU/'model/base_gnn/deletion.py'),native_trainer_source=str(OPENGU/'task/GNNDeleteTrainer.py')));return m

def compensate(m,c,weight,budgets,lr,distill=.1,prox=.0001,folder=None):
    return core.fit(m,c['x'],c['redge'],c['y'],c['s'],torch.as_tensor(c['retain'],device=c['x'].device),weight,budgets,distill,prox,c['seed']+31571,
        lambda z:metric(z,c['y'],c['s'],c['sp']['val']),folder,lr)
