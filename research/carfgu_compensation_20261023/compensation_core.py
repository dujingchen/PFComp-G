"""Original retain-only objective; model-agnostic, no routing or dataset imports."""
import random,time
import numpy as np
import torch
import torch.nn.functional as F

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def start(device):
    if device.type=='cuda':torch.cuda.synchronize(device)
    return time.perf_counter()
def elapsed(t,device):
    if device.type=='cuda':torch.cuda.synchronize(device)
    return time.perf_counter()-t
def fit(model,x,edge,y,s,train,weight,budgets,distill,prox,seed,validation,folder=None,lr=.001):
    seed_all(seed);model.eval();pars=[p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():teacher=model(x,edge).softmax(1).detach();anchors=[p.detach().clone() for p in pars]
    opt=torch.optim.Adam(pars,lr=lr)
    groups=[train[s[train]==g] for g in [0,1]];positive=[v[y[v]==1] for v in groups]
    if any(len(v)==0 for v in groups+positive):raise ValueError('Empty group/positive support')
    t=start(x.device);records=[];states={}
    for epoch in range(1,max(budgets)+1):
        model.train();opt.zero_grad();z=model(x,edge);p=z.softmax(1)[:,1]
        ce=F.cross_entropy(z[train],y[train]);pen=(p[groups[0]].mean()-p[groups[1]].mean()).abs()+(p[positive[0]].mean()-p[positive[1]].mean()).abs()
        kl=F.kl_div(z[train].log_softmax(1),teacher[train],reduction='batchmean');near=torch.zeros((),device=x.device)
        for param,anchor in zip(pars,anchors):near=near+torch.sum((param-anchor)**2)
        loss=ce+weight*pen+distill*kl+prox*near;loss.backward();opt.step()
        if epoch in budgets:
            seconds=elapsed(t,x.device);model.eval()
            with torch.no_grad():zv=model(x,edge)
            records.append(dict(epoch=epoch,weight=weight,distill=distill,prox=prox,lr=lr,seconds=seconds,**validation(zv)))
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if folder:
                folder.mkdir(parents=True,exist_ok=True);torch.save(state,folder/f'epoch_{epoch}.pt')
            else:states[epoch]=state
    return records,states
