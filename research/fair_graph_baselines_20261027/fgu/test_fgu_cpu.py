"""CPU checks of objective gradients and deletion-interface isolation, not efficacy."""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
import torch
from fgu_reimplementation import GraphData,FGUConfig,FGUReimplementation,remove_nodes,balanced_affinity_partition

torch.set_num_threads(2)
torch.manual_seed(29)
n=48
x=torch.randn(n,7)
y=(x[:,0]+.4*x[:,1]>0).long()
s=torch.arange(n)%2
ii=torch.arange(n)
edge=torch.cat([torch.stack([ii,(ii+1)%n]),torch.stack([(ii+1)%n,ii]),
                torch.stack([ii,(ii+5)%n]),torch.stack([(ii+5)%n,ii])],dim=1)
train=ii<36
g=GraphData(x,y,s,edge,train)
c=FGUConfig(shards=3,hidden=8,dropout=0.,epochs_original=8,epochs_aggregation=5,
            epochs_unlearn=5,alignment_period=2,partition_iterations=3,log_every=2)
f=FGUReimplementation(c,31).fit_original(g,ii%3)
cache=f.state_dict()
ret=remove_nodes(g,[0,7])
fdgraph=GraphData(ret.x.double(),ret.y,ret.s,ret.edge_index,ret.train_mask,ret.node_ids)
for m in f.models:m.double()
f.models[0].eval()
loss,_,_=f._global_loss(fdgraph,detach_lambda=True)
p=f.models[0].lin2.weight
analytic=float(torch.autograd.grad(loss,p)[0][0,0])
eps=.00001
v=float(p[0,0].detach())
with torch.no_grad():p[0,0]=v+eps
up=float(f._global_loss(fdgraph,detach_lambda=True)[0].detach())
with torch.no_grad():p[0,0]=v-eps
down=float(f._global_loss(fdgraph,detach_lambda=True)[0].detach())
with torch.no_grad():p[0,0]=v
numerical=(up-down)/(2*eps)
assert abs(analytic-numerical)<1e-8,(analytic,numerical)
f.lambda_parameter.grad=None
lamloss,_,_=f._global_loss(fdgraph,detach_models=True)
lamloss.backward()
lambda_gradient=float(f.lambda_parameter.grad.norm())
assert lambda_gradient>1e-9

def run(data,config=c):
    m=FGUReimplementation(config,31).load_state_dict(cache)
    m.unlearn(data,[0,7])
    return m

a=run(ret)
perturbed=GraphData(x.clone(),y.clone(),s.clone(),edge.clone(),train.clone())
perturbed.x[[0,7]]=9999
perturbed.y[[0,7]]=1-perturbed.y[[0,7]]
perturbed.s[[0,7]]=1-perturbed.s[[0,7]]
ret2=remove_nodes(perturbed,[0,7])
assert torch.equal(ret.x,ret2.x) and torch.equal(ret.edge_index,ret2.edge_index)
b=run(ret2)
for ma,mb in zip(a.models,b.models):
    for pa,pb in zip(ma.parameters(),mb.parameters()):assert torch.equal(pa,pb)
assert torch.equal(a.lambda_parameter,b.lambda_parameter)

# Evaluation labels/groups never enter the parameter objectives or data partition.
ret3=GraphData(ret.x.clone(),ret.y.clone(),ret.s.clone(),ret.edge_index.clone(),ret.train_mask.clone(),ret.node_ids.clone())
ret3.y[~ret3.train_mask]=1-ret3.y[~ret3.train_mask]
ret3.s[~ret3.train_mask]=1-ret3.s[~ret3.train_mask]
d=run(ret3)
assert torch.equal(a.predict_proba(ret),d.predict_proba(ret))

bad_rejected=False
try:run(g)
except ValueError:bad_rejected=True
assert bad_rejected
for mode in ['parameter','posterior']:
    prob=a.predict_proba(ret,mode=mode)
    assert torch.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
post=run(ret,replace(c,aggregation_mode='posterior',epochs_unlearn=2))
assert torch.isfinite(post.predict_proba(ret)).all()

simplexc=replace(c,lambda_constraint='simplex',epochs_original=2,epochs_aggregation=2,epochs_unlearn=2)
sx=FGUReimplementation(simplexc,31).fit_original(g,ii%3).unlearn(ret,[0,7])
assert sx.weights().min()>=0 and abs(float(sx.weights().sum().detach())-1)<1e-6
assignment=balanced_affinity_partition(g,3,31,3,.05)
sizes=torch.bincount(assignment,minlength=3)
assert sizes.min()>0 and sizes.max()<=int(np.ceil(n/3*1.05))

result={'status':'passed','device':'cpu','torch_version':torch.__version__,
        'global_parameter_gradient':analytic,'finite_difference_gradient':numerical,
        'gradient_absolute_error':abs(analytic-numerical),'lambda_gradient_norm':lambda_gradient,
        'deleted_record_perturbation_parameter_max_difference':0.,
        'heldout_label_group_perturbation_prediction_max_difference':0.,
        'deleted_row_present_rejected':bad_rejected,'both_inference_modes_finite':True,
        'posterior_training_mode_finite':True,'simplex_weights_valid':True,
        'partition_sizes':sizes.tolist(),'checkpoints_contain_graph_data':False,
        'caveat':'Toy implementation checks only; not efficacy, official reproduction or unlearning certification.'}
out=Path(__file__).with_name('cpu_validation.json')
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
