"""Retained-only deployment artifact; public fixed-feature graph contract."""
import copy,json
from pathlib import Path
import numpy as np
import torch

def export_retained(model,c,folder,name):
    folder.mkdir(parents=True,exist_ok=True);device=c['x'].device
    ids=np.setdiff1d(np.arange(len(c['y'])),c['deleted']);it=torch.as_tensor(ids,device=device)
    mapping=torch.full((len(c['y']),),-1,dtype=torch.long,device=device);mapping[it]=torch.arange(len(it),device=device)
    edge=mapping[c['redge']]
    if (edge<0).any():raise RuntimeError('Deleted edge survives export')
    released=copy.deepcopy(model);released.eval();masks={}
    if hasattr(released,'deletion1'):
        released.deletion1.mask=model.deletion1.mask[it].clone();released.deletion2.mask=model.deletion2.mask[it].clone()
        masks=dict(mask1=released.deletion1.mask.cpu(),mask2=released.deletion2.mask.cpu())
    model.eval()
    with torch.no_grad():before=model(c['x'],c['redge'])[it];after=released(c['x'][it],edge)
    difference=float((before-after).abs().max())
    if difference>1e-4:raise RuntimeError(f'Retained export changed logits: {difference}')
    torch.save(dict(weights={k:v.detach().cpu() for k,v in released.state_dict().items()},retained_original_ids=it.cpu(),
        backbone=c['args']['base_model'],input_dim=c['x'].shape[1],output_dim=2,evaluation_mode=True,**masks),folder/(name+'.pt'))
    graph=folder/'retained_graph.npz'
    if not graph.exists():np.savez_compressed(graph,x=c['q']['x'][ids],edge_index=edge.cpu().numpy(),retained_original_ids=ids)
    return dict(max_retained_logit_difference=difference,n_retained=len(ids),scope='Fixed-feature retained graph and task model only; not raw preprocessing or complete-state certified erasure')
