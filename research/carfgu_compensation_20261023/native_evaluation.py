import copy,json
import numpy as np
import torch
import native_backend as n

def distance(z,r,idx):
    a=z[idx].softmax(1);b=r[idx].softmax(1)
    return dict(l1=float((a-b).abs().sum(1).mean()),kl=float((b*(b.clamp_min(1e-12).log()-a.clamp_min(1e-12).log())).sum(1).mean()),disagreement=float((a.argmax(1)!=b.argmax(1)).float().mean()))

def evaluate(c,backend,recipe,phase,output,eval_split='audit',selected_actions=None):
    m=n.unlearn(c,backend);folder=output/c['dataset']/f"seed_{c['seed']}"/f"{c['request']}_{c['ratio']:g}"/backend;folder.mkdir(parents=True,exist_ok=True)
    if eval_split not in ['audit','frozen_test']:raise ValueError('Unsupported evaluation split')
    audit=c['sp'][eval_split];idx=torch.as_tensor(audit,device='cuda');reference=n.predict(c['reference'],c);rows=[];saved_predictions=[];primary_reference=None;primary_name=None
    weight=recipe['weight'];steps=recipe['epoch'];lr=recipe['lr'];protect=recipe.get('distill',.1);prox=recipe.get('prox',.0001)
    original=n.metric(n.predict(c['original'],c,True),c['y'],c['s'],c['sp']['val']);base=n.metric(n.predict(m,c),c['y'],c['s'],c['sp']['val'])
    valid=bool(base['bacc']>=original['bacc']-.03 and not base['constant_prediction'])
    def add(action,z,zref,seconds,step=0,w=0.,backend_name=None,graph='retained'):
        rows.append(dict(phase=phase,eval_split=eval_split,backend=backend_name or backend,parent_backend=backend,dataset=c['dataset'],seed=c['seed'],request=c['request'],ratio=c['ratio'],action=action,graph=graph,
            backend_valid_val=valid,steps=step,weight=w,lr=lr,seconds=seconds,**n.metric(z,c['y'],c['s'],audit),
            **{'original_reference_'+k:v for k,v in distance(z,reference,idx).items()},**{'composite_reference_'+k:v for k,v in distance(z,zref,idx).items()}))
        saved_predictions.append(z.detach().clone())
    add('Original',n.predict(c['original'],c,True),reference,0.,graph='original')
    add('NoUpdate',n.predict(c['original'],c),reference,0.)
    add('NoOp',n.predict(m,c),reference,0.)
    add('Retrain',reference,reference,0.,backend_name='ExactRetrain')
    actions=[('Compensation',weight,protect,prox,steps,lr),('ProtectedCE',0.,protect,prox,steps,lr),('PureCE',0.,0.,0.,steps,lr),
      ('NoProtection',weight,0.,0.,steps,lr),('NoDistill',weight,0.,prox,steps,lr),('NoProx',weight,protect,0.,steps,lr),
      ('Original10',1.,.1,.0001,10,.001),('Original20',1.,.1,.0001,20,.001),
      ('PureCE10',0.,0.,0.,10,.001),('PureCE20',0.,0.,0.,20,.001),
      ('ProtectedCE10',0.,.1,.0001,10,.001),('ProtectedCE20',0.,.1,.0001,20,.001)]
    if selected_actions is not None:
        for budget in [50,100,200]:
            actions.extend([(f'Fixed{budget}',1.,.1,.0001,budget,.001),(f'PureCE{budget}',0.,0.,0.,budget,.001),(f'ProtectedCE{budget}',0.,.1,.0001,budget,.001)])
        actions=[a for a in actions if a[0] in selected_actions]
        missing=set(selected_actions)-{a[0] for a in actions}
        if missing:raise ValueError('Unknown actions '+str(missing))
    for action,w,d,p,budget,rate in actions:
        preds={};infos={}
        for state,m0 in [('Unlearned',m),('Reference',c['reference'])]:
            path=folder/f'{action}_{state}.pt';infofile=folder/f'{action}_{state}.json';model=copy.deepcopy(m0)
            if path.exists() and infofile.exists():model.load_state_dict(torch.load(path,weights_only=True,map_location='cuda'));info=json.loads(infofile.read_text(encoding='utf-8'))
            else:
                records,_=n.compensate(model,c,w,(budget,),rate,d,p);info=records[-1];torch.save(model.state_dict(),path);n.dump(infofile,info)
            preds[state]=n.predict(model,c);infos[state]=info
        add(action,preds['Unlearned'],preds['Reference'],infos['Unlearned']['seconds'],budget,w)
        if action in ['Compensation','Original10','Original20']:add(action,preds['Reference'],preds['Reference'],infos['Reference']['seconds'],budget,w,backend_name='ExactRetrain')
        if action=='Compensation' or (action=='Original20' and primary_reference is None):primary_reference=preds['Reference'];primary_name=action
    for row,z in zip(rows,saved_predictions):
        row['shared_target_action']=primary_name
        dist=distance(z,primary_reference,idx) if primary_reference is not None else dict(l1=None,kl=None,disagreement=None)
        row.update({'shared_primary_target_'+k:v for k,v in dist.items()})
    n.write(folder/(eval_split+'_results.csv'),rows);return rows
