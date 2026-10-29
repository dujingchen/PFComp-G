from pathlib import Path
import json,itertools,csv
import numpy as np,pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;OUT=H/'replication';P=H.parent/'paper_rewriting_output'/'final_paper'
protocol=json.loads((H/'preregistered_protocol.json').read_text('utf-8'))
expected=list(itertools.product(protocol['datasets'],protocol['seeds']))
missing=[(ds,seed) for ds,seed in expected if not (OUT/ds/f'seed_{seed}'/'complete.json').exists()]
if missing:raise SystemExit(f'Incomplete: {len(missing)} cells; no final analysis generated')
rows=[]
for ds,seed in expected:rows+=json.loads((OUT/ds/f'seed_{seed}'/'complete.json').read_text('utf-8'))['rows']
d=pd.DataFrame(rows);d.to_csv(OUT/'results.csv',index=False)
assert len(d)==1080 and not d.duplicated(['dataset','seed','backend','action']).any()
expected_keys=set(itertools.product(protocol['datasets'],protocol['seeds'],protocol['backends'],['U','CE','StableCE','C','GateCE','GateStableCE','GateC','R','RC']))
assert set(d[['dataset','seed','backend','action']].itertuples(index=False,name=None))==expected_keys
assert np.isfinite(d[['bacc','sp','eo','eod','worst_group_bacc','compact_logit_error']].to_numpy()).all()
summary=d.groupby(['dataset','backend','action']).agg({k:['mean','std','count'] for k in ['bacc','sp','eo','eod','worst_group_bacc']})
summary.to_csv(OUT/'summary.csv')
def paired(ds,b,action,control,key):
 x=d[(d.dataset==ds)&(d.backend==b)].pivot(index='seed',columns='action',values=key)
 assert len(x)==20 and np.isfinite(x.to_numpy()).all()
 return (x[action]-x[control]).to_numpy()
def flip_p(x):
 # Full enumeration, ties included. Sign symmetry is a working null assumption.
 sums=np.array([0.])
 for v in x:sums=np.concatenate([sums+v,sums-v])
 return float(np.mean(sums>=x.sum()-1e-12))
tests=[]
for ds,b,key,control in itertools.product(protocol['datasets'],protocol['backends'],['sp','eo'],['CE','StableCE']):
 x=-paired(ds,b,'C',control,key)
 tests.append(dict(dataset=ds,backend=b,metric=key,control=control,n=len(x),gain_pp=float(x.mean()*100),p=flip_p(x)))
order=np.argsort([r['p'] for r in tests]);prev=0.
for rank,i in enumerate(order):
 prev=max(prev,min(1.,tests[i]['p']*(len(tests)-rank)));tests[i]['holm_p']=prev;tests[i]['reject']=prev<=.05
pd.DataFrame(tests).to_csv(OUT/'primary_tests.csv',index=False)
rng=np.random.default_rng(570031);effects=[]
for ds,b,action,control,key in itertools.product(protocol['datasets'],protocol['backends'],['C','GateC'],['U','CE','StableCE','GateCE','GateStableCE'],['bacc','sp','eo','eod']):
 x=paired(ds,b,action,control,key);boot=x[rng.integers(0,len(x),size=(20000,len(x)))].mean(1)
 effects.append(dict(dataset=ds,backend=b,action=action,control=control,metric=key,n=len(x),delta_pp=float(x.mean()*100),
   lo_pp=float(np.quantile(boot,.025)*100),hi_pp=float(np.quantile(boot,.975)*100),
   one_sided_t_lower_pp=float((x.mean()-t.ppf(.95,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))*100),
   positive_seeds=int((x>0).sum()),negative_seeds=int((x<0).sum())))
pd.DataFrame(effects).to_csv(OUT/'paired_effects.csv',index=False)
gates=d[d.action.str.startswith('Gate')].groupby(['dataset','backend','action']).selected_gate.agg(['mean','sum','count']).reset_index()
gates.to_csv(OUT/'gate_acceptance.csv',index=False)
names={'pokec_z':'Pokec-z','pokec_n':'Pokec-n','income':'Income'}
def val(ds,b,a,k):
 v=d[(d.dataset==ds)&(d.backend==b)&(d.action==a)][k]*100
 return f'{v.mean():.3f} $\\pm$ {v.std(ddof=1):.3f}'
tab=[r'\begin{table}[p]\centering\scriptsize',r'\caption{物理压缩保留图上的新随机化重复，1\%随机删除，20种子均值$\pm$样本标准差，单位\%。参数在本轮测试输出前冻结。}\label{tab:replication}',r'\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llllll}',r'\toprule 设置 & 动作 & BAcc $\uparrow$ & SP $\downarrow$ & EOpp $\downarrow$ & EOdds $\downarrow$\\\midrule']
for ds,b in itertools.product(protocol['datasets'],protocol['backends']):
 for a in ['U','CE','StableCE','C']:
  tab.append(names[ds]+'/'+b+' & '+{'StableCE':'稳定CE'}.get(a,a)+' & '+' & '.join(val(ds,b,a,k) for k in ['bacc','sp','eo','eod'])+r'\\')
tab.append(r'\bottomrule\end{tabular}\end{adjustbox}\end{table}')
(P/'table_replication.tex').write_text('\n'.join(tab),'utf-8')
testtab=[r'\begin{table}[p]\centering\scriptsize',r'\caption{新重复的24项预定单侧检验。增益为控制差距减C差距，单位百分点；$p_H$为24项Holm校正值。符号翻转检验依赖文中工作假设。}\label{tab:replication-tests}',r'\begin{tabular}{llllrr}',r'\toprule 设置 & 控制 & 终点 & 增益 & $p$ & $p_H$\\\midrule']
for r in tests:testtab.append(f"{names[r['dataset']]}/{r['backend']} & {r['control']} & {'SP' if r['metric']=='sp' else 'EOpp'} & {r['gain_pp']:.3f} & {r['p']:.2g} & {r['holm_p']:.2g}"+r'\\')
testtab.append(r'\bottomrule\end{tabular}\end{table}')
(P/'table_replication_tests.tex').write_text('\n'.join(testtab),'utf-8')
gt=[r'\begin{table}[p]\centering\scriptsize',r'\caption{验证检查后的全部请求结果，20种子均值。采用比例为满足预定验证条件的比例，回退请求仍计入总体。单位\%。}\label{tab:gate}',r'\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llllll}',r'\toprule 设置 & 动作 & 采用比例 & BAcc & SP & EOpp\\\midrule']
for ds,b,a in itertools.product(protocol['datasets'],protocol['backends'],['GateCE','GateStableCE','GateC']):
 v=d[(d.dataset==ds)&(d.backend==b)&(d.action==a)]
 gt.append(f'{names[ds]}/{b} & '+{'GateStableCE':'Gate稳定CE'}.get(a,a)+f" & {v.selected_gate.mean()*100:.0f} & {v.bacc.mean()*100:.3f} & {v.sp.mean()*100:.3f} & {v.eo.mean()*100:.3f}"+r'\\')
gt.append(r'\bottomrule\end{tabular}\end{adjustbox}\end{table}')
(P/'table_gate.tex').write_text('\n'.join(gt),'utf-8')
# New figures; graphing all settings prevents selecting favorable outcomes.
fig,axs=plt.subplots(2,3,figsize=(10.5,5.8),sharey=False)
for col,ds in enumerate(protocol['datasets']):
 for row,b in enumerate(protocol['backends']):
  ax=axs[row,col]
  for a,marker,color in [('U','o','#777777'),('CE','s','#0072B2'),('StableCE','^','#009E73'),('C','D','#D55E00'),('GateC','P','#CC79A7')]:
   v=d[(d.dataset==ds)&(d.backend==b)&(d.action==a)]
   ax.errorbar(v.bacc.mean()*100,(v.sp.mean()+v.eo.mean())*50,xerr=v.bacc.std()*100/np.sqrt(20),yerr=(v.sp+v.eo).std()*50/np.sqrt(20),
      fmt=marker,color=color,label=a,markersize=5,capsize=2)
  ax.set_title(names[ds]+' / '+b,fontsize=10);ax.set_xlabel('Balanced accuracy (%)');ax.set_ylabel('Mean SP / EOpp gap (%)');ax.grid(alpha=.2)
axs[0,0].legend(fontsize=7,ncol=2)
fig.tight_layout();F=P/'figures';fig.savefig(F/'09_replication_tradeoff.pdf',bbox_inches='tight');fig.savefig(F/'09_replication_tradeoff.png',dpi=180,bbox_inches='tight');plt.close(fig)
# Per-seed fairness effects: C minus matched CE, both endpoints.
fig,axs=plt.subplots(2,3,figsize=(10.5,5.5),sharey=True)
for col,ds in enumerate(protocol['datasets']):
 for row,b in enumerate(protocol['backends']):
  ax=axs[row,col]
  for j,key in enumerate(['sp','eo']):
   x=paired(ds,b,'C','CE',key)*100
   ax.scatter(np.full(20,j)+np.linspace(-.13,.13,20),x,s=12,color=['#0072B2','#D55E00'][j],alpha=.75)
   ax.plot([j-.2,j+.2],[x.mean()]*2,c='black',lw=2)
  ax.axhline(0,c='gray',ls='--',lw=.8);ax.set_xticks([0,1],['SP','EOpp']);ax.set_title(names[ds]+' / '+b,fontsize=10);ax.set_ylabel('C minus CE (percentage points)');ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(F/'10_replication_seed_effects.pdf',bbox_inches='tight');fig.savefig(F/'10_replication_seed_effects.png',dpi=180,bbox_inches='tight');plt.close(fig)
report=dict(cells=len(expected),backend_episodes=120,rows=len(d),failed=0,max_compact_logit_error=float(d.compact_logit_error.max()),
 primary_tests=tests,holm_rejections=sum(r['reject'] for r in tests),gate_acceptance=gates.to_dict('records'),
 environment='RTX 5070 Ti; torch 2.11.0+cu128; CUDA12.8; executable D:/experiment/shiyan/.venv_cuda/Scripts/python.exe',
 wall_seconds_sum=sum(json.loads((OUT/ds/f'seed_{seed}'/'complete.json').read_text('utf-8'))['wall_seconds'] for ds,seed in expected))
(OUT/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps({k:report[k] for k in ['cells','backend_episodes','rows','failed','max_compact_logit_error','holm_rejections','wall_seconds_sum']},ensure_ascii=False))
