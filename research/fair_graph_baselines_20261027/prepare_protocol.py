from pathlib import Path
import csv,json
import numpy as np
import torch
from scipy.special import softmax
from benchmark_common import ROOT,OLD,DATASETS,dump,sha,score

def main():
    rep=ROOT.parent/'kais_submission_20261024'/'experiments'/'replication'
    with open(rep/'results.csv',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    checked=[]
    for ds in DATASETS:
        p=rep/ds/'seed_23001'/'FIM'/'predictions.npz'
        with np.load(p) as z:
            prob=torch.as_tensor(z['C'],device='cuda').softmax(1).cpu().numpy()
            result=score(prob,z['y'],z['s'],z['test_idx'])
        old=next(r for r in rows if r['dataset']==ds and r['seed']=='23001' and r['backend']=='FIM' and r['action']=='C')
        diff={k:abs(result[k]-float(old[k])) for k in ['bacc','acc','auc','f1_macro','sp','eo','eod','fpr_gap','fairgap','positive_rate','worst_group_bacc']}
        assert max(diff.values())<1e-12,diff
        checked.append(dict(dataset=ds,max_metric_error=max(diff.values())))
    dump(ROOT/'metric_crosscheck.json',dict(status='passed',source='Existing saved logits; recompute using the external-baseline metrics',checks=checked))
    protocol=dict(method='FGU-reimplementation',status='development plan fixed before standard-budget development results',
        source='https://arxiv.org/html/2505.09702v1',official_author_code_available=False,
        data_contract='Matches old 10-seed supplementary FairGU/PFComp-G comparison, not the separate 20-seed primary protocol.',
        datasets=DATASETS,confirmation_seeds=list(range(12001,12011)),development_seeds=[9101,9102,9103],
        ratio=.01,request='random TRAIN-node deletion; all incident edges removed; compact retained rows',
        train_access='Only TRAIN labels and protected-group values; held-out labels/groups replaced with -1.',
        evaluation=['BAcc','Accuracy','AUROC','MacroF1','SP','EOpp','EOdds','group rates','worst-group BAcc','separate stage timings'],
        original_epochs=500,original_aggregation_epochs=100,unlearn_epochs=500,shards=20,hidden=64,dropout=.5,
        learning_rate=.001,weight_decay=.001,alpha_candidates=[.1,.5,1.],alignment_period_candidates=[1,10],beta_local=1.,
        primary_training_aggregation='parameter',primary_inference='parameter',secondary_inference='posterior from the same final state; always report separately, no TEST selection',
        primary_selection='Per dataset, across all 3 development seeds: retain nonconstant candidates with mean VAL BAcc within 1pp of the best mean VAL BAcc; select lowest mean VAL (SP+EOpp)/2, tie-break higher BAcc, smaller alpha, then period.',
        fallback_selection='If no candidate nonconstant on all 3 development seeds, do not promote a constant classifier; report failure and diagnose before confirmation.',
        confirmation='Freeze selected configuration and implementation SHA before TEST. Run all ten prelisted seeds, retain failures and all outcomes. No changes based on TEST ranking.',
        inclusion='Eligibility depends on protocol and implementation validity, not whether it makes PFComp-G look favorable. Independent implementation stays explicitly labeled.',
        source_hashes={str(p):sha(p) for p in [ROOT/'benchmark_common.py',ROOT/'run_fgu_benchmark.py',ROOT/'fgu'/'fgu_reimplementation.py']},
        data_hashes={ds:sha(OLD/f'{ds}.npz') for ds in DATASETS})
    target=ROOT/'development_protocol.json'
    if target.exists():assert json.loads(target.read_text(encoding='utf-8'))==protocol,'Development plan already exists and differs'
    else:dump(target,protocol)
    print('Metric cross-check passed on three saved primary-protocol prediction sets; development plan saved.')

if __name__=='__main__':main()
