"""Model comparison, full multi-label metrics, contradictions, memory check, errors, association with the outcome and flag correlations: results 7 to 13."""
import sys,ast,json,itertools; from common import R, DATASET, RESULTS; import pandas as pd, numpy as np
from sklearn.metrics import precision_recall_fscore_support as prf, hamming_loss
from scipy.stats import binom, fisher_exact
P=R.Prompts(); D=pd.read_csv(DATASET); Y=['yes' if x else 'no' for x in D.pr_merged]; G=[set(sum(R.gold_flags(D.loc[i]),[])) for i in D.index]; O=RESULTS
A20=sum(P.allowed('A'),[]); A24=sum(P.allowed('B'),[]); D3=['fails_tests','breaks_compatibility','solution_incorrect_or_inefficient']; EXT=['manageable_number_of_changed_lines','large_number_of_changed_lines','high_contributor_acceptance_rate','low_contributor_acceptance_rate']; H=[f for f in A20 if f not in D3]
NAME={'gpt4omini':'GPT-4o-mini','mistral':'Mistral Small 3.2-24B','haiku45':'Claude Haiku 4.5','r1_0528':'DeepSeek R1-0528'}; M=lambda S,F:np.array([[f in s for f in F] for s in S]).astype(int)
def mcn(x,y):
    b=sum(u and not v for u,v in zip(x,y)); c=sum(v and not u for u,v in zip(x,y)); n=b+c; return b,c,(1.0 if n==0 else min(1,2*binom.cdf(min(b,c),n,.5)))
def holm(p):
    p=np.array(p); o=np.argsort(p); r=np.empty(len(p)); run=0
    for k,i in enumerate(o): run=max(run,min(1,p[i]*(len(p)-k))); r[i]=run
    return r
cell={(r,m,c):R.current(P,r,m,c) for r in 'ABC' for m in R.MODELS for c in R.CONDITIONS if r!='C' or c=='zero_shot'}; S={k:{i:set(ast.literal_eval(x['red_flags']))|set(ast.literal_eval(x['green_flags'])) for i,x in v.items()} for k,v in cell.items()}
# 1 model vs model
o=[]
for r in 'AB':
    for c in R.CONDITIONS:
        ids=P.rows(c); T=[]
        for a,b in itertools.combinations(R.MODELS,2):
            x,y=[[cell[r,m,c][i]['accepted']==Y[i] for i in ids] for m in (a,b)]; w=mcn(x,y); T.append(dict(run=r,condition=c,N=len(ids),model_A=NAME[a],acc_A=np.mean(x),model_B=NAME[b],acc_B=np.mean(y),only_A_right=w[0],only_B_right=w[1],p=w[2]))
        for t,h in zip(T,holm([t['p'] for t in T])): t['p_holm']=h
        o+=T
mc=pd.DataFrame(o).round(4); mc.to_csv(O+'7_model_vs_model_mcnemar.csv',index=False); print(mc[(mc.condition=='one_shot_unmerged')].to_string()); print('sig pairs per run/cond',mc[mc.p_holm<.05].groupby(['run','condition']).size().to_dict())
# 2 full multilabel
o=[]
for (r,m,c),z in S.items():
    ids=sorted(z)
    for nm,F in (('17 main flags',H),('all flags of the run',A24 if r=='B' else A20)):
        t,p=M([G[i] for i in ids],F),M([z[i] for i in ids],F); a=prf(t,p,average='macro',zero_division=0); b=prf(t,p,average='micro',zero_division=0); o.append(dict(run=r,model=NAME[m],condition=c,flags=nm,N=len(ids),macro_P=a[0],macro_R=a[1],macro_F1=a[2],micro_P=b[0],micro_R=b[1],micro_F1=b[2],hamming_loss=hamming_loss(t,p),exact_match=(t==p).all(1).mean()))
pd.DataFrame(o).round(4).to_csv(O+'8_multilabel_full.csv',index=False)
# 3 drift 4 contradictions
pr=[('clear_alignment_with_issue','pr_not_aligned_with_issue'),('clear_pr_title','unclear_or_missing_pr_title'),('clear_pr_description','unclear_or_missing_pr_description'),('clear_commit_message','unclear_or_missing_commit_messages'),('good_code_quality','poor_code_quality'),('manageable_number_of_changed_lines','large_number_of_changed_lines'),('high_contributor_acceptance_rate','low_contributor_acceptance_rate'),('positive_sentiment_in_comments','negative_sentiment_in_comments'),('responsive_to_feedback','unresponsive_after_feedback')]
o=[]
for (r,m,c),z in S.items():
    bad=[f for s in z.values() for f in s if f not in A24]; d=dict(run=r,model=NAME[m],condition=c,N=len(z),PRs_with_unknown_flag=sum(any(f not in A24 for f in s) for s in z.values()),unknown_names='; '.join(sorted(set(bad))),PRs_with_contradiction=sum(any(a in s and b in s for a,b in pr) for s in z.values()),both_testing_flags_allowed=sum({'includes_test_cases','missing_or_inadequate_test_cases'}<=s for s in z.values()))
    for a,b in pr: d['pair: '+a]=sum(a in s and b in s for s in z.values())
    o.append(d)
cd=pd.DataFrame(o); cd.to_csv(O+'9_contradictions_and_unknown_flags.csv',index=False); print(cd.groupby(['run','model'])[['N','PRs_with_unknown_flag','PRs_with_contradiction']+[x for x in cd if x.startswith('pair')]].sum().T.to_string()); print('gold contradictions',sum(any(a in s and b in s for a,b in pr) for s in G),'gold both tests',sum({'includes_test_cases','missing_or_inadequate_test_cases'}<=s for s in G))
# 5 memory check
cl=pd.to_datetime(D.closed_at,utc=True,errors='coerce'); print('closed_at missing',cl.isna().sum(),'range',cl.min(),cl.max()); CUT=[('gpt4omini','2023-10-01'),('mistral','2023-10-01'),('r1_0528','2024-07-31'),('r1_0528','2025-03-31'),('haiku45','2025-02-28'),('haiku45','2025-07-31')]; o=[]
for m,cu in CUT:
    aft=cl>pd.Timestamp(cu,tz='UTC')
    for r in 'AB':
        for c in R.CONDITIONS:
            z=cell[r,m,c]; ids=[i for i in z if cl.notna()[i]]; ok={i:z[i]['accepted']==Y[i] for i in ids}; d=dict(model=NAME[m],cutoff=cu,run=r,condition=c)
            for nm,sel in (('all',ids),('merged',[i for i in ids if Y[i]=='yes']),('not_merged',[i for i in ids if Y[i]=='no'])):
                b=[ok[i] for i in sel if not aft[i]]; a=[ok[i] for i in sel if aft[i]]; d.update({f'{nm}_N_before':len(b),f'{nm}_acc_before':np.mean(b) if b else None,f'{nm}_N_after':len(a),f'{nm}_acc_after':np.mean(a) if a else None,f'{nm}_p':fisher_exact([[sum(b),len(b)-sum(b)],[sum(a),len(a)-sum(a)]])[1] if a and b else None})
            o.append(d)
k=pd.DataFrame(o).round(4); k.to_csv(O+'10_memory_check_by_date.csv',index=False); print(k[k.run=='A'][['model','cutoff','condition','all_N_before','all_acc_before','all_N_after','all_acc_after','all_p','merged_p','not_merged_p']].to_string()); q=k[[x for x in k if x.endswith('_p')]].values.ravel(); q=q[~pd.isna(q)].astype(float); print('tests',len(q),'p<.05',int((q<.05).sum()),'min',q.min(), 'bonf',int((q<.05/len(q)).sum())); print(k[(k.run=='B')&(k[['all_p','merged_p','not_merged_p']].min(axis=1)<.05)][['model','cutoff','condition','all_p','merged_p','not_merged_p']].to_string())
# 6 errors, 7 flags vs outcome, correlations
o=[]
for r in 'AB':
    for f in (A24 if r=='B' else A20):
        tp=fp=fn=0
        for (rr,m,c),z in S.items():
            if rr==r:
                for i,s in z.items(): t=f in G[i]; p=f in s; tp+=t and p; fp+=p and not t; fn+=t and not p
        o.append(dict(run=r,flag=f,PRs_with_flag=sum(f in g for g in G),TP=tp,FP=fp,FN=fn,missed_rate=fn/(tp+fn),wrongly_added_rate=fp/(tp+fp) if tp+fp else None,F1=2*tp/(2*tp+fp+fn)))
er=pd.DataFrame(o).round(4); er.to_csv(O+'11_error_analysis_per_flag.csv',index=False); print(er[er.run=='A'].sort_values('F1').to_string())
o=[]
for f in A24:
    w=[Y[i]=='yes' for i in range(300) if f in G[i]]; v=[Y[i]=='yes' for i in range(300) if f not in G[i]]; pv=fisher_exact([[sum(w),len(w)-sum(w)],[sum(v),len(v)-sum(v)]])[1]; o.append(dict(flag=f,PRs=len(w),merged_with_flag=np.mean(w),merged_without_flag=np.mean(v),p=pv,p_bonferroni=min(1,24*pv)))
fo=pd.DataFrame(o).sort_values('p'); fo.round(6).to_csv(O+'12_flags_vs_merge_outcome.csv',index=False); print(fo.round(4).to_string())
X=pd.DataFrame(M(G,A24),columns=A24).corr(); X.round(4).to_csv(O+'13_flag_correlations.csv')
