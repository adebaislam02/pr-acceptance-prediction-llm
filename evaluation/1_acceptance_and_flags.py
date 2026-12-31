"""Merge prediction and flag prediction for all runs: results 1, 2 and 3."""
import sys,ast; from common import R, DATASET, RESULTS; import pandas as pd, numpy as np
from sklearn.metrics import precision_recall_fscore_support as prf, classification_report
P=R.Prompts(); D=pd.read_csv(DATASET); assert list(D.pr_url)==P.url
Y=['yes' if x else 'no' for x in D.pr_merged]; G=[set(sum(R.gold_flags(D.loc[i]),[])) for i in D.index]; O=RESULTS
D3=['fails_tests','breaks_compatibility','solution_incorrect_or_inefficient']; D4=sorted(R.DISCUSSION); EXT=['manageable_number_of_changed_lines','large_number_of_changed_lines','high_contributor_acceptance_rate','low_contributor_acceptance_rate']
ALL=list(R.RED.values())+list(R.GREEN.values()); H=[f for f in ALL if f not in D3+D4]; J=[f for f in H if f not in EXT]; RED=set(R.RED.values())
M=lambda S,F:np.array([[f in s for f in F] for s in S]).astype(int); mf=lambda T,S,F,a='macro':prf(M(T,F),M(S,F),average=a,zero_division=0)[2]
pairs=[('clear_alignment_with_issue','pr_not_aligned_with_issue'),('clear_pr_title','unclear_or_missing_pr_title'),('clear_pr_description','unclear_or_missing_pr_description'),('clear_commit_message','unclear_or_missing_commit_messages'),('good_code_quality','poor_code_quality'),('manageable_number_of_changed_lines','large_number_of_changed_lines'),('high_contributor_acceptance_rate','low_contributor_acceptance_rate'),('positive_sentiment_in_comments','negative_sentiment_in_comments'),('responsive_to_feedback','unresponsive_after_feedback')]
NAME={'gpt4omini':'GPT-4o-mini','mistral':'Mistral Small 3.2-24B','haiku45':'Claude Haiku 4.5','r1_0528':'DeepSeek R1-0528'}; RUN={'A':'A: no comments, all definitions','B':'B: with comments, all definitions','C':'C: no comments, 6 definitions'}
def ci(ok):
    r=np.random.default_rng(42); i=r.integers(0,len(ok),(2000,len(ok))); return np.percentile(np.array(ok)[i].mean(1),[2.5,97.5])
acc=[];fl=[];pf=[]; k=[True if y=='yes' else False for y in Y]; lo,hi=ci(k); acc.append(dict(run='Baseline',model='Always merged',condition='-',N=300,accuracy=np.mean(k),ci_low=lo,ci_high=hi,macro_F1=classification_report(Y,['yes']*300,output_dict=True,zero_division=0)['macro avg']['f1-score']))
n=0
for r in 'ABC':
    for m in R.MODELS:
        for c in R.CONDITIONS:
            if r=='C' and c!='zero_shot': continue
            z=R.current(P,r,m,c); ids=P.rows(c); assert sorted(z)==ids; x=pd.DataFrame([z[i] for i in ids]); pass
            n+=len(x)
            t=[Y[i] for i in ids]; a=list(x.accepted); ok=[p==q for p,q in zip(t,a)]; q=classification_report(t,a,labels=['yes','no'],output_dict=True,zero_division=0); lo,hi=ci(ok); b=dict(run=RUN[r],model=NAME[m],condition=c,N=len(ids))
            acc.append(dict(b,accuracy=np.mean(ok),ci_low=lo,ci_high=hi,precision_merged=q['yes']['precision'],recall_merged=q['yes']['recall'],F1_merged=q['yes']['f1-score'],precision_not_merged=q['no']['precision'],recall_not_merged=q['no']['recall'],F1_not_merged=q['no']['f1-score'],macro_F1=q['macro avg']['f1-score']))
            S=[set(ast.literal_eval(u))|set(ast.literal_eval(v)) for u,v in zip(x.red_flags,x.green_flags)]; g=[G[i] for i in ids]
            fl.append(dict(b,macro_F1_17_main=mf(g,S,H),micro_F1_17_main=mf(g,S,H,'micro'),macro_F1_4_number_flags=mf(g,S,EXT),macro_F1_13_judgement_flags=mf(g,S,J),macro_F1_3_discussion_influenced=mf(g,S,D3),macro_F1_4_comment_flags=mf(g,S,D4) if r=='B' else None,PRs_with_contradiction=sum(any(u in s and v in s for u,v in pairs) for s in S),unknown_flag_names=sum(f not in ALL for s in S for f in s)))
            for f in ALL:
                if f in D4 and r!='B': continue
                w=prf(M(g,[f])[:,0],M(S,[f])[:,0],average='binary',zero_division=0); pf.append(dict(b,flag=f,colour='red' if f in RED else 'green',group='3 discussion-influenced' if f in D3 else '4 comment flags' if f in D4 else '4 number flags' if f in EXT else '13 judgement flags',PRs_with_flag=int(M(g,[f]).sum()),times_predicted=int(M(S,[f]).sum()),precision=w[0],recall=w[1],F1=w[2]))
A,F,Q=map(pd.DataFrame,(acc,fl,pf)); A.round(4).to_csv(O+'1_acceptance_all_runs.csv',index=False); F.round(4).to_csv(O+'2_flags_all_runs.csv',index=False); Q.round(4).to_csv(O+'3_per_flag_all_runs.csv',index=False)
print('answers read',n,'| cells',len(F),'| rows',len(A),len(F),len(Q)); print(F.groupby('run').PRs_with_contradiction.sum(),F.unknown_flag_names.sum())
