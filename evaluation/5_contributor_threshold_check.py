"""Effect of the minimum number of decided PRs on the contributor flags: result 14."""
from common import DATASET, RESULTS
import pandas as pd,numpy as np,json
from sklearn.metrics import roc_auc_score
d=pd.read_csv(DATASET); y=d.pr_merged.astype(bool); H,L='High contributor acceptance rate','Low contributor acceptance rate'
def J(r):
    try: return json.loads(r)
    except Exception: return {}
S=[J(x) for x in d.contributor_stats]; ok=d.contributor_stats_status.ne('unavailable (lookup failed or counts disagree with 2025 snapshot)')
dec=np.array([s.get('decided_prs') or 0 if o else 0 for s,o in zip(S,ok)]); mer=np.array([s.get('merged_prs') or 0 if o else 0 for s,o in zip(S,ok)]); rate=np.where(dec>0,100*mer/np.maximum(dec,1),np.nan)
cur=[];score=[]
for _,r in d.iterrows():
    F='(Final)' if isinstance(r['Green Flags (Final)'],str) or isinstance(r['Red Flags (Final)'],str) else '(Annotator 1)'; t=(str(r['Green Flags '+F])+','+str(r['Red Flags '+F])).lower(); cur.append(1 if 'high contributor' in t else -1 if 'low contributor' in t else 0); score.append(float(r['Total Score '+F]))
cur,score=np.array(cur),np.array(score); print('current high/low',(cur==1).sum(),(cur==-1).sum())
W=3; out=[]
def ev(new,**k):
    s=score-W*cur+W*new; out.append(dict(k,high=int((new==1).sum()),low=int((new==-1).sum()),AUC=round(roc_auc_score(y,s),4),accuracy_score_above_0=round(((s>0)==y).mean(),4)))
for m in range(5,21):
    e=dec>=m; hi,lo=np.percentile(rate[e],[75,10]); new=np.where(e&(rate>=hi),1,np.where(e&(rate<=lo),-1,0)); ev(new,min_decided_PRs=m,PRs_with_enough_history=int(e.sum()),high_cutoff=round(hi,2),low_cutoff=round(lo,2))
    if m==10: print('min 10 reproduces labels:',(new==cur).mean(), [i+2 for i in np.where(new!=cur)[0]])
ev(np.zeros(300,int),min_decided_PRs='no contributor flags'); o=pd.DataFrame(out); o.to_csv(RESULTS+'14_contributor_threshold_check.csv',index=False); print(o.to_string()); print('current',roc_auc_score(y,score),((score>0)==y).mean())
