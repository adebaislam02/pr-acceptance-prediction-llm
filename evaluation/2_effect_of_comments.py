"""Effect of showing the comments (Run A against Run B): result 4."""
import sys,ast,re,json,os; from common import R, DATASET, RESULTS; import pandas as pd, numpy as np
from sklearn.metrics import precision_recall_fscore_support as prf, classification_report
from scipy.stats import binom
P=R.Prompts(); D=pd.read_csv(DATASET)
Y=['yes' if x else 'no' for x in D.pr_merged]; G=[set(sum(R.gold_flags(D.loc[i]),[])) for i in D.index]
red,green=P.allowed('B'); DISC4=sorted(R.DISCUSSION); D3=['fails_tests','breaks_compatibility','solution_incorrect_or_inefficient']; EXT=['manageable_number_of_changed_lines','large_number_of_changed_lines','high_contributor_acceptance_rate','low_contributor_acceptance_rate']
H=[f for f in red+green if f not in D3+DISC4]; EV=[f for f in H if f not in EXT]; M=lambda S,F: np.array([[f in s for f in F] for s in S]).astype(int)
mf=lambda T,S,F: prf(M(T,F),M(S,F),average='macro',zero_division=0)[2]
def mc(x,y):
    b=sum(u and not v for u,v in zip(x,y)); c=sum(v and not u for u,v in zip(x,y)); n=b+c; return b,c,(1.0 if n==0 else min(1,2*binom.cdf(min(b,c),n,.5)))
def boot(a,b,n=2000,seed=42):
    r=np.random.default_rng(seed); a,b=np.array(a),np.array(b); i=r.integers(0,len(a),(n,len(a))); return np.percentile(b[i].mean(1)-a[i].mean(1),[2.5,97.5])
out=[]; pv=[]
for m in R.MODELS:
    for c in R.CONDITIONS:
        z={r:R.current(P,r,m,c) for r in 'AB'}; ids=P.rows(c); assert all(set(z[r])==set(ids) for r in 'AB'),(m,c,len(z['B']))
        t=[Y[i] for i in ids]; row=dict(model=m,cond=c,N=len(ids)); ok={}
        for r in 'AB':
            a=[z[r][i]['accepted'] for i in ids]; ok[r]=[x==y for x,y in zip(a,t)]; k=classification_report(t,a,labels=['yes','no'],output_dict=True,zero_division=0); S=[set(ast.literal_eval(z[r][i]['red_flags']))|set(ast.literal_eval(z[r][i]['green_flags'])) for i in ids]; g=[G[i] for i in ids]
            row.update({f'acc{r}':np.mean(ok[r]),f'mF1{r}':k['macro avg']['f1-score'],f'Rno{r}':k['no']['recall'],f'Ryes{r}':k['yes']['recall'],f'flag17{r}':mf(g,S,H),f'ev13{r}':mf(g,S,EV),f'ext4{r}':mf(g,S,EXT),f'd3{r}':mf(g,S,D3)})
            if r=='B': row['disc4']=mf(g,S,DISC4); row['unk']=sum(f not in red+green for s in S for f in s)
        b=mc(ok['B'],ok['A']); lo,hi=boot(ok['A'],ok['B']); row.update(gainB=b[0],lossB=b[1],p=b[2],dlo=lo,dhi=hi,pB_vs_major=mc(ok['B'],[x=='yes' for x in t])[2]); out.append(row)
o=pd.DataFrame(out); q=o.p.sort_values(); adj={}; run=0
for k,(i,p) in enumerate(q.items()): run=max(run,min(1,p*(len(q)-k))); adj[i]=run
o['p_holm']=pd.Series(adj); o.round(4).to_csv(RESULTS+'4_effect_of_comments_A_vs_B.csv',index=False); pd.set_option('display.width',250,'display.max_columns',50)
print(o[['model','cond','N','accA','accB','dlo','dhi','gainB','lossB','p','p_holm','mF1A','mF1B','RyesA','RyesB','RnoA','RnoB','pB_vs_major']].round(3).to_string()); print(o[['model','cond','flag17A','flag17B','ev13A','ev13B','ext4A','ext4B','d3A','d3B','disc4','unk']].round(3).to_string())
print('mean diff acc',(o.accB-o.accA).groupby(o.model).mean().round(3).to_dict(),'overall',round((o.accB-o.accA).mean(),3),'| flag17',(o.flag17B-o.flag17A).groupby(o.model).mean().round(3).to_dict())

