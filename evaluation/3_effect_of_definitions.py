"""Effect of defining all flags (Run A against Run C): results 5 and 6."""
import sys,ast,os,collections; from common import R, DATASET, RESULTS; import pandas as pd, numpy as np
from sklearn.metrics import precision_recall_fscore_support as prf, f1_score
from scipy.stats import binom
P=R.Prompts(); D=pd.read_csv(DATASET); Y=np.array(['yes' if x else 'no' for x in D.pr_merged]); G=[set(sum(R.gold_flags(D.loc[i]),[])) for i in D.index]
red,green=P.allowed('A'); ALL=red+green; D3=['fails_tests','breaks_compatibility','solution_incorrect_or_inefficient']; SIX=R.ORIGINAL_6; EXT=[f for f in SIX if 'align' not in f]; H=[f for f in ALL if f not in D3]; EV=[f for f in H if f not in EXT]; ND=[f for f in H if f not in SIX]; ids=list(range(300))
M=lambda S,F:np.array([[f in s for f in F] for s in S]).astype(int); mf=lambda T,S:prf(T,S,average='macro',zero_division=0)[2]
def f1vec(T,S): tp=(T&S).sum(0); d=T.sum(0)+S.sum(0); return np.where(d>0,2*tp/np.maximum(d,1),0).mean()
rng=np.random.default_rng(42); B=rng.integers(0,300,(2000,300)); out=[]; pf=[]
for m in R.MODELS:
    z={r:R.current(P,r,m,'zero_shot') for r in 'AC'}; assert all(sorted(z[r])==ids for r in 'AC'),(m,len(z['C'])); S={r:[set(ast.literal_eval(z[r][i]['red_flags']))|set(ast.literal_eval(z[r][i]['green_flags'])) for i in ids] for r in 'AC'}; a={r:np.array([z[r][i]['accepted'] for i in ids]) for r in 'AC'}
    print(m,collections.Counter(x['status'] for x in z['C'].values()),{x['provider'] for x in z['C'].values()},'unknown',sum(f not in ALL for s in S['C'] for f in s),'finish',{x['finish_reason'] for x in z['C'].values()})
    ok={r:a[r]==Y for r in 'AC'}; b=int((ok['A']&~ok['C']).sum()); c=int((~ok['A']&ok['C']).sum()); n=b+c; row=dict(model=m,accC=ok['C'].mean(),accA=ok['A'].mean(),A_only_right=b,C_only_right=c,p=min(1,2*binom.cdf(min(b,c),n,.5)) if n else 1,mF1C=f1_score(Y,a['C'],average='macro'),mF1A=f1_score(Y,a['A'],average='macro'),yesC=(a['C']=='yes').mean(),yesA=(a['A']=='yes').mean())
    for nm,F in (('flag17',H),('undefined11',ND),('judge13',EV),('numbers4',EXT),('align2',[f for f in SIX if f not in EXT]),('disc3',D3)):
        T=M(G,F); X={r:M(S[r],F) for r in 'AC'}; row[nm+'_C'],row[nm+'_A']=f1vec(T,X['C']),f1vec(T,X['A']); assert abs(row[nm+'_A']-mf(T,X['A']))<1e-9
        if nm in('undefined11','flag17','judge13'): q=np.percentile([f1vec(T[k],X['A'][k])-f1vec(T[k],X['C'][k]) for k in B],[2.5,97.5]); row[nm+'_lo'],row[nm+'_hi']=q
    out.append(row)
    for f in ALL:
        t=M(G,[f]); pf.append(dict(model=m,flag=f,gold=int(t.sum()),n_C=int(M(S['C'],[f]).sum()),n_A=int(M(S['A'],[f]).sum()),F1_C=f1vec(t,M(S['C'],[f])),F1_A=f1vec(t,M(S['A'],[f]))))
o=pd.DataFrame(out); q=pd.DataFrame(pf); o.round(4).to_csv(RESULTS+'5_effect_of_definitions_A_vs_C.csv',index=False); q.round(4).to_csv(RESULTS+'6_effect_of_definitions_per_flag.csv',index=False)
pd.set_option('display.width',250,'display.max_columns',60); print(o.round(3).T.to_string()); q['d']=q.F1_A-q.F1_C; print(q.pivot(index='flag',columns='model',values='d').round(2).join(q.groupby('flag')[['gold','F1_C','F1_A']].mean().round(2)).assign(defined_in_C=lambda x:x.index.isin(SIX)).sort_values('gold',ascending=False).to_string())
