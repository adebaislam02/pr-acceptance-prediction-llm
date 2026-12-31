#!/usr/bin/env python3
"""Train/evaluate feature-based baselines under 10-fold CV, two regimes."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "baselines") + os.sep

import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:
    from sklearn.ensemble import GradientBoostingClassifier
    HAVE_XGB = False

COMMENT_FEATS = ["n_pr_comments", "n_review_comments", "comments_len"]
SEED = 42

def boot_ci(y, p, n=2000, seed=42):
    rng = np.random.default_rng(seed); y=np.asarray(y); p=np.asarray(p); N=len(y)
    idx = rng.integers(0, N, size=(n, N))
    accs = (y[idx] == p[idx]).mean(axis=1)
    return np.percentile(accs, [2.5, 97.5])

def models():
    m = {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "LogReg": Pipeline([("imp",SimpleImputer(strategy="median")),
                            ("sc",StandardScaler()),
                            ("clf",LogisticRegression(max_iter=3000))]),
        "RandomForest": Pipeline([("imp",SimpleImputer(strategy="median")),
                            ("clf",RandomForestClassifier(n_estimators=500, random_state=SEED))]),
    }
    if HAVE_XGB:
        m["XGBoost"] = Pipeline([("imp",SimpleImputer(strategy="median")),
                            ("clf",XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                                                 subsample=0.9, colsample_bytree=0.9,
                                                 eval_metric="logloss", random_state=SEED))])
    else:
        m["GradBoost"] = Pipeline([("imp",SimpleImputer(strategy="median")),
                            ("clf",GradientBoostingClassifier(random_state=SEED))])
    return m

def evaluate(X, y, name):
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    rows = []
    for mname, mdl in models().items():
        pred = cross_val_predict(mdl, X, y, cv=cv, method="predict")
        acc = (pred == y).mean(); lo, hi = boot_ci(y, pred)
        # per class: yes=merged(1), no=unmerged(0)
        p,r,f,_ = precision_recall_fscore_support(y, pred, labels=[1,0], zero_division=0)
        macro_f1 = f.mean()
        try:
            if mname == "Majority": auc = float("nan")
            else:
                proba = cross_val_predict(mdl, X, y, cv=cv, method="predict_proba")[:,1]
                auc = roc_auc_score(y, proba)
        except Exception:
            auc = float("nan")
        rows.append(dict(regime=name, model=mname, acc=round(acc,3),
                         ci=f"[{lo:.2f},{hi:.2f}]",
                         P_yes=round(p[0],2), R_yes=round(r[0],2), F1_yes=round(f[0],2),
                         P_no=round(p[1],2), R_no=round(r[1],2), F1_no=round(f[1],2),
                         macroF1=round(macro_f1,3), AUC=round(auc,3) if auc==auc else "-"))
    return rows

if __name__ == "__main__":
    df = pd.read_csv(BASE + "baseline_features.csv")
    y = df["y"].astype(int).values
    feats_all = [c for c in df.columns if c != "y"]
    feats_leakfree = [c for c in feats_all if c not in COMMENT_FEATS]

    print(f"XGBoost available: {HAVE_XGB}   N={len(y)}  merged={y.sum()} unmerged={(~y.astype(bool)).sum()}\n")
    allrows = []
    allrows += evaluate(df[feats_leakfree].values, y, "leak-free (creation-time)")
    allrows += evaluate(df[feats_all].values, y, "full (+comment features)")
    res = pd.DataFrame(allrows)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(res.to_string(index=False))
    res.to_csv(BASE + "baseline_results_rerun.csv", index=False)

    # feature importance (RandomForest, leak-free)
    from sklearn.ensemble import RandomForestClassifier as RF
    from sklearn.impute import SimpleImputer as SI
    Xlf = SI(strategy="median").fit_transform(df[feats_leakfree].values)
    rf = RF(n_estimators=500, random_state=SEED).fit(Xlf, y)
    imp = sorted(zip(feats_leakfree, rf.feature_importances_), key=lambda x:-x[1])
    print("\nTop creation-time features (RF importance):")
    for f,i in imp[:10]: print(f"  {f:28s} {i:.3f}")
    print("\nsaved -> baseline_results_rerun.csv")
