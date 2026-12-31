# ============================================================================
# E-PRedictor DEEP-FEATURE variant of the feature baseline  (run on Colab, GPU)
# ----------------------------------------------------------------------------
# What it does:
#   RoBERTa(description) + CodeBERT(diff) -> embeddings -> PCA-30 (echoes
#   E-PRedictor's 30-dim deep vector) -> add to the manual features -> XGBoost,
#   under the SAME 10-fold CV + metrics as baseline_eval.py so the row drops
#   straight into your results table.
#
# BEFORE RUNNING (Colab): Runtime -> Change runtime type -> GPU (T4 is fine).
# Then upload these two files to the session (file pane, left):
#     FINAL_DATASET_FIXED.csv
#     baseline_features.csv
# Paste this whole script into one cell and run. Takes ~5-15 min.
# ============================================================================
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers", "torch", "xgboost", "scikit-learn", "pandas", "numpy"])

import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from xgboost import XGBClassifier

SEED = 42
DATA = "FINAL_DATASET_FIXED.csv"
FEATS = "baseline_features.csv"
COMMENT_FEATS = ["n_pr_comments", "n_review_comments", "comments_len"]  # dropped: leak-free
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)

# ---- load (both files are the same 300 rows, same order) --------------------
d  = pd.read_csv(DATA)
d  = d[d["pr_diff"].notna() & (d["pr_diff"].astype(str).str.strip() != "")].reset_index(drop=True)
fx = pd.read_csv(FEATS)
assert len(d) == len(fx), f"row mismatch {len(d)} vs {len(fx)} - re-export both from the same dataset"
y = fx["y"].astype(int).values
manual_cols = [c for c in fx.columns if c not in (["y"] + COMMENT_FEATS)]
Xman = fx[manual_cols].values.astype(float)
print("manual (leak-free) features:", len(manual_cols), " N:", len(y), " merged:", y.sum())

# ---- embed text ------------------------------------------------------------
@torch.no_grad()
def embed(texts, model_name, max_len=256, bs=16):
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        batch = [str(t) if isinstance(t, str) and t.strip() else " " for t in texts[i:i+bs]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        h = mdl(**enc).last_hidden_state           # (B, T, 768)
        mask = enc["attention_mask"].unsqueeze(-1) # mean-pool over real tokens
        vec = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(vec.cpu().numpy())
        print(f"  {model_name}: {min(i+bs,len(texts))}/{len(texts)}", end="\r")
    print()
    return np.vstack(out)

print("embedding descriptions with RoBERTa ...")
desc_emb = embed(d["body"].tolist(), "roberta-base", max_len=256)
print("embedding diffs with CodeBERT ...")
diff_emb = embed(d["pr_diff"].tolist(), "microsoft/codebert-base", max_len=256)
emb = np.hstack([desc_emb, diff_emb])            # (300, 1536)
print("embeddings:", emb.shape)

# ---- evaluation helpers (identical to baseline_eval.py) --------------------
def boot_ci(yt, yp, n=2000, seed=42):
    rng = np.random.default_rng(seed); yt=np.asarray(yt); yp=np.asarray(yp); N=len(yt)
    idx = rng.integers(0, N, size=(n, N)); accs = (yt[idx]==yp[idx]).mean(1)
    return np.percentile(accs, [2.5, 97.5])

def run(X, label, has_emb):
    k = Xman.shape[1]
    if has_emb:
        pre = ColumnTransformer([
            ("man", SimpleImputer(strategy="median"), list(range(k))),
            ("emb", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=30, random_state=SEED))]),
                    list(range(k, X.shape[1]))),
        ])
    else:
        pre = ColumnTransformer([("man", SimpleImputer(strategy="median"), list(range(k)))])
    pipe = Pipeline([("pre", pre),
                     ("clf", XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                                           subsample=0.9, colsample_bytree=0.9,
                                           eval_metric="logloss", random_state=SEED))])
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    pred  = cross_val_predict(pipe, X, y, cv=cv, method="predict")
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    acc = (pred == y).mean(); lo, hi = boot_ci(y, pred)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1, 0], zero_division=0)
    print(f"{label:34s} acc={acc:.3f} [{lo:.2f},{hi:.2f}]  "
          f"F1_yes={f[0]:.2f} F1_no={f[1]:.2f} macroF1={f.mean():.3f} AUC={roc_auc_score(y,proba):.3f}")

print("\n=== leak-free, 10-fold CV (compare to baseline_results.csv) ===")
run(Xman, "XGBoost  manual only", has_emb=False)                 # sanity: should ~match your 0.633
run(np.hstack([Xman, emb]), "XGBoost  manual + deep (RoBERTa+CodeBERT)", has_emb=True)
print("\nDone. Paste these two lines back to Claude.")
