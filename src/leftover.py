"""Is any signal left after the stack? Two tests on the stack's out-of-fold residuals.
1. Score test: do residuals drift inside any value, or any pair of binned columns?
2. LightGBM started from the stack's own prediction: can it still raise held-out AUC?
Control: the same tests on our per-value GLM, which is known to miss interactions, must find something."""
import itertools, sys
import numpy as np, pandas as pd, lightgbm as lgb
import common as C, features as F
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
Xtr, y, Xte, _, _ = C.load(); f = C.folds(y)
num = F.numeric(pd.concat([Xtr, Xte], ignore_index=True)).iloc[:len(y)].reset_index(drop=True)
num["income_mod10"] = Xtr.monthly_income % 10; num["income_mod100"] = Xtr.monthly_income % 100
for c in Xtr:
    if Xtr[c].dtype.kind == "f": num[c + "_dec"] = (Xtr[c]*10).round() % 10
def bins(s, q=12):
    return pd.factorize(s)[0] if s.nunique() <= q else pd.qcut(s, q, labels=False, duplicates="drop").to_numpy()
B = {c: bins(num[c]) for c in Xtr}
exact = {c: pd.factorize(Xtr[c])[0] for c in Xtr}
def z(code, r, v):
    n = np.bincount(code); ok = n >= 30; s = np.bincount(code, r)[ok]; w = np.bincount(code, v)[ok]
    k = ok.sum(); return ((s*s/w).sum() - k)/np.sqrt(2*k)
def cal(p):
    p = p.astype(float); m = LogisticRegression(C=1e6).fit(p[:, None], y); return m.decision_function(p[:, None])
def look(tag, p):
    lo = cal(p); q = expit(lo); r, v = y - q, q*(1 - q)
    one = pd.Series({c: z(exact[c], r, v) for c in exact}).sort_values(ascending=False)
    two = pd.Series({f"{a} x {b}": z(pd.factorize(B[a].astype(int)*100 + B[b])[0], r, v) for a, b in itertools.combinations(B, 2)}).sort_values(ascending=False)
    print(f"\n== {tag}: AUC {C.roc_auc_score(y, lo):.6f}\nsingle columns, top z:", one.head(4).round(1).to_dict(), f"\npairs ({len(two)}), top z:", two.head(6).round(1).to_dict(),
          f"\npairs: mean z {two.mean():.2f}, sd {two.std():.2f} (pure noise is about 0 and 1); chance maximum about {norm.isf(1/len(two)):.1f}", flush=True)
    o = np.zeros(len(y)); rounds = [100, 300, 600]; out = {n: o.copy() for n in rounds}
    for k in range(C.K):
        t, h = f != k, f == k
        d = lgb.Dataset(num[t], y[t], init_score=lo[t])
        m = lgb.train(dict(objective="binary", learning_rate=.02, num_leaves=15, min_data_in_leaf=800, feature_fraction=.4, bagging_fraction=.7, bagging_freq=1, lambda_l2=50, num_threads=3, verbose=-1, seed=k), d, rounds[-1])
        for n in rounds: out[n][h] = lo[h] + m.predict(num[h], raw_score=True, num_iteration=n)
    print("boosted from it:", {n: f"{C.roc_auc_score(y, a) - C.roc_auc_score(y, lo):+.6f}" for n, a in out.items()}, flush=True)
look("control: own GLM", np.load(C.OOF / "own_glm_oof.npy"))
look("safe stack", np.load(C.OOF / "stack_safe_oof.npy"))
