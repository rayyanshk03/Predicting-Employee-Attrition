"""Sharper follow-up to check_new.py: put only two inputs in a logistic model, the safe stack and one model.
A useful model gets a weight clearly different from zero and lifts cross-fitted AUC. Exploratory, not the pass rule."""
import sys, json, numpy as np, common as C
from scipy.special import expit
from check_new import gain
_, y, _, _, _ = C.load(); s = np.load(C.OOF / "stack_safe_oof.npy").astype(float); st = lambda v: (v - v.mean())/v.std()
def fit(X, y):
    w = np.zeros(X.shape[1])
    for _ in range(15): p = expit(X @ w); H = (X*(p*(1-p))[:, None]).T @ X; w += np.linalg.solve(H, X.T @ (y - p))
    return w, np.sqrt(np.diag(np.linalg.inv(H)))
def test(tag, m):
    X = np.c_[np.ones(len(y)), st(s), st(m.astype(float))]; w, se = fit(X, y); f = C.folds(y, 77); o = np.empty(len(y))
    for k in range(C.K): o[f == k] = X[f == k] @ fit(X[f != k], y[f != k])[0]
    g, e = gain(y, o, s); print(f"{tag:34s} AUC {C.roc_auc_score(y, m):.5f} | weight {w[2]:+.3f} beside stack {w[1]:+.3f}, z {w[2]/se[2]:+.1f} | cross-fitted gain {g:+.6f} (se {e:.6f})", flush=True)
for n in sys.argv[1:]: test(n, np.load(C.OOF / f"own_{n}_oof.npy"))
rng = np.random.default_rng(1)                                       # control: a near copy of the stack that knows a tiny bit more
for d in (0., .001, .002): test(f"control: planted signal {d}", s + .06*rng.normal(size=len(y)) + d*y)
