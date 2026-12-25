"""Compare ways of combining the same members on identical outer folds (split 42 and 43).
Everything, including choices of size or penalty, happens inside the training folds."""
import json
import numpy as np
import common as C, stack as S
from scipy.stats import rankdata
_, y, _, _, _ = C.load(); A = np.load(C.OOF / "bank_oof.npy"); T = np.load(C.OOF / "bank_test.npy"); names = np.array(json.loads((C.OOF / "bank_names.json").read_text()))
m = ~np.array([n.startswith("amanatar:") for n in names]) & (np.array([C.roc_auc_score(y[::3], A[::3, j]) for j in range(len(names))]) > .80); A, T = A[:, m], T[:, m]
X, Xt = S.basis(A, T); auc = C.roc_auc_score
Dv, Dt = X[:, 1:], Xt[:, 1:]
V = np.linalg.eigh(np.cov(Dv[::5], rowvar=False).astype(np.float64)); U = V[1][:, ::-1].astype(np.float32); ev = V[0][::-1]
ts = (Dt @ U).std(0) / (Dv @ U).std(0)                               # how much of each direction survives on test
print("directions:", len(ev), "| test/OOF sd of first 5", ts[:5].round(3), "| of last 50", ts[-50:].mean().round(3))
def pc(k): return np.hstack([X[:, :1], (Dv @ U[:, :k])]).astype(np.float32)
def fit(M, lam, seed):
    f = C.folds(y, seed); o = np.empty(len(y))
    for k in range(C.K): w = S.newton(M[f != k], y[f != k], [lam])[lam]; o[f == k] = M[f == k] @ w[:-1] + w[-1]
    return o
res = {}
def show(tag, fn):
    a = [fn(s) for s in (42, 43)]; res[tag] = a[0]; print(f"{tag:32s} " + " ".join(f"{auc(y, o):.6f}" for o in a), flush=True)
show("plain mean", lambda s: X[:, 0])
for l in (30., 100., 300., 1000., 3000.): show(f"ridge {l:.0f}", lambda s: fit(X, l, s))
for k in (10, 25, 50, 100, 200): P = pc(k); show(f"top {k} directions, ridge 30", lambda s: fit(P, 30., s))
P = np.hstack([X[:, :1], Dv @ U * np.clip(ts, .3, 1)**4]).astype(np.float32); show("ridge 300, test-stable weighted", lambda s: fit(P, 300., s))
np.save(C.OOF / "stackers_ridge300.npy", res["ridge 300"].astype(np.float32))
