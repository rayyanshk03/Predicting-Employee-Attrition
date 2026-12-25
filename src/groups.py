"""Which author's files drive the batch-2 gain, and does the group behave the same on test?
Leak check: a member that peeked at labels has an unusual OOF contribution that is missing on test,
so compare the spread of each group's contribution to the stack on OOF rows and on test rows."""
import json
import numpy as np
import common as C, stack as S
_, y, _, _, _ = C.load(); A = np.load(C.OOF / "bank_oof.npy"); T = np.load(C.OOF / "bank_test.npy"); names = json.loads((C.OOF / "bank_names.json").read_text())
auc = np.array([C.roc_auc_score(y[::3], A[::3, j]) for j in range(len(names))]); ok = auc > .80
g = np.array([n.split(":")[0] for n in names]); X, Xt = S.basis(A[:, ok], T[:, ok]); g = g[ok]
full = np.mean([C.roc_auc_score(y, S.nested(X, y, s)[0]) for s in (42, 43)]); w = S.newton(X, y, [160.])[160.][1:-1]
print(f"full {full:.6f}")
for t in dict.fromkeys(g):
    m = g == t; keep = np.r_[True, ~m]; r = np.mean([C.roc_auc_score(y, S.nested(X[:, keep], y, s)[0]) for s in (42, 43)])
    a, b = (X[:, 1:][:, m] @ w[m]), (Xt[:, 1:][:, m] @ w[m])
    print(f"{t:22s} n={m.sum():3d} loss if removed {1e5*(full - r):6.1f}e-5 | contribution sd OOF {a.std():.4f} test {b.std():.4f} ratio {b.std()/a.std():.3f} mean gap {(b.mean()-a.mean())/a.std():+.3f}", flush=True)
