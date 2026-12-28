"""The two-group average behind clean.csv, shared by the checks."""
import numpy as np, scipy.sparse as sp
import common as C, stack3 as Q, train as T0
_, y, _, _, _ = C.load()


def pair(a, b):
    P = np.empty_like(a["oof"]); W = []
    for i, s in enumerate(Q.SEEDS):
        g = C.folds(y, s); V = np.stack([a["oof"][:, i], b["oof"][:, i]], 1)
        for k in range(C.K): w = T0.fit_glm(sp.csr_matrix(V[g != k]), y[g != k], 1.); P[g == k, i] = V[g == k] @ w[1:] + w[0]; W.append(w[1:])
    w = np.mean(W, 0); return P, a["test"]*w[0] + b["test"]*w[1]
