"""A better prior for the stack weights?   python src/weights.py
Shuffled extra members cost the 5-fold blend 0.000035, so part of the blend's score is lost to noise in its weights.
Compared with plain ridge, each with its strengths chosen by 3-fold cross-validation inside the training rows only:
  eig   penalty grows for directions in which the members hardly differ (lambda x variance^-a)
  fam   members are grouped by similarity (no labels used); weights shrink towards their group's mean weight,
        and the groups towards the overall mean, with separate strengths
Rule, fixed before any result: a prior replaces ridge if nested CV is higher on all three splits for a blend and the
average gain is above 2 paired DeLong standard errors."""
import sys, time
import numpy as np
from scipy.special import expit
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import common as C, stack as S, stack3 as Q
y, auc = Q.y, C.roc_auc_score


def quad(X, yy, lam=300., it=6):
    """one ridge fit, then its curvature: enough to solve for any other quadratic penalty at once"""
    w = S.newton(X, yy, [lam], it)[lam]; Xb = np.hstack([X, np.ones((len(X), 1), X.dtype)]); q = expit(Xb @ w.astype(X.dtype)).astype(np.float64); s = np.maximum(q*(1 - q), 1e-6)
    H = Xb*np.sqrt(s)[:, None].astype(X.dtype); H = (H.T @ H).astype(np.float64); return H, H @ w - (Xb.T @ (q - yy).astype(X.dtype)).astype(np.float64)


def solve(q, R): return np.linalg.solve(q[0] + R + 1e-3*np.eye(len(R)), q[1])


def penalties(X):
    p = X.shape[1] - 1; D = X[::5, 1:].astype(np.float64); ev, U = np.linalg.eigh(np.cov(D, rowvar=False)); ev = np.maximum(ev, ev.max()*1e-7); out = {}
    def full(P): R = np.zeros((p + 2, p + 2)); R[1:-1, 1:-1] = P; return R
    for l in (30., 100., 300., 1000., 3000.): out["ridge", l] = full(l*np.eye(p))
    for a in (.25, .5, 1.):
        g = (ev/np.median(ev))**-a
        for l in (10., 30., 100., 300., 1000.): out["eig", a, l] = full((U*(l*g)) @ U.T)
    R = np.corrcoef(D, rowvar=False); Z = linkage(squareform(np.clip(1 - R, 0, 2), checks=False), "average")
    for n in (12, 40):
        g = fcluster(Z, n, "maxclust") - 1; M = (g[:, None] == g[None])/np.bincount(g)[g][:, None]
        for b in (10., 100., 300.):
            for w in (300., 1000., 5000.):
                if w > b: out["fam", n, b, w] = full(b*M + w*(np.eye(p) - M))
    return out


def nested(X, pen, seed):
    f = C.folds(y, seed); O = {k: np.empty(len(y)) for k in ("ridge", "eig", "fam", "any")}; picks = []
    for k in range(C.K):
        tr = np.flatnonzero(f != k); inn = C.folds(y[tr], seed + 1, 3); sc = {p: 0. for p in pen}
        for i in range(3):
            a, b = tr[inn != i], tr[inn == i]; q = quad(X[a], y[a])
            for p in pen: w = solve(q, pen[p]); sc[p] += auc(y[b], X[b] @ w[:-1].astype(np.float32))/3
        q = quad(X[tr], y[tr]); c = []
        for kind in O:
            best = max((p for p in pen if kind in ("any", p[0])), key=sc.get); w = solve(q, pen[best]); O[kind][f == k] = X[f == k] @ w[:-1] + w[-1]; c.append(best)
        picks.append(c)
    return O, picks


if __name__ == "__main__":
    A, five, ten = Q.A, Q.five, Q.ten; oa = Q.oa; t = time.time()
    for name, M in (("ten", A[:, ten]), ("new5", np.hstack([oa, A[:, five]]))):
        X = S.basis(M.astype(np.float32), M[:2].astype(np.float32))[0]; pen = penalties(X); r = [nested(X, pen, s) for s in Q.SEEDS]; R = {k: np.stack([q[0][k] for q in r], 1) for k in r[0][0]}
        print(f"\n{name}: {M.shape[1]} members, {len(pen)} penalties, {time.time() - t:.0f}s | first fold picks {r[0][1][0]} | second {r[0][1][1]}")
        for k in R: print(f"  {k:6s} nested CV {np.mean([auc(y, R[k][:, i]) for i in range(3)]):.6f}")
        for k in ("eig", "fam", "any"): Q.verdict(R[k], R["ridge"], f"{name} {k}", "ridge")
        np.savez(C.OOF / f"s3/weights_{name}.npz", **R)
