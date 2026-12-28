"""Do blend weights fitted on out-of-fold rows undervalue noisy models?   python src/testcov.py
On train rows a member's score comes from one fold's model; on test rows it is the mean of all the fold models, so its noise
is smaller there and the best weights differ. The fitted weights solve  H w = g  with H = curvature x spread of the members on train rows.
Correction: swap in the spread measured on the unlabelled target rows, which look exactly like test rows:
  H* = H - c (Cov_train - Cov_target),  c = mean curvature.   No target labels are used.
Clean trial: src/more_data.py left outer folds that no model saw. Members are averaged there as they are on test."""
import numpy as np
import common as C, train as T, more_data as M
from check_new import gain
from scipy.special import expit
y, auc = M.y, C.roc_auc_score


def fit(X, yy, l2=1.):
    w = T.fit_glm(__import__("scipy.sparse").sparse.csr_matrix(X), yy, l2); return w


def corrected(X, yy, Z, l2=1.):
    """X, yy: train rows. Z: target rows, no labels."""
    w = fit(X, yy, l2); b = np.r_[w[1:], w[0]]; Xb = np.c_[X, np.ones(len(X))]; q = expit(Xb @ b); s = q*(1 - q); H = (Xb*s[:, None]).T @ Xb; p = X.shape[1]
    g = H @ b - Xb.T @ (q - yy); D = np.zeros_like(H); D[:p, :p] = (np.cov(X, rowvar=False) - np.cov(Z, rowvar=False))*s.sum(); R = np.diag(np.r_[np.full(p, l2), 0]); v = np.linalg.solve(H - D + R, g); return w[1:], v[:p]


if __name__ == "__main__":
    for k in M.OUTER:
        D, g = M.inner_split(k); H = ~D; S = []
        for m in ("lgb", "nn"):
            r = M.today(m, k); s = np.empty(len(y))
            for i in range(C.K): s[g == i] = r[i][0][g == i]
            s[H] = np.mean([a[H] for a, _ in r], 0); S.append(s)
        X = np.stack(S, 1); w, v = corrected(X[D], y[D], X[H]); sh = lambda u: u[1]/u.sum()
        grid = np.linspace(0, 1, 21); tr = [auc(y[D], X[D] @ [1 - t, t]) for t in grid]; un = [auc(y[H], X[H] @ [1 - t, t]) for t in grid]; G, E = gain(y[H], X[H] @ v, X[H] @ w)
        print(f"fold {k}: network share fitted {sh(w):.2f}, corrected {sh(v):.2f} | best on train rows {grid[np.argmax(tr)]:.2f}, best on unseen rows {grid[np.argmax(un)]:.2f} | unseen AUC fitted {auc(y[H], X[H] @ w):.6f}, corrected {auc(y[H], X[H] @ v):.6f}, gain {G:+.6f} (se {E:.6f}), best possible {max(un):.6f}")
