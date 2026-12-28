"""What is the test-spread correction worth on the real blends?   python src/testcov_sim.py ten | new5 [plain | half]
The assumed truth is the plain fit (or the half-corrected one). A first run assumed the full psd correction as the truth and
"gained" 0.047, which is impossible: those weights are unstable, so that run only rewarded its own assumption.
With many members the correction has a cost too: the spread difference is itself measured with error. So before using it:
a simulation built from the real test predictions. Rows, noise and weights are copied from the real blend, the true chance
of leaving is known, and the expected AUC on fresh rows is computed without label luck. Versions of the correction:
  full      the whole difference in spread
  half      half of it
  inner     only among the members' differences from their mean, not against the mean itself (the noisiest part)
  psd       full, keeping only directions in which noise is really larger on train rows"""
import sys, time
import numpy as np
from scipy.special import expit
import stack as S, stack3 as Q
y = Q.y


def curv(X, w):
    Xb = np.hstack([X, np.ones((len(X), 1), X.dtype)]); q = expit(Xb @ w.astype(X.dtype)).astype(np.float64); s = q*(1 - q); H = Xb*np.sqrt(np.maximum(s, 1e-6))[:, None].astype(X.dtype); return (H.T @ H).astype(np.float64), q, s.sum(), Xb


def psd(D): e, U = np.linalg.eigh((D + D.T)/2); return (U*np.maximum(e, 0)) @ U.T


def cov(X): return np.cov(X, rowvar=False, dtype=np.float64)


def correct(X, yy, Z, lam, kinds=("full", "half", "inner", "psd"), w=None):
    """X, yy train rows; Z unlabelled target rows -> plain weights and corrected ones"""
    if w is None: w = S.newton(X, yy, [lam])[lam]
    H, q, c, Xb = curv(X, w); g = H @ w - (Xb.T @ (q - yy).astype(X.dtype)).astype(np.float64); p = X.shape[1]; D = cov(X) - cov(Z); R = np.full(p + 1, lam); R[0] = R[-1] = 0; out = {"plain": w}
    for k in kinds:
        E = D.copy()
        if k == "half": E = E/2
        if k == "inner": E[0] = 0; E[:, 0] = 0; E = psd(E)
        if k == "psd": E = psd(E)
        F = np.zeros((p + 1, p + 1)); F[:p, :p] = E*c; out[k] = np.linalg.solve(H - F + np.diag(R + 1e-3), g)
    return out


def exp_auc(score, p):
    """expected AUC when each row leaves with chance p"""
    o = np.argsort(score, kind="stable"); p = p[o]; n0 = np.cumsum(1 - p) - (1 - p)/2; return (p*n0).sum()/(p.sum()*(1 - p).sum())


if __name__ == "__main__":
    name = sys.argv[1]; TRUTH = sys.argv[2] if len(sys.argv) > 2 else "plain"; M = Q.ten if name == "ten" else Q.five; A, B = np.array(Q.A[:, M], np.float32), np.array(Q.B[:, M], np.float32)
    if name == "new5": A, B = np.hstack([Q.oa, A]).astype(np.float32), np.hstack([Q.ob, B]).astype(np.float32)
    X, Z = S.basis(A, B); lam = 3. if name == "ten" else 300.; t0 = time.time(); real = correct(X, y, Z, lam); np.savez(Q.C.OOF / f"s3/testcov_{name}.npz", **{k: v for k, v in real.items()}, te=np.stack([Z @ v[:-1] + v[-1] for v in real.values()], 1))
    D = cov(X) - cov(Z); r = lambda v: np.argsort(np.argsort(v)); base = r(Z @ real["plain"][:-1])
    print(f"{name}: {A.shape[1]} members, spread lost on test {np.trace(D)/np.trace(cov(X)):.3f} of the total; of the differences between members {np.trace(D[1:, 1:])/np.trace(cov(X)[1:, 1:]):.3f}")
    for k, v in real.items(): print(f"  {k:6s} rank correlation with plain on test {np.corrcoef(base, r(Z @ v[:-1]))[0, 1]:.6f}")
    e, U = np.linalg.eigh(psd(D)); root = (U*np.sqrt(np.maximum(e, 0))).astype(np.float32); G = {}
    for rep in range(6 if name == "ten" else 3):
        rng = np.random.default_rng(rep); h = rng.permutation(len(Z)); a, b = h[:len(h)//2], h[len(h)//2:]; truth = real[TRUTH]
        T = Z[rng.choice(a, len(X))]; p = expit(T @ truth[:-1] + truth[-1]); yy = (rng.random(len(p)) < p).astype(np.int8); N = T + rng.standard_normal(T.shape, np.float32) @ root.T
        zt = Z[b]; pt = expit(zt @ truth[:-1] + truth[-1]); w = correct(N, yy, zt, lam)
        for k, v in w.items(): G.setdefault(k, []).append(exp_auc(zt @ v[:-1], pt))
        G.setdefault("truth", []).append(exp_auc(pt, pt)); print(f"  run {rep}: " + " ".join(f"{k} {v[-1] - G['plain'][-1]:+.6f}" for k, v in G.items() if k != "plain"), f"({time.time() - t0:.0f}s)", flush=True)
    print("  mean gain over plain: " + " ".join(f"{k} {np.mean(np.array(v) - G['plain']):+.6f}" for k, v in G.items() if k != "plain"))
