"""Does the public-leaderboard trick help the private score, in any strength?   python src/lbtrick.py [splits]
Method by Omralinov Tamerlan (NARWHAL); first replay by Vedant Singhal, whose fit_public is rewritten here in numpy.
Pretend test sets are drawn from train rows (20% public, 80% private). Base = our clean.csv blend, out of fold. Pretend
submissions = our members and random blends of 2 to 5 of them, each with a public AUC rounded to five decimals.
Versions: the full move times a dose, and solves in which the scores are trusted less (noise multiplied).
Rule, fixed before any result: a version is worth using if private AUC rises on every split and by at least 0.00003 on
average (what clean.csv gains over safe.csv). Nothing is submitted from here."""
import sys, time
import numpy as np, pandas as pd
from scipy.special import expit
import common as C, stack3 as Q
y = np.asarray(Q.y).astype(np.float64); N, NT, SH, K = len(y), 299867, .2, 800; t0 = time.time()
DOSES, TRUST = (.05, .1, .15, .25, .5, 1.), (1., 30., 1000.)


def auc(s, t):
    r = np.empty(len(s)); r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1); n1 = t.sum(); return (r[t > .5].sum() - n1*(n1 + 1)/2)/(n1*(len(t) - n1))


def exp_auc(s, p):
    """AUC to expect if each row leaves with chance p"""
    o = np.argsort(s, kind="stable"); a = p[o]; b = 1 - a; return a @ (np.cumsum(b) - b/2)/(a.sum()*b.sum())


def fit_public(prior, Z, sc, trust, share=.05):
    p = expit(prior); n1, n0 = SH*p.sum(), SH*(1 - p).sum(); k, n = Z.shape; U1, U0, ex = np.empty((k, n), np.float32), np.empty((k, n), np.float32), np.empty(k)
    for i in range(k):
        o = np.argsort(Z[i], kind="stable"); a = p[o]; c0, c1 = np.cumsum(1 - a), np.cumsum(a); lo = (c0 - (1 - a)/2)/c0[-1]; hi = 1 - (c1 - a/2)/c1[-1]; m = a @ lo/c1[-1]; ex[i] = m; U1[i, o] = (lo - m)/n1*1e5; U0[i, o] = (hi - m)/n0*1e5
    cov = np.zeros((k, k))
    for i in range(0, n, 20000):
        q = p[i:i + 20000]; u, v = U1[:, i:i + 20000].astype(np.float64), U0[:, i:i + 20000].astype(np.float64); m = u*q + v*(1 - q); cov += (u*(SH*q)) @ u.T + (v*(SH*(1 - q))) @ v.T - SH*SH*(m @ m.T)
    noise = .01 + 1/12 + (share*(sc.max() - sc)*1e5)**2; out = {}
    for t in trust:
        a = np.linalg.solve(cov + np.diag(noise*t), (sc - ex)*1e5).astype(np.float32); au, av = a @ U1, a @ U0; am = au*p + av*(1 - p); out[t] = np.log(p*np.maximum(1 + au - SH*am, 1e-3)) - np.log((1 - p)*np.maximum(1 + av - SH*am, 1e-3))
    return out


if __name__ == "__main__":
    z = np.load(C.OOF / "s3/pair.npz")["oof"].mean(1).astype(np.float64); A = np.hstack([Q.oa, Q.A[:, Q.five], Q.A[:, Q.ten]]).astype(np.float32); A = (A - A.mean(0))/A.std(0); print(f"{A.shape[1]} members, base out-of-fold AUC {auc(z, y):.6f}", flush=True); R = []
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
        rng = np.random.default_rng(s); ix = rng.permutation(N)[:NT]; t = y[ix]; prior = z[ix]; h = int(SH*NT); pu, pr = slice(0, h), slice(h, NT); Z = A[ix].T; W = np.zeros((K - len(Z), len(Z)), np.float32)
        for w in W: c = rng.choice(len(Z), rng.integers(2, 6), replace=False); w[c] = rng.dirichlet(np.ones(len(c)))
        Z = np.vstack([Z, W @ Z]); sc = np.array([round(auc(v[pu], t[pu]), 5) for v in Z]); b = auc(prior[pu], t[pu]), auc(prior[pr], t[pr]); pp = expit(prior); eb = exp_auc(prior, pp)
        for tr, post in fit_public(prior, Z, sc, TRUST).items():
            for d in DOSES: v = prior + d*(post - prior); R.append((s, tr, d, auc(v[pu], t[pu]) - b[0], auc(v[pr], t[pr]) - b[1], exp_auc(v, pp) - eb))
        x = {(r[1], r[2]): r for r in R if r[0] == s}; print(f"split {s}: honest public {b[0]:.5f} private {b[1]:.5f} | full trick public {x[1., 1.][3]:+.5f} private {x[1., 1.][4]:+.5f} | dose 0.1 public {x[1., .1][3]:+.5f} private {x[1., .1][4]:+.6f} ({time.time() - t0:.0f}s)", flush=True)
    d = pd.DataFrame(R, columns=["split", "trust", "dose", "public", "private", "expected_private"]); g = d.groupby(["trust", "dose"]); T = g[["public", "private", "expected_private"]].mean(); T["private_se"] = g.private.std()/np.sqrt(d.split.nunique()); T["private_up_in"] = g.private.apply(lambda v: (v > 0).sum()); T["worth_using"] = (T.private_up_in == d.split.nunique()) & (T.private >= 3e-5)
    print(T.round(6).to_string()); d.to_csv("reports/lbtrick_splits.csv", index=False)
