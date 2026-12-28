"""Blends that never mix data splits (28 Dec).   python src/stack3.py
  old_mix   the members of safe.csv as they are: 5-fold and 10-fold models in one stack
  old5      only its 5-fold members: the honest baseline
  new5      every clean 5-fold member, old and new
  new5_shuf old5 plus the new members with their rows shuffled inside each fold (control: must not gain)
  ten       the 10-fold members alone
  new_mix   everything in one stack (shown only to measure how much mixing inflates the score)
  pair      new5 and ten, combined by a two-input logistic regression, itself nested
Rule, fixed before any result. new5 replaces old5 if its nested CV is higher on all three stacking splits and the
average gain is above 2 paired DeLong standard errors, and above the control's. pair replaces new5 by the same rule.
Shrink = spread on test over spread on train of what a stack adds to the plain average of its members. A gain built on
quirks of the folds disappears on test, so a stack that shrinks more than the others is suspect."""
import json, sys, time
import numpy as np, pandas as pd
import common as C, stack as S, train as T
from check_new import gain
import scipy.sparse as sp
SEEDS = (42, 43, 44); auc = C.roc_auc_score
_, y, _, _, ids = C.load(); f = C.folds(y); t0 = time.time(); (C.OOF / "s3").mkdir(exist_ok=True)
I = pd.read_csv(C.REP / "banks3_members.csv"); I = I[I.kept].reset_index(drop=True); A = np.load(C.OOF / "bank3_oof.npy", mmap_mode="r"); B = np.load(C.OOF / "bank3_test.npy", mmap_mode="r"); assert len(I) == A.shape[1]
OWN = ["glm", "lgb", "nn", "gentfbig", "gentfbig2"]; oa = np.stack([np.load(C.OOF / f"own_{n}_oof.npy") for n in OWN], 1); ob = np.stack([np.load(C.OOF / f"own_{n}_test.npy") for n in OWN], 1)
ama = I.member.str.contains("amanatar").to_numpy(); five, ten = (I.split == "5fold").to_numpy() & ~ama, (I.split == "10fold").to_numpy() & ~ama


def old_mask():
    """which merged members are (copies of) members of safe.csv"""
    n0 = json.loads((C.OOF / "bank_names.json").read_text()); A0 = np.load(C.OOF / "bank_oof.npy", mmap_mode="r"); k = [j for j, n in enumerate(n0) if not n.startswith("amanatar:")]
    z = lambda M: (lambda q: (q - q.mean(0))/q.std(0))(np.array(M[::7], np.float64)); R = z(A).T @ z(A0[:, k])/len(A[::7]); return (R > .9999).any(1)


def run(name, X, Xt, extra=None):
    p = C.OOF / "s3" / f"{name}.npz"
    if not p.exists():
        X, Xt = S.basis(X.astype(np.float32), Xt.astype(np.float32))
        if extra is not None: e, et = extra; m_, s_ = e.mean(0), e.std(0); X, Xt = np.hstack([X, (e - m_)/s_]).astype(np.float32), np.hstack([Xt, (et - m_)/s_]).astype(np.float32)
        r = [S.nested(X, y, s) for s in SEEDS]; lam = float(np.exp(np.mean([np.log(q[1]) for q in r]))); w = S.newton(X, y, [lam])[lam]
        np.savez(p, oof=np.stack([q[0] for q in r], 1), test=Xt @ w[:-1] + w[-1], shrink=(Xt[:, 1:] @ w[1:-1]).std()/(X[:, 1:] @ w[1:-1]).std(), lam=lam, m=X.shape[1])
    z = np.load(p); print(f"{name:10s} {int(z['m']) - 1:4d} members | nested CV {np.mean([auc(y, z['oof'][:, i]) for i in range(3)]):.6f} ({' '.join(f'{auc(y, z['oof'][:, i]):.6f}' for i in range(3))}) | penalty {float(z['lam']):.0f} | shrink {float(z['shrink']):.3f} | {time.time() - t0:.0f}s", flush=True); return z


def verdict(a, b, na, nb):
    g = [gain(y, a[:, i], b[:, i]) for i in range(3)]; G, E = np.mean([q[0] for q in g]), np.mean([q[1] for q in g])
    print(f"   {na} against {nb}: {G:+.6f} (se {E:.6f}, {G/E:+.1f}) | splits {' '.join(f'{q[0]:+.6f}' for q in g)} | {'up on all, above 2 se' if min(q[0] for q in g) > 0 and G > 2*E else 'no real gain'}", flush=True); return G


if __name__ == "__main__":
    old = old_mask(); print(f"5-fold {five.sum()} (old {(five & old).sum()}), 10-fold {ten.sum()} (old {(ten & old).sum()}), set aside: amanatar {ama.sum()}, other split {(~five & ~ten & ~ama).sum()}", flush=True)
    H = lambda m, own=5: (np.hstack([oa[:, :own], A[:, m]]), np.hstack([ob[:, :own], B[:, m]]))
    r = {}; r["old5"] = run("old5", *H(five & old, 3)); r["new5"] = run("new5", *H(five)); G1 = verdict(r["new5"]["oof"], r["old5"]["oof"], "new5", "old5")
    r["ten"] = run("ten", A[:, ten], B[:, ten])
    a, b = r["new5"], r["ten"]; P = np.empty_like(a["oof"]); W = []
    for i, s in enumerate(SEEDS):
        g = C.folds(y, s); X = np.stack([a["oof"][:, i], b["oof"][:, i]], 1)
        for k in range(C.K): w = T.fit_glm(sp.csr_matrix(X[g != k]), y[g != k], 1.); P[g == k, i] = X[g == k] @ w[1:] + w[0]; W.append(w[1:])
    w = np.mean(W, 0); print(f"pair: weights new5 {w[0]:.2f}, ten {w[1]:.2f} | nested CV {np.mean([auc(y, P[:, i]) for i in range(3)]):.6f}"); verdict(P, a["oof"], "pair", "new5")
    np.savez(C.OOF / "s3/pair.npz", oof=P, test=a["test"]*w[0] + b["test"]*w[1])
    r["old_mix"] = run("old_mix", *H((five | ten) & old, 3)); verdict(r["old_mix"]["oof"], r["old5"]["oof"], "old_mix", "old5")
    r["new_mix"] = run("new_mix", *H(five | ten)); verdict(r["new_mix"]["oof"], P, "new_mix", "pair")
    rng = np.random.default_rng(0); Xo, Xto = H(five & old, 3); N = np.array(A[:, five & ~old]); 
    for k in range(C.K): i = np.flatnonzero(f == k); N[i] = N[rng.permutation(i)]
    # shuffled columns stay out of the mean member, which is not penalised
    c = run("new5_shuf", Xo, Xto, (N, np.array(B[:, five & ~old]))); G0 = verdict(c["oof"], r["old5"]["oof"], "shuffled control", "old5"); print("new5 beats its control:", G1 > max(G0, 0))
