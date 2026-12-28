"""Does the pretrained transformer improve clean.csv?   python src/pretf_check.py <folder of the Kaggle run> [seeds]
Written on 28 Dec while the run was still queued. Fixed before any result:
  * exactly two new members, whatever each seed scores: the seed average of stage 1 and the seed average of stage 2
  * they join the 5-fold group (new5), which is then averaged with the 10-fold group as in clean.csv
  * PASS only if the final average beats clean.csv on all three stacking splits, by more than 2 paired DeLong standard
    errors and by at least 0.00003, and by more than the same two members with their rows shuffled inside each fold
Only a PASS writes submissions/pre.csv. Nothing here looks at the leaderboard."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
import common as C, stack3 as Q, train as T0
d = Path(sys.argv[1]); seeds = sys.argv[2:] or ["1", "2"]; _, y, _, _, tid = C.load(); f = C.folds(y); auc = C.roc_auc_score


def read(name):
    o, t = np.full(len(y), np.nan), []
    for k in range(C.K):
        z = np.load(d/f"{name}_pred_{k}.npz"); assert np.array_equal(z["idx"], np.flatnonzero(f == k)) and np.array_equal(z["test_id"], tid), "rows do not match"
        o[z["idx"]] = z["va"]; t.append(z["te"].astype(np.float64))
    assert np.isfinite(o).all(); return o, np.mean(t, 0)


def pair(a, b):
    P = np.empty_like(a["oof"]); W = []
    for i, s in enumerate(Q.SEEDS):
        g = C.folds(y, s); V = np.stack([a["oof"][:, i], b["oof"][:, i]], 1)
        for k in range(C.K): w = T0.fit_glm(sp.csr_matrix(V[g != k]), y[g != k], 1.); P[g == k, i] = V[g == k] @ w[1:] + w[0]; W.append(w[1:])
    w = np.mean(W, 0); return P, a["test"]*w[0] + b["test"]*w[1]


if __name__ == "__main__":
    O, T = [], []
    for st in ("pretf", "pretfs"):
        r = [read(f"{st}{s}") for s in seeds]
        for s, (o, _) in zip(seeds, r): C.report(f"{st} seed {s}", y, o, f)
        o, t = np.mean([q[0] for q in r], 0), np.mean([q[1] for q in r], 0); C.report(f"{st} average", y, o, f); print(f"   test against held-out: mean shift {(t.mean() - o.mean())/o.std():+.4f}, spread {t.std()/o.std():.4f}"); O.append(o); T.append(t)
    O, T = np.stack(O, 1).astype(np.float32), np.stack(T, 1).astype(np.float32); tag = "".join(seeds)
    A, B = np.hstack([Q.oa, Q.A[:, Q.five]]), np.hstack([Q.ob, Q.B[:, Q.five]]); new5, ten = Q.run("new5", None, None), Q.run("ten", None, None); P0 = np.load(C.OOF/"s3/pair.npz")["oof"]
    rng = np.random.default_rng(0); S = O.copy()
    for k in range(C.K): i = np.flatnonzero(f == k); S[i] = O[rng.permutation(i)]
    r = Q.run(f"new5_pre{tag}", np.hstack([A, O]), np.hstack([B, T])); Q.verdict(r["oof"], new5["oof"], "5-fold group with the two members", "without")
    c = Q.run(f"new5_pre{tag}_shuf", np.hstack([A, S]), np.hstack([B, T])); P, Pt = pair(r, ten); G0 = Q.verdict(pair(c, ten)[0], P0, "shuffled control", "clean.csv")
    print(f"final average {np.mean([auc(y, P[:, i]) for i in range(3)]):.6f}, clean.csv {np.mean([auc(y, P0[:, i]) for i in range(3)]):.6f}"); G = Q.verdict(P, P0, "clean.csv with the two members", "clean.csv")
    g = [Q.gain(y, P[:, i], P0[:, i]) for i in range(3)]; ok = [min(q[0] for q in g) > 0, G > 2*np.mean([q[1] for q in g]), G >= 3e-5, G > max(G0, 0)]
    print("up on all splits, above 2 standard errors, at least 0.00003, beats the control:", ok, "| RESULT:", "PASS" if all(ok) else "NO REAL GAIN")
    if all(ok): pd.DataFrame({"id": tid, C.TARGET: 1/(1 + np.exp(-Pt))}).to_csv(C.SUB/"pre.csv", index=False); print("wrote submissions/pre.csv")
