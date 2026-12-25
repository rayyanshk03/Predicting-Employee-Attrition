"""Does one new model of ours improve the safe stack?   python src/check_new.py gentf
Same rows, same splits, same penalty search, with and without the new member. The rule was fixed before the
transformer finished. PASS needs all three:
  1. nested CV goes up on every one of three stacking splits
  2. the average gain is more than twice its paired standard error (DeLong)
  3. the gain beats the same model with its rows shuffled inside each fold (a member that carries no information)"""
import json, sys
import numpy as np
import common as C, stack as S
from scipy.stats import rankdata


def parts(y, p):
    """DeLong components: each leaver's and each stayer's share of the AUC."""
    a, b = p[y == 1], p[y == 0]; r = rankdata(p); ra, rb = rankdata(a), rankdata(b)
    return (r[y == 1] - ra)/len(b), 1 - (r[y == 0] - rb)/len(a)


def gain(y, new, old):
    n1, n0 = parts(y, new); o1, o0 = parts(y, old); d1, d0 = n1 - o1, n0 - o0
    return d1.mean(), np.sqrt(d1.var()/len(d1) + d0.var()/len(d0))


if __name__ == "__main__":
    name = sys.argv[1]; _, y, _, _, _ = C.load(); f = C.folds(y); auc = C.roc_auc_score
    own = [n for n in ("glm", "lgb", "nn") if n != name]      # fixed baseline, the same members as safe.csv
    c, ct = np.load(C.OOF / f"own_{name}_oof.npy").astype(np.float32), np.load(C.OOF / f"own_{name}_test.npy")
    assert len(c) == len(y) and np.isfinite(c).all() and np.isfinite(ct).all(), "bad prediction file"
    A = np.load(C.OOF / "bank_oof.npy"); names = json.loads((C.OOF / "bank_names.json").read_text())
    a3 = np.array([auc(y[::3], A[::3, j]) for j in range(A.shape[1])])
    A = A[:, (a3 >= .80) & (a3 <= .8385) & ~np.array([n.startswith(S.SUSPECT) for n in names])]
    A = np.hstack([np.stack([np.load(C.OOF / f"own_{n}_oof.npy") for n in own], 1), A]).astype(np.float32)
    C.report(name, y, c, f)
    print(f"own models in the baseline: {own} | best member {max(auc(y[::3], A[::3, j]) for j in range(A.shape[1])):.5f} (one third of rows) | same rows, {name}: {auc(y[::3], c[::3]):.5f}")
    print(f"closest member, rank correlation: {max(np.corrcoef(rankdata(c[::7]), rankdata(A[::7, j]))[0, 1] for j in range(A.shape[1])):.5f} | test/OOF spread {ct.std()/c.std():.3f}", flush=True)
    rng = np.random.default_rng(0); sh = c.copy()
    for k in range(C.K): i = np.flatnonzero(f == k); sh[i] = c[rng.permutation(i)]
    X0, X1, X2 = (S.basis(M, M[:2])[0] for M in (A, np.hstack([A, c[:, None]]), np.hstack([A, sh[:, None]])))
    g, e, z = [], [], []
    for s in (42, 43, 44):
        o0, o1, o2 = (S.nested(X, y, s)[0] for X in (X0, X1, X2)); d, se = gain(y, o1, o0); g.append(d); e.append(se); z.append(gain(y, o2, o0)[0])
        print(f"split {s}: without {auc(y, o0):.6f} | with {auc(y, o1):.6f} | gain {d:+.6f} (standard error {se:.6f}) | shuffled control {z[-1]:+.6f}", flush=True)
    G, E = np.mean(g), np.mean(e); ok = [min(g) > 0, G > 2*E, G > max(max(z), 0)]
    print(f"\naverage gain {G:+.6f}, standard error {E:.6f}, {G/E:.1f} standard errors\nup on every split: {ok[0]} | more than 2 standard errors: {ok[1]} | beats shuffled control: {ok[2]}\nRESULT: {'PASS' if all(ok) else 'NO REAL GAIN'}")
