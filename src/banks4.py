"""Models left in the outputs of public notebooks, not in any dataset (28 Dec).   python src/banks4.py
Same checks as src/banks3.py: usable range, no copies (of ours or of each other), data split detected from the predictions.
Then, with the rule fixed before any result: the new members join their group (5-fold or 10-fold) only if that group's
nested CV rises on all three stacking splits by more than 2 paired DeLong standard errors, and a new final file is
written only if the average of the two groups rises over clean.csv by the same rule."""
import re, time
import numpy as np, pandas as pd, scipy.sparse as sp
import common as C, train as T0, stack3 as Q
from banks import norm, NTR, NTE
from banks3 import spread, LEVEL2
D = C.ROOT / "data/kernels"; X, y, _, _, ids = C.load(); ids = np.asarray(ids)
rd = lambda p: np.load(p) if p.suffix == ".npy" else pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def cols(q, n):
    """prediction columns of a file, in id order"""
    if isinstance(q, np.ndarray): return {"": q.ravel()} if q.size == n else ({f"c{j}": q[:, j] for j in range(q.shape[1])} if q.ndim == 2 and len(q) == n else {})
    if len(q) != n: return {}
    if "id" in q: q = q.sort_values("id"); assert (q.id.to_numpy() == (np.arange(NTR) if n == NTR else ids)).all(), "ids"
    return {c: q[c].to_numpy() for c in q if c not in ("id", "fold", "y", "target") and q[c].dtype.kind == "f"}


def members():
    for d in sorted(D.iterdir()):
        F = {p.name: p for p in d.iterdir()}
        for n, p in sorted(F.items()):
            t = None
            if n.startswith("oof--") and "oof--debug" not in n: t = n.replace("oof--", "submissions--")
            elif "oof" in n.replace("oof--debug", "debug"): t = "test".join(n.rsplit("oof", 1))
            if t not in F: continue
            a, b = cols(rd(p), NTR), cols(rd(F[t]), NTE); k = [c for c in a if c in b] or ([] if len(a) != 1 or len(b) != 1 else None)
            for c, e in [(c, c) for c in k] if k is not None else [(next(iter(a)), next(iter(b)))]: yield f"{d.name.split('__')[0]}/{d.name[-6:]}/{n.rsplit('.', 1)[0]}{':' + c if c else ''}", a[c], b[e]


if __name__ == "__main__":
    M = T0.onehot(T0.tok_tr); w = T0.fit_glm(M, y); ref = M @ w[1:] + w[0]; ref = (ref - ref.mean())/ref.std(); parts = {"5fold": C.folds(y), "10fold": C.folds(y, 42, 10)}
    for s in (0, 1, 7, 123, 2024, 2025, 2026): parts[f"5fold_s{s}"] = C.folds(y, s)
    code = {}
    for c in ("monthly_income", "overtime_hours_per_week", "total_working_years", "salary_hike_pct", "commute_minutes"): v = pd.factorize(X[c])[0]; code[c] = (v, {k: v*10 + f for k, f in parts.items()}, (v.max() + 1)*10)
    Z0 = np.array(Q.A[::7], np.float64); Z0 = np.hstack([Z0, Q.oa[::7]]); Z0 = (Z0 - Z0.mean(0))/Z0.std(0); names, A, B, info, Zs = [], [], [], [], []
    for n, a, b in members():
        if LEVEL2.search(n.split("/")[-1].removesuffix(":" + C.TARGET)): print("skip (already a blend)", n); continue
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all(): print("skip (gaps)", n); continue
        a, b = norm(a), norm(b); auc = C.roc_auc_score(y, a); gap, sd = abs(a.mean() - b.mean())/a.std(), b.std()/a.std()
        if auc < .80 or auc > .8380 or gap > .05 or not .9 < sd < 1.1: print(f"skip (range) {n} auc {auc:.5f} shift {gap:.3f} sd {sd:.3f}"); continue
        z = a[::7]; z = (z - z.mean())/z.std(); r0 = (Z0.T @ z).max()/len(z); r1 = max((q @ z/len(z) for q in Zs), default=0)
        if max(r0, r1) >= .9999: print(f"copy {n} auc {auc:.5f}", "of ours" if r0 >= .9999 else "of another new one"); continue
        u = (a - a.mean())/a.std(); d = u - ref*(u @ ref/len(u)); d = np.clip(d/d.std(), -5, 5); F = {k: np.mean([spread(d, code[c][1][k], code[c][0], code[c][2]) for c in code]) for k in parts}
        h = np.mean([spread(d, code[c][1]["10fold"]*5 + parts["5fold"], pd.factorize(code[c][1]["5fold"])[0], code[c][2]*5) for c in code]); o = sorted(F, key=F.get); best = o[-1]; sure = F[best] > F[o[-2]] + .01
        split = ("10fold" if h > 1.35 else "5fold") if best in ("5fold", "10fold") and sure else best if sure else "unclear"; names.append(n); A.append(a); B.append(b); Zs.append(z); info.append(dict(member=n, auc=auc, closest=r0, split=split, strength=F[best], half=h, shift=gap, sd=sd))
    I = pd.DataFrame(info); I.to_csv(C.REP / "banks4_members.csv", index=False, float_format="%.6f"); print(I.sort_values("auc", ascending=False).round(5).to_string()); print(I.split.value_counts().to_dict(), flush=True)
    A, B = np.stack(A, 1).astype(np.float32), np.stack(B, 1).astype(np.float32); np.savez(C.OOF / "bank4.npz", oof=A, test=B, names=np.array(names)); ok = {}
    for s, base, o0, t0 in (("5fold", "new5", np.hstack([Q.oa, Q.A[:, Q.five]]), np.hstack([Q.ob, Q.B[:, Q.five]])), ("10fold", "ten", np.array(Q.A[:, Q.ten]), np.array(Q.B[:, Q.ten]))):
        m = (I.split == s).to_numpy(); r0 = Q.run(base, None, None); ok[s] = (r0, r0, False)
        if m.any(): r1 = Q.run(f"{base}_k4", np.hstack([o0, A[:, m]]), np.hstack([t0, B[:, m]])); G = Q.verdict(r1["oof"], r0["oof"], f"{base} + {m.sum()} new", base); g = [Q.gain(y, r1["oof"][:, i], r0["oof"][:, i]) for i in range(3)]; ok[s] = (r0, r1, min(q[0] for q in g) > 0 and G > 2*np.mean([q[1] for q in g]))
    def pair(a, b):
        P = np.empty_like(a["oof"]); W = []
        for i, s in enumerate(Q.SEEDS):
            g = C.folds(y, s); V = np.stack([a["oof"][:, i], b["oof"][:, i]], 1)
            for k in range(C.K): w = T0.fit_glm(sp.csr_matrix(V[g != k]), y[g != k], 1.); P[g == k, i] = V[g == k] @ w[1:] + w[0]; W.append(w[1:])
        w = np.mean(W, 0); return P, a["test"]*w[0] + b["test"]*w[1]
    P0 = np.load(C.OOF / "s3/pair.npz")["oof"]
    for tag, a, b in (("both groups with the new ones", ok["5fold"][1], ok["10fold"][1]), ("only groups that passed", ok["5fold"][1 if ok["5fold"][2] else 0], ok["10fold"][1 if ok["10fold"][2] else 0])):
        P, Pt = pair(a, b); print(f"{tag}: nested CV {np.mean([Q.auc(y, P[:, i]) for i in range(3)]):.6f}"); Q.verdict(P, P0, tag, "clean.csv"); np.savez(C.OOF / f"s3/pair4_{'all' if 'both' in tag else 'passed'}.npz", oof=P, test=Pt)
    print("passed:", {k: bool(v[2]) for k, v in ok.items()})
