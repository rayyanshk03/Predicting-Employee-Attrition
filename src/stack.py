"""Ridge-logistic stack of our models (+ public banks). Reports NESTED CV: the penalty is
picked inside the training folds, so the printed score is one the stacker never tuned on.
Writes submissions/*.csv"""
import json
import numpy as np, pandas as pd
import common as C
from scipy.special import expit
from scipy.stats import rankdata
# Adds +0.00015 nested CV only when all its near-clone models are used together. The forum reports a
# bank with that signature gained nothing on test, so "safe" leaves it out and "bold" keeps it.
SUSPECT = "amanatar:"
GRID = [3., 30., 300., 3000., 30000.]


def newton(X, y, lams, it=12):
    """L2 logistic regression via Newton; the average direction is not penalised much because
    columns are centred on their mean member. Warm-starts from strong to weak penalty."""
    n, p = X.shape; w = np.zeros(p + 1); out = {}; Xb = np.hstack([X, np.ones((n, 1), X.dtype)]); y = y.astype(np.float64)
    w[-1] = np.log(y.mean() / (1 - y.mean()))
    for lam in sorted(lams, reverse=True):
        R = np.full(p + 1, lam); R[-1] = 0; R[0] = 0
        for _ in range(it):
            q = expit(Xb @ w.astype(X.dtype)).astype(np.float64); s = np.maximum(q*(1 - q), 1e-6)
            H = (Xb * np.sqrt(s)[:, None].astype(X.dtype)); H = (H.T @ H).astype(np.float64) + np.diag(R + 1e-3)
            g = (Xb.T @ (q - y).astype(X.dtype)).astype(np.float64) + R*w
            d = np.linalg.solve(H, g); w = w - d
            if np.abs(d).max() < 1e-5: break
        out[lam] = w.copy()
    return out


def basis(A, T):
    """column 0 = mean member (free), others = deviations from it (penalised)."""
    mu, sd = A.mean(0), A.std(0); A, T = (A - mu)/sd, (T - mu)/sd
    a, t = A.mean(1, keepdims=True), T.mean(1, keepdims=True)
    return np.hstack([a, A - a]).astype(np.float32), np.hstack([t, T - t]).astype(np.float32)


def nested(X, y, seed):
    """Fresh stacking split per seed: outer folds scored, inner folds pick the penalty."""
    f = C.folds(y, seed); oof = np.empty(len(y)); picks = []
    for k in range(C.K):
        tr = np.flatnonzero(f != k); inn = C.folds(y[tr], seed + 1, 3) == 0; a, b = tr[~inn], tr[inn]
        ws = newton(X[a], y[a], GRID)
        lam = max(GRID, key=lambda l: C.roc_auc_score(y[b], X[b] @ ws[l][:-1])); picks.append(lam)
        w = newton(X[tr], y[tr], [lam])[lam]; oof[f == k] = X[f == k] @ w[:-1] + w[-1]
    return oof, float(np.exp(np.mean(np.log(picks)))), picks


def run(name, A, T, y, ids, log):
    X, Xt = basis(A, T); seeds = [42, 43, 44]; res = [nested(X, y, s) for s in seeds]
    auc = [C.roc_auc_score(y, r[0]) for r in res]; lam = float(np.exp(np.mean([np.log(r[1]) for r in res])))
    w = newton(X, y, [lam])[lam]; pred = expit(Xt @ w[:-1] + w[-1])
    print(f"{name:14s} {A.shape[1]:4d} members | nested CV {np.mean(auc):.6f} (splits {' '.join(f'{a:.6f}' for a in auc)}) | penalty {lam:.0f} | picks {res[0][2]}", flush=True)
    write(name, ids, pred); np.save(C.OOF / f"stack_{name}_oof.npy", np.mean([r[0] for r in res], 0).astype(np.float32))
    log.append(dict(name=name, members=A.shape[1], nested_cv=np.mean(auc), penalty=lam)); return pred


def write(name, ids, p):
    s = pd.DataFrame({"id": ids, C.TARGET: p}); assert np.isfinite(p).all() and s.id.is_unique and 0 <= p.min() and p.max() <= 1
    s.to_csv(C.SUB / f"{name}.csv", index=False)


if __name__ == "__main__":
    _, y, _, _, ids = C.load(); log = []; f = C.folds(y)
    own = sorted(p.name[4:-8] for p in C.OOF.glob("own_*_oof.npy"))
    A = np.stack([np.load(C.OOF / f"own_{n}_oof.npy") for n in own], 1); T = np.stack([np.load(C.OOF / f"own_{n}_test.npy") for n in own], 1)
    preds = {"own": run("own", A, T, y, ids, log)}
    if not C.SMOKE and (C.OOF / "bank_oof.npy").exists():
        Ab, Tb = np.load(C.OOF / "bank_oof.npy"), np.load(C.OOF / "bank_test.npy"); names = json.loads((C.OOF / "bank_names.json").read_text())
        auc = np.array([C.roc_auc_score(y[::3], Ab[::3, j]) for j in range(Ab.shape[1])])
        bad = (auc < .80) | (auc > .8385)                          # misaligned rows, or too good to be honest
        for j in np.flatnonzero(bad): print("drop", names[j], f"{auc[j]:.5f}")
        pd.DataFrame({"member": names, "auc_third": auc}).sort_values("auc_third", ascending=False).to_csv(C.REP / "bank_members.csv", index=False)
        Ab, Tb = Ab[:, ~bad], Tb[:, ~bad]
        kept = np.array(names)[~bad]; sus = np.array([n.startswith(SUSPECT) for n in kept])
        preds["safe"] = run("safe", np.hstack([A, Ab[:, ~sus]]), np.hstack([T, Tb[:, ~sus]]), y, ids, log)
        preds["bold"] = run("bold", np.hstack([A, Ab]), np.hstack([T, Tb]), y, ids, log)
        s, b = rankdata(preds["safe"]), rankdata(preds["bold"])
        print(f"safe vs bold rank correlation on test {np.corrcoef(s, b)[0, 1]:.5f}")
        write("middle", ids, (s + b) / 2 / len(ids))
    pd.DataFrame(log).to_csv(C.REP / "stacks.csv", index=False)
    if C.SMOKE: print("held-out AUC on rows never used:", round(C.roc_auc_score(np.load(C.OUT / "truth.npy"), preds["own"]), 5))
