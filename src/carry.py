"""How much of a cross-validation gain from averaging two predictions can reach the test score?   python src/carry.py
Averaging helps by cancelling disagreement that is noise. On train rows each member's score comes from ONE fold's model; on
test rows it is already the mean of 5 or 10 such models, so part of that noise is gone before we average.
Expected test gain = gain on train rows x (spread of the disagreement on test / spread on train)^2, a simple approximation.
Checked on our own LightGBM + neural net, where src/more_data.py left rows that no model involved had seen."""
import numpy as np, scipy.sparse as sp
import common as C, train as T
from check_new import gain
_, y, _, _, _ = C.load(); auc = C.roc_auc_score; sg = lambda a: (a - a.mean())/a.std(); f = C.folds(y)


def carry(a, b, at, bt):
    """disagreement after matching scale on train rows"""
    m, s, n, u = a.mean(), a.std(), b.mean(), b.std(); return ((at - m)/s - (bt - n)/u).std()/((a - m)/s - (b - n)/u).std()


# control: predicted against real gain on rows never seen
import more_data as M
for k in M.OUTER:
    D, g = M.inner_split(k); H = ~D; S = {}
    for m in ("lgb", "nn"):
        r = M.today(m, k); s = np.empty(len(y))
        for i in range(C.K): s[g == i] = r[i][0][g == i]
        s[H] = np.mean([a[H] for a, _ in r], 0); S[m] = s
    # the blend of the two at its fitted weights: a case where averaging does help
    X = np.stack([S["lgb"], S["nn"]], 1); w = T.fit_glm(sp.csr_matrix(X[D]), y[D], 1.); P = X @ w[1:]; a = S["lgb"]; c = carry(P[D], a[D], P[H], a[H])
    gt, gr = gain(y[D], P[D], a[D])[0], gain(y[H], P[H], a[H])[0]; print(f"control fold {k}: disagreement unseen/train {c:.3f}, squared {c*c:.2f} | blend over LightGBM alone: train rows {gt:+.6f}, unseen rows {gr:+.6f}, share kept {gr/gt:.2f}")
z = {n: np.load(C.OOF / f"s3/{n}.npz") for n in ("new5", "ten", "old5", "old_mix", "pair")}
for p, q in (("new5", "ten"), ("old5", "ten"), ("pair", "old_mix"), ("new5", "old_mix")):
    c = np.mean([carry(z[p]["oof"][:, i], z[q]["oof"][:, i], z[p]["test"], z[q]["test"]) for i in range(3)]); print(f"{p} and {q}: disagreement test/train {c:.3f}, squared {c*c:.2f} | rank correlation on test {np.corrcoef(np.argsort(np.argsort(z[p]['test'])), np.argsort(np.argsort(z[q]['test'])))[0, 1]:.5f}")
