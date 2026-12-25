"""Do differences between near-identical members carry label signal in OOF that test cannot have?"""
import json, itertools
import numpy as np
import common as C, stack as S
_, y, _, _, _ = C.load(); A = np.load(C.OOF / "bank_oof.npy"); T = np.load(C.OOF / "bank_test.npy"); names = np.array(json.loads((C.OOF / "bank_names.json").read_text()))
Z = (A - A.mean(0)) / A.std(0); R = np.corrcoef(Z[::7], rowvar=False); f = C.folds(y)
base = np.load(C.OOF / "stack_bank_oof.npy"); hi = [(R[i, j], i, j) for i, j in itertools.combinations(range(len(names)), 2) if R[i, j] > .998]
q = np.digitize(base, np.quantile(base, np.linspace(0, 1, 41)[1:-1])); r = y - np.array([y[q == k].mean() for k in range(40)])[q]
rows = []
for c, i, j in hi:                                              # signal left after removing overall risk
    d, dt = Z[:, i] - Z[:, j], ((T[:, i] - A[:, i].mean())/A[:, i].std() - (T[:, j] - A[:, j].mean())/A[:, j].std())
    t = [np.corrcoef(d[f == k], r[f == k])[0, 1]*np.sqrt((f == k).sum()) for k in range(5)]
    rows.append((abs(np.mean(t)), np.mean(t), np.min(np.abs(t)), c, dt.std()/d.std(), names[i], names[j]))
for x in sorted(rows, reverse=True)[:18]: print(f"z/fold {x[1]:+6.1f} min {x[2]:5.1f} corr {x[3]:.5f} test/oof sd {x[4]:.2f}  {x[5]}  vs  {x[6]}")
g = np.array([n.split(':')[0] for n in names]); am = g == "amanatar"; b = np.array([n.split(":")[-1] for n in names])
st = lambda *p: np.array([x.startswith(p) for x in b])
sets = {"without amanatar": ~am, "only its solo/sota/tok models added": ~am | (am & st("oof_solo", "oof_sota", "oof_tok")),
        "only its lgb/xgb/cat added": ~am | (am & st("oof_lgb", "oof_xgb", "oof_cat")),
        "only its glm/mlp/gentf/ebm added": ~am | (am & st("oof_glm", "oof_mlp", "oof_gentf", "oof_ebm", "oof_gpu"))}
for t, m in sets.items():
    X = S.basis(A[:, m], T[:10, m])[0]; print(f"{t} ({m.sum()}): {C.roc_auc_score(y, S.nested(X, y, 42)[0]):.6f}   (all: 0.838039)", flush=True)
