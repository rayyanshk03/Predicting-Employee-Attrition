"""Bring a Kaggle GPU run home:  python src/import_kaggle.py gentf_big <folder with *_pred_<fold>.npz>
Checks rows, ids and folds against our own split before saving it as oof/own_<name>_*.npy."""
import sys
from pathlib import Path
import numpy as np, common as C
name, d = sys.argv[1], Path(sys.argv[2]); _, y, _, _, tid = C.load(); f = C.folds(y); oof = np.full(len(y), np.nan); te = []
for k in range(C.K):
    z = np.load(d / f"{name}_pred_{k}.npz", allow_pickle=False)
    assert np.array_equal(z["idx"], np.flatnonzero(f == k)), f"fold {k}: different rows"
    assert np.array_equal(z["test_id"], tid), f"fold {k}: different test ids"
    oof[z["idx"]] = z["va"]; te.append(z["te"])
assert np.isfinite(oof).all(); c = np.corrcoef(te); print("agreement between folds on test:", c[np.triu_indices(C.K, 1)].min().round(4))
n = name.replace("_", ""); C.report(n, y, oof, f); C.save("own_" + n, oof, np.mean(te, 0))
