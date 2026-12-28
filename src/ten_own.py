"""Our own models on the 10-fold split, for the 10-fold blend.   python src/ten_own.py nn | lgb | glm
The 10-fold members are few (53) but blend as well as 435 five-fold ones, so new kinds of model may still help there.
Finished folds are cached in cache/ten, so an interrupted run resumes."""
import sys, time
import numpy as np
import common as C, train as T
from more_data import glm_fold as fast_glm
K = 10; T.f = C.folds(T.y, 42, K); T.glm_fold = fast_glm; DIR = C.OUT / "cache/ten"; DIR.mkdir(parents=True, exist_ok=True)
G = fast_glm


def glm_cached(k):
    p = DIR / f"glmfold_{k}.npz"
    if not p.exists(): m, v, e = G(k); np.savez(p, m=m, v=v, e=e)
    z = np.load(p); return z["m"], z["v"], z["e"]


if __name__ == "__main__":
    T.glm_fold = glm_cached; m = sys.argv[1]; oof = np.empty(len(T.y)); te = 0
    for k in range(K):
        p = DIR / f"{m}_{k}.npz"; t = time.time()
        if not p.exists(): v, e = T.MODELS[m](k); np.savez(p, v=v, e=e); print(f"{m} fold {k}: AUC {C.roc_auc_score(T.y[T.f == k], v):.5f}, {time.time() - t:.0f}s", flush=True)
        z = np.load(p); oof[T.f == k] = z["v"]; te = te + z["e"]/K
    np.save(C.OOF / f"ten_{m}_oof.npy", oof.astype(np.float32)); np.save(C.OOF / f"ten_{m}_test.npy", np.asarray(te, np.float32)); print(f"{m} 10-fold OOF AUC {C.roc_auc_score(T.y, oof):.6f}", flush=True)
