"""Write submissions/clean.csv from the split-clean pair (src/stack3.py).   python src/final3.py"""
import numpy as np, pandas as pd
import common as C, stack as S
from scipy.special import expit
_, y, _, _, ids = C.load(); z = np.load(C.OOF / "s3/pair.npz"); p = expit(z["test"] - z["test"].mean() + z["oof"].mean()); S.write("clean", ids, p)
r = lambda v: np.argsort(np.argsort(v)); s = pd.read_csv(C.SUB / "clean.csv"); q = pd.read_csv(C.RAW / "sample_submission.csv"); assert (s.id == q.id).all() and list(s.columns) == list(q.columns)
print(f"clean.csv {len(s)} rows, mean {p.mean():.4f} (train rate {y.mean():.4f})")
for n in ("safe", "bold"): print(f"rank correlation with {n}: {np.corrcoef(r(p), r(pd.read_csv(C.SUB / f'{n}.csv')[C.TARGET]))[0, 1]:.5f}")
