"""What is the generative transformer worth inside a small and a large blend?   python src/gentf_worth.py
Decides whether a 10-fold run on Kaggle's GPUs is worth doing: the 5-fold copies are removed from the 5-fold blend, and
also added to a small random 5-fold blend of the same size as the 10-fold one (53 members), which is the closer comparison."""
import numpy as np, glob, os
import common as C, stack as S, stack3 as Q
y = Q.y; own = {}
for p in sorted(glob.glob(str(C.OOF / "*gentf*oof*.npy")) + glob.glob(str(C.OOF / "gentf*.npy"))):
    a = np.load(p); print(os.path.basename(p), a.shape)
    if a.shape == (len(y),): own[os.path.basename(p)] = a
print("usable:", list(own)); T = np.stack(list(own.values()), 1).astype(np.float32)
A, five = Q.A, Q.five; F = np.hstack([Q.oa, A[:, five]]); cc = np.array([max(abs(np.corrcoef(F[::17, j], T[::17, i])[0, 1]) for i in range(T.shape[1])) for j in range(F.shape[1])])
keep = np.flatnonzero(cc < .9995); print("5-fold members", F.shape[1], "left after removing the transformer copies", len(keep))
for s in range(3):
    j = np.random.default_rng(s).choice(keep, 53, replace=False); a = F[:, j]; r0 = Q.run(f"tmp{s}a", a, a[:10]); r1 = Q.run(f"tmp{s}b", np.hstack([a, T]), np.hstack([a, T])[:10]); Q.verdict(r1["oof"], r0["oof"], f"small {s} + transformer", "small")
