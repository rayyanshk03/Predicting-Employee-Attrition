"""Would a third split help as the second one did?   python src/third.py
Averaging the 5-fold and 10-fold blends added 0.000115. Before training anything on a third split:
 1  are there shared models on neither split that already form one?
 2  how strong must such a group be? The 10-fold group is cut down to what one person could train (1, 3, 6, 12 members,
    best first, one per author where possible), blended, and averaged with the 5-fold blend at half and at fixed lower weights.
Weights are fixed here, not searched. Nothing is submitted from this script; it only decides whether GPU time is worth it."""
import numpy as np, pandas as pd
import stack3 as Q
y, auc = Q.y, Q.auc; d = pd.read_csv("reports/banks3_members.csv", index_col=0); print("detected splits:", d["split"].value_counts().to_dict() if "split" in d else {c: d[c].value_counts().to_dict() for c in d.columns if d[c].dtype == object and d[c].nunique() < 8})
n5 = Q.run("new5", None, None)["oof"]; t0 = Q.run("ten", None, None)["oof"]; A = Q.A[:, Q.ten]; order = np.argsort([-auc(y, A[:, j]) for j in range(A.shape[1])]); print("best 10-fold members:", [round(auc(y, A[:, j]), 5) for j in order[:12]])
z = lambda a: (a - a.mean(0))/a.std(0)
for n in (1, 3, 6, 12):
    a = A[:, order[:n]]; o = np.repeat(a, 3, 1) if n == 1 else Q.run(f"tmp{n}", a, a[:10])["oof"]
    print(f"{n} members, alone {np.mean([auc(y, o[:, i]) for i in range(3)]):.6f}")
    for w in (.15, .3, .5): Q.verdict((1 - w)*z(n5) + w*z(o), n5, f"5-fold blend + {w} of it", "5-fold blend")
full = (z(n5) + z(t0))/2; ow = []
import common as C
for m in ("nn", "glm", "lgb"): ow.append(np.load(C.OOF / f"ten_{m}_oof.npy"))
o = Q.run("tmpown", np.stack(ow, 1).astype(np.float32), np.stack(ow, 1).astype(np.float32)[:10])["oof"]
for w in (.1, .2): Q.verdict((1 - w)*full + w*z(o), full, f"clean + {w} of our own three", "clean")
