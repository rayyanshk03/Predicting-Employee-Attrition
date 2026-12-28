"""Do our own 10-fold models improve the 10-fold blend, and the final pair?   python src/ten_check.py nn glm lgb
Rule, fixed before any result: keep them if the 10-fold blend AND the final average (half 5-fold blend, half 10-fold
blend) both rise on all three stacking splits by more than 2 paired DeLong standard errors on average."""
import sys
import numpy as np
import common as C, stack as S, stack3 as Q
y = Q.y; add = sys.argv[1:]; tag = "ten+" + "+".join(add); r0 = Q.run("ten", None, None)
A, B = Q.A[:, Q.ten], Q.B[:, Q.ten]; a, b = (np.stack([np.load(C.OOF / f"ten_{m}_{k}.npy") for m in add], 1) for k in ("oof", "test"))
print("spread test/train of the new ones", (b.std(0)/a.std(0)).round(3), "| closest member correlation", [round(max(np.corrcoef(a[::7, i], A[::7, j])[0, 1] for j in range(A.shape[1])), 4) for i in range(len(add))])
r1 = Q.run(tag, np.hstack([A, a]), np.hstack([B, b])); Q.verdict(r1["oof"], r0["oof"], tag, "ten")
n5 = Q.run("new5", None, None); p = lambda r: (n5["oof"] + r["oof"])/2; Q.verdict(p(r1), p(r0), "pair with them", "pair without"); print("pair with them, nested CV", round(np.mean([Q.auc(y, p(r1)[:, i]) for i in range(3)]), 6))
