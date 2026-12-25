"""Does batch 2 help as a group? Compare batch 1, both, and batch 2 with shuffled rows (control)."""
import json, sys
import numpy as np
import common as C, stack as S
_, y, _, _, _ = C.load(); A = np.load(C.OOF / "bank_oof.npy"); names = json.loads((C.OOF / "bank_names.json").read_text())
auc = np.array([C.roc_auc_score(y[::3], A[::3, j]) for j in range(len(names))]); ok = auc > .80
B2 = ("amanatar", "dhananjay", "manman", "aphor", "zhurunda", "sanikamal", "noir", "shahriar", "superduperspacezebra", "jinusun:cbtok", "jinusun:realmlp")
second = np.array([n.startswith(B2) for n in names]); one, two = A[:, ok & ~second], A[:, ok & second]
for n, a in sorted(zip(np.array(names)[second], auc[second]), key=lambda t: -t[1])[:12]: print(f"  {n} {a:.5f}")
perm = np.random.default_rng(0).permutation(len(y))
for tag, M in (("batch1", one), ("batch1+2", np.hstack([one, two])), ("batch1+shuffled2", np.hstack([one, two[perm]]))):
    X = S.basis(M, M[:10])[0] if tag != "batch1+shuffled2" else np.hstack([S.basis(one, one[:10])[0], (S.basis(two, two[:10])[0][:, 1:])[perm]])
    print(tag, M.shape[1], " ".join(f"{C.roc_auc_score(y, S.nested(X, y, s)[0]):.6f}" for s in (42, 43, 44)), flush=True)
