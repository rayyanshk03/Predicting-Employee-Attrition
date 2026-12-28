"""Which two entries to tick?   python src/picks.py
Kaggle counts the better of the two on the private 80%, so the second pick should be good AND different from the first.
No predictions are changed here. The luck in the gap between two files is measured on our own out-of-fold rows and scaled
to the public (20%) and private (80%) parts of the test set. bold's true gap is not known: its nested CV says it is better,
its public score says worse, so the second pick is judged under each belief and under the two combined."""
import numpy as np, pandas as pd
import common as C
from check_new import gain
y = C.load()[1]; n = len(y); m = 299867; O = dict(clean=np.load(C.OOF / "s3/pair.npz")["oof"], safe=np.load(C.OOF / "stack_safe_oof.npy"), bold=np.load(C.OOF / "stack_bold_oof.npy")); pub = dict(clean=.83889, safe=.83893, bold=.83873)
O = {k: v.mean(1) if v.ndim > 1 else v for k, v in O.items()}; rng = np.random.default_rng(0); N = 400000; D = {}
for k in ("safe", "bold"):
    g, e = gain(y, O[k], O["clean"]); eu, ep = e*np.sqrt(n/(.2*m)), e*np.sqrt(n/(.8*m)); p = pub[k] - pub["clean"]; D[k] = g, e, eu, ep, p
    print(f"{k} minus clean: out-of-fold {g:+.6f} (se {e:.6f}) | public {p:+.6f}, luck there {eu:.6f} = {(p - g)/np.hypot(e, eu):+.1f} se from what CV predicts | luck on private {ep:.6f}")


def second(mean, sd, luck):
    """average private gain over clean alone, chance that the second pick ends up the better one"""
    d = rng.normal(mean, np.hypot(sd, luck), N); return np.maximum(d, 0).mean(), (d > 0).mean()


for k in ("safe", "bold"):
    g, e, eu, ep, p = D[k]; w = e**-2/(e**-2 + eu**-2)
    for name, mu, sd in (("CV is right", g, e), ("public is right", p, eu), ("both, weighted by precision", w*g + (1 - w)*p, (e**-2 + eu**-2)**-.5)) + ((("CV gain is fake, equal to clean", 0., 0.), ("CV gain is fake, 0.0001 worse", -.0001, 0.), ("0.0002 worse", -.0002, 0.)) if k == "bold" else ()):
        a, b = second(mu, sd, ep); print(f"  clean + {k:4s} | {name:32s}: adds {a:+.6f} on average, second one wins {b:.0%}")
