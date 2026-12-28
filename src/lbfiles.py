"""What should the real public files score on the private rows?   python src/lbfiles.py
In src/lbtrick.py the private change expected from our own probabilities was close to the real one (-0.0035 against -0.0033
for the full trick, a little too harsh for small moves). Here the same sum is done for real files on the real test rows."""
import numpy as np, pandas as pd
import common as C
from scipy.special import expit
from lbtrick import exp_auc
D = C.RAW.parent / "lbtrick"; z = np.load(C.OOF / "s3/pair.npz"); c = z["test"].astype(np.float64); c = c.mean(1) if c.ndim > 1 else c; p = expit(c - c.mean() + z["oof"].mean()); b = exp_auc(c, p); r = lambda v: np.argsort(np.argsort(v, kind="stable")).astype(float)
print(f"clean.csv: expected AUC {b:.6f}")
F = {"safe.csv (0.83893)": C.SUB / "safe.csv", "bold.csv (0.83873)": C.SUB / "bold.csv", "Vedant honest stack": D / "s6e12-0-84-lb-trick-public-up-private-down/o_submission.csv", "goodpjw2008 part 1": D / "s6e12-part-4-265-oof-gentf-bag-lb-0-84581/o_submission_part1.csv", "goodpjw2008 stack": D / "s6e12-part-4-265-oof-gentf-bag-lb-0-84581/o_submission_stack.csv",
     "goodpjw2008 stack p4": D / "s6e12-part-4-265-oof-gentf-bag-lb-0-84581/o_submission_stack_p4.csv", "goodpjw2008 final (0.84581)": D / "s6e12-part-4-265-oof-gentf-bag-lb-0-84581/o_submission.csv", "NARWHAL (0.84581)": D / "s6e12-narwhal-public-sota/o_submission.csv"}
ids = pd.read_csv(C.RAW / "sample_submission.csv").id
for n, f in F.items(): s = pd.read_csv(f).set_index("id").iloc[:, 0].reindex(ids).to_numpy(); assert np.isfinite(s).all(); print(f"{n:30s} rank correlation with clean {np.corrcoef(r(s), r(c))[0, 1]:.5f} | expected private change {exp_auc(s, p) - b:+.6f}")
