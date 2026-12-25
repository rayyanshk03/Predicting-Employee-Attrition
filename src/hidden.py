"""Signal outside the ordinary columns? Row order, repeated rows, and closeness to the original dataset.
Each candidate is tested against what the safe stack still gets wrong. z beyond about 3 would be worth following up."""
import numpy as np, pandas as pd, common as C
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
Xtr, y, Xte, idt, _ = C.load(); f = C.folds(y); s = np.load(C.OOF / "stack_safe_oof.npy").astype(float)[:, None]
p = expit(LogisticRegression(C=1e6).fit(s, y).decision_function(s)); r, v = y - p, p*(1 - p); n = len(y)
z = lambda x: float((r @ (x - np.average(x, weights=v)))/np.sqrt((v*(x - np.average(x, weights=v))**2).sum()))
print("row order: trend z %.1f" % z(np.arange(n)/n), "| 200 blocks of rows, z %.1f" % (((np.add.reduceat(r, np.arange(0, n, n//200+1))**2/np.add.reduceat(v, np.arange(0, n, n//200+1))).sum() - 200)/20))
print("neighbouring rows' leftovers:", {g: round(float((r[g:] @ r[:-g])/np.sqrt((v[g:]*v[:-g]).sum())), 1) for g in (1, 2, 3, 5, 10)})
print("last digits of id:", {m: round(((np.bincount(idt % m, r)**2/np.bincount(idt % m, v)).sum() - m)/np.sqrt(2*m), 1) for m in (2, 5, 7, 10, 16, 100)})
a = pd.concat([Xtr, Xte], ignore_index=True); full = a.groupby(list(a), dropna=False).ngroup().to_numpy(); print("exact repeats of a whole row:", len(a) - len(np.unique(full)))
num = [c for c in a if a[c].dtype.kind in "iuf"]; cat = [c for c in a if c not in num]
o = pd.read_csv(C.ROOT / "data/original/employee_attrition_hr_2026.csv"); oy = C.to01(o[C.TARGET]); mu, sd = a[num].mean(), a[num].std()
def enc(d): return np.hstack([((d[num] - mu)/sd).to_numpy(np.float32), pd.get_dummies(d[cat].astype(str)).reindex(columns=dm, fill_value=0).to_numpy(np.float32)])
dm = pd.get_dummies(a[cat].astype(str)).columns; O, Q = enc(o), enc(Xtr); D, I = NearestNeighbors(n_neighbors=10).fit(O).kneighbors(Q)
print("closest original row: its label z %.1f | mean label of 10 closest z %.1f | distance z %.1f" % (z(oy[I[:, 0]].astype(float)), z(oy[I].mean(1)), z(D[:, 0])))
key = ["monthly_income", "job_role", "age"]; m = Xtr[key].astype(str).agg("|".join, axis=1).map(o.assign(t=oy).groupby(o[key].astype(str).agg("|".join, axis=1)).t.mean()); h = m.notna().to_numpy()
print(f"rows sharing income, role and age with an original row: {h.sum()} | that row's label z {float((r[h] @ (m[h] - m[h].mean()))/np.sqrt((v[h]*(m[h] - m[h].mean())**2).sum())):.1f}" if h.sum() > 50 else f"rows sharing income, role and age with an original row: {h.sum()}")
q = pd.concat([Xtr, Xte], ignore_index=True)[["monthly_income", "job_role", "age", "department"]].astype(str).agg("|".join, axis=1); g = pd.factorize(q)[0][:n]
S, V2 = np.bincount(g, r), np.bincount(g, v); oth = S[g] - r; w = V2[g] - v; h = w > 0; print(f"rows sharing income, role, age, department with another training row: {h.sum()} | the others' leftovers z {float((r[h] @ (oth[h]/w[h]))/np.sqrt((v[h]*(oth[h]/w[h])**2).sum())):.1f}")
