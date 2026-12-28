"""Third pass over the public prediction banks (28 Dec): merge everything, drop blends and copies, and find out which
data split every member was REALLY made on.   python src/banks3.py
Why: members made on different splits must not share one stack. Their mix lifts cross-validation and not the test score.
Split test: a model gives rows that share an exact value (income, overtime hours ...) slightly different scores
in each of its own folds, because each fold has its own trained copy. So the spread between folds, inside rows with
the same value, is above chance only for the split the member was made on."""
import json, re
import numpy as np, pandas as pd, pyarrow.parquet as pq
import common as C
from banks import norm, SKIP, NTR, NTE
from sklearn.model_selection import StratifiedKFold
B3 = C.ROOT / "data/banks3"; SB = B3 / "dariushafshar__s6e12-oof-super-bank"
LEVEL2 = re.compile(r"(stack|blend|nonneg|_full$|^pfit|attrition$|earlystop|_llr$)", re.I)


def members():
    m = pd.read_csv(SB / "members.csv")
    for r in m.itertuples():
        if not np.isfinite(r.oof_auc) or LEVEL2.search(r.name) or r.group == "not included": continue
        d = SB if r.group == "shared" else SB / "other_folds"
        yield f"{r.name}", np.load(d / "oof" / f"{r.name}.npy"), np.load(d / "test" / f"{r.name}.npy"), r.folds_check
    n0 = json.loads((C.OOF / "bank_names.json").read_text()); A, T = np.load(C.OOF / "bank_oof.npy", mmap_mode="r"), np.load(C.OOF / "bank_test.npy", mmap_mode="r")
    for j, n in enumerate(n0): yield "v1/" + n, np.array(A[:, j]), np.array(T[:, j]), "first blend"
    g = lambda s: next(B3.glob(s + "*"))
    for tag in ("goodpjw", "monya1__s6e12-hp", "monya1__s6e12-di", "dhananjay"):
        for o in sorted(g(tag).glob("*_oof.npy")):
            t = o.with_name(o.name.replace("_oof", "_test"))
            if t.exists() and not LEVEL2.search(o.stem[:-4]): yield f"{tag[:7]}/{o.stem[:-4]}", np.load(o), np.load(t), "file"
    rd = lambda p: pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    for tag, o, t in [("next3", g("next2060") / "base_oof.csv", g("next2060") / "base_test.csv"), ("next3", g("next2060") / "gpt2_own_oof.csv", g("next2060") / "gpt2_own_test.csv"),
                      ("sarath", g("sarath") / "oof_s6e12_5models.csv", g("sarath") / "test_s6e12_5models.csv"), ("aphor", g("aphor") / "oof.parquet", g("aphor") / "test.parquet"),
                      ("rampra", g("rampra") / "s6e12_v4_oof.parquet", g("rampra") / "s6e12_v4_test.parquet"), ("sirraj", g("sirraj") / "oof_predictions.csv", g("sirraj") / "test_predictions.csv")]:
        a, b = rd(o), rd(t)
        if "id" in a: a, b = a.sort_values("id"), b.sort_values("id"); assert (a.id.to_numpy() == np.arange(NTR)).all()
        for c in a.columns.intersection(b.columns):
            if c in ("id", "fold", C.TARGET) or a[c].dtype.kind != "f" or LEVEL2.search(c): continue
            yield f"{tag}/{c}", a[c].to_numpy(), b[c].to_numpy(), "file"


def spread(d, cells, vals, ncell):
    """F ratio: between-fold spread inside equal-value rows, over the spread within a fold."""
    n = np.bincount(cells, minlength=ncell).astype(float); s = np.bincount(cells, d, ncell); q = (d*d).sum(); k = n > 0
    nv = np.bincount(vals).astype(float); sv = np.bincount(vals, d); v = nv > 0; A = (s[k]**2/n[k]).sum(); B = (sv[v]**2/nv[v]).sum()
    return ((A - B)/(k.sum() - v.sum()))/((q - A)/(len(d) - k.sum()))


if __name__ == "__main__":
    X, y, _, _, _ = C.load(); import train as T0
    # reference fitted on all rows at once, so it carries no split of its own (an out-of-fold reference stamps its split on everything)
    M = T0.onehot(T0.tok_tr); w = T0.fit_glm(M, y); ref = M @ w[1:] + w[0]; ref = (ref - ref.mean())/ref.std()
    parts = {"5fold": C.folds(y), "10fold": C.folds(y, 42, 10)}
    fp = [p for p in C.ROOT.glob("data/banks3/goodpjw*/part4_stack_p4_oof.csv")][0]; parts["part4"] = pd.read_csv(fp).fold.to_numpy()
    for s in (0, 1, 7, 2024, 2025, 2026): parts[f"5fold_s{s}"] = C.folds(y, s)
    cols = ["monthly_income", "overtime_hours_per_week", "total_working_years", "salary_hike_pct", "commute_minutes"]
    code = {}
    for c in cols:
        v = pd.factorize(X[c])[0]; code[c] = (v, {k: v*10 + f for k, f in parts.items()}, (v.max() + 1)*10)
    names, A, T, info = [], [], [], []
    for n, a, t, src in members():
        a, t = np.asarray(a).ravel(), np.asarray(t).ravel()
        if len(a) != NTR or len(t) != NTE or not np.isfinite(a).all() or not np.isfinite(t).all(): print("skip", n, a.shape, t.shape); continue
        a, t = norm(a), norm(t); auc = C.roc_auc_score(y, a); gap = abs(a.mean() - t.mean())/a.std(); sd = t.std()/a.std()
        if auc < .80 or auc > .8380 or gap > .05 or not .9 < sd < 1.1: print(f"skip {n} auc {auc:.5f} shift {gap:.3f} sd {sd:.3f}"); continue
        z = (a - a.mean())/a.std(); d = z - ref*(z @ ref/len(z)); d = np.clip(d/d.std(), -5, 5)
        F = {k: np.mean([spread(d, code[c][1][k], code[c][0], code[c][2]) for c in cols]) for k in parts}
        F["half"] = np.mean([spread(d, code[c][1]["10fold"]*5 + parts["5fold"], pd.factorize(code[c][1]["5fold"])[0], code[c][2]*5) for c in cols])
        names.append(n); A.append(a); T.append(t); info.append(dict(member=n, source=src, auc=auc, shift=gap, sd=sd, **F))
    I = pd.DataFrame(info); P = list(parts); best = I[P].idxmax(axis=1); top = I[P].max(axis=1); second = np.sort(I[P].to_numpy(), 1)[:, -2]
    # the 10-fold split is almost a halving of the 5-fold one, so both light up; "half" is the spread between the two halves of one
    # 5-fold fold: chance level for a 5-fold member, above it for a 10-fold member
    I["split"] = np.where(best.isin(["5fold", "10fold"]) & (top > second + .01), np.where(I.half > 1.35, "10fold", "5fold"), np.where(top > second + .01, best, "unclear")); I["strength"] = top
    A = np.stack(A, 1); Z = A[::7].copy(); R = np.corrcoef(Z, rowvar=False); keep = []
    for j in range(len(names)):
        if all(R[j, i] < .9999 for i in keep): keep.append(j)
    I["kept"] = False; I.loc[keep, "kept"] = True; I.to_csv(C.REP / "banks3_members.csv", index=False, float_format="%.6f")
    print(f"{len(names)} usable, {len(keep)} after removing copies"); K = I[I.kept]; print(K.groupby("split").size().to_string())
    for tag, q in (("known 10-fold (our10_, own10_)", "our10_|own10_"), ("known 5-fold (our5_, dimitrios, areebbb)", "our5_|dimitrios|areebbb"), ("goodpjw", "goodpjw"), ("named 10f / fo10 / adacausal10", "10f|fo10|causal10")):
        v = I[I.member.str.contains(q)]; print(f"\n{tag}: {len(v)}", v.split.value_counts().to_dict(), "| mean spread", v[["5fold", "10fold", "half"]].describe().loc[["min", "50%", "max"]].round(3).to_dict())
    np.save(C.OOF / "bank3_oof.npy", A[:, keep]); np.save(C.OOF / "bank3_test.npy", np.stack(T, 1)[:, keep]); (C.OOF / "bank3_names.json").write_text(json.dumps([names[j] for j in keep], indent=0))
