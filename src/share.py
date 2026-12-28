"""Our predictions for a teammate, in one folder.   python src/share.py [folder]
Default folder: data/share/for_will (git-ignored). Everything is on the logit scale."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import common as C
D = Path(sys.argv[1]) if len(sys.argv) > 1 else C.ROOT/"data/share/for_will"; D.mkdir(parents=True, exist_ok=True)
_, y, _, ids, tid = C.load(); f = C.folds(y); auc = C.roc_auc_score
M = {"own_glm": "logistic regression on interaction tables", "own_lgb": "LightGBM", "own_nn": "neural network",
     "own_gentfbig": "transformer (Kaggle GPU), run 1", "own_gentfbig2": "transformer (Kaggle GPU), run 2",
     "ten_glm": "logistic regression", "ten_lgb": "LightGBM", "ten_nn": "neural network"}
O, T, R = pd.DataFrame({"id": ids, "fold": f}), pd.DataFrame({"id": tid}), []
for n, what in M.items():
    O[n], T[n] = np.load(C.OOF/f"{n}_oof.npy"), np.load(C.OOF/f"{n}_test.npy")
    R.append({"column": n, "kind": "single model", "split": "10-fold" if n.startswith("ten") else "5-fold", "what": what, "cv_auc": auc(y, O[n])})
for n, s, what in (("new5", "blend_5fold", "stack of the 5-fold models"), ("ten", "blend_10fold", "stack of the 10-fold models"), ("pair", "blend_final", "average of the two stacks (clean.csv)")):
    z = np.load(C.OOF/f"s3/{n}.npz"); T[s] = z["test"].astype(np.float32)
    for i, k in enumerate((42, 43, 44)): O[f"{s}_s{k}"] = z["oof"][:, i].astype(np.float32)
    R.append({"column": s, "kind": "blend", "split": "nested 5-fold, seeds 42/43/44", "what": what, "cv_auc": np.mean([auc(y, z["oof"][:, i]) for i in range(3)])})
O["id"], T["id"] = O.id.astype("int32"), T.id.astype("int32")
one = [n for n in M if n.startswith("own")]; ten = [n for n in M if n.startswith("ten")]; bl = ["blend_5fold", "blend_10fold", "blend_final"]
FILES = {"oof_5fold_a": one[:3], "oof_5fold_b": one[3:], "oof_10fold": ten, **{f"oof_{b}": [f"{b}_s{k}" for k in (42, 43, 44)] for b in bl}, "test_5fold": one, "test_10fold_and_blends": ten + bl}
for old in list(D.glob("*.gz")) + list(D.glob("*.parquet")): old.unlink()
for n, c in FILES.items():      # small files: the browser upload takes 10 MB at most
    d = O[["id", "fold"] + c] if n.startswith("oof") else T[["id"] + c]; d.to_parquet(D/f"{n}.parquet", index=False, compression="zstd", use_dictionary=False, column_encoding={"id": "DELTA_BINARY_PACKED", **{v: "BYTE_STREAM_SPLIT" for v in c}}); assert (D/f"{n}.parquet").stat().st_size < 10e6, n
R = pd.DataFrame(R); R.round(6).to_csv(D/"models.csv", index=False)
I = pd.read_csv(C.REP/"banks3_members.csv"); I = I[I.kept & ~I.member.str.contains("amanatar") & I.split.isin(["5fold", "10fold"])]
I[["member", "split", "auc"]].to_csv(D/"public_members.csv", index=False)
(D/"README.md").write_text(f"""# S6E12 predictions, Rayyan

- `oof_*.parquet`: {len(O)} train rows each: id, fold, one column per model
- `test_*.parquet`: {len(T)} test rows each: id, one column per model
- `models.csv`: what each column is, and its CV AUC
- `public_members.csv`: the {len(I)} public models inside our blends (names only)

All values are logits. `fold` is StratifiedKFold(5, shuffle=True, random_state=42) on train.csv order.

- `own_*` use that 5-fold split, so they can be stacked directly with yours.
- `ten_*` use a 10-fold split. Stack them apart from 5-fold models: mixing splits inflates CV.
- `blend_*` are second-level predictions. The three OOF columns are three stacking splits. Use them as the
  score to beat, not as inputs to another stack. `blend_final` scores {R.cv_auc.iloc[-1]:.6f}.
""")
# read back and check
def back(p):
    d = [pd.read_parquet(q) for q in sorted(D.glob(p))]; assert all((q.id.values == d[0].id.values).all() for q in d); return pd.concat([d[0]] + [q.drop(columns=["id", "fold"], errors="ignore") for q in d[1:]], axis=1)
o, t = back("oof_*.parquet"), back("test_*.parquet"); assert (o.id.values == ids).all() and (t.id.values == tid).all() and (o.fold.values == f).all() and not o.isna().any().any() and not t.isna().any().any()
for r in R.itertuples():
    a = auc(y, o[r.column]) if r.kind == "single model" else np.mean([auc(y, o[f"{r.column}_s{k}"]) for k in (42, 43, 44)]); assert abs(a - r.cv_auc) < 1e-6, r.column
q = pd.read_csv(C.SUB/"clean.csv"); print("blend_final against clean.csv, rank correlation", t.blend_final.corr(q.attrition, method="spearman")); print(R.to_string()); print("all checks passed", D)
