"""Collect the public OOF/test prediction banks into two aligned matrices.
Rules: predictions only (label columns are never read), no stacks/blends, no members
early-stopped on the scored fold, no shuffled controls, no public-leaderboard-tuned files."""
import re, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
import common as C
B = C.ROOT / "data/banks"; NTR, NTE = 699689, 299867
SKIP = re.compile(r"(^id$|^fold|attrition|earlystop|shuffled|stack|blend|_surp|nested|_wllr|tree_anchor|_v1[0-9]|_v20_|_v20$|v16_|test_prob|target|nonneg|9fam|_moe|incumbent|^hyp_|tokllr|by_field)", re.I)


def norm(p):
    """Any monotone-scaled prediction -> float32 log-odds."""
    p = np.asarray(p, np.float64).ravel(); assert np.isfinite(p).all()
    if p.min() >= 0 and p.max() <= 1: p = np.clip(p, 1e-6, 1 - 1e-6); p = np.log(p / (1 - p))
    return p.astype(np.float32)


def frame(path, ids0):
    cols = pq.ParquetFile(path).schema.names if path.suffix == ".parquet" else list(pd.read_csv(path, nrows=0))
    use = [c for c in cols if not SKIP.search(c)]; want = (["id"] if "id" in cols else []) + use
    d = pd.read_parquet(path, columns=want) if path.suffix == ".parquet" else pd.read_csv(path, usecols=want)
    if "id" in d: assert (d["id"].to_numpy() == np.arange(ids0, ids0 + len(d))).all(), f"row order {path}"
    return d[use]


def pairs():
    g = lambda s: next(B.glob(s + "*"))
    for tag, d, o, t in [("georgy", g("georgy"), "oof.parquet", "test.parquet"), ("georgylab", g("georgy"), "lab_oof.parquet", "lab_test.parquet"),
                         ("dimitrios", g("dimitrios"), "oof_predictions.parquet", "test_predictions.parquet"), ("subodh", g("subodh"), "oof.parquet", "test.parquet"),
                         ("next2060", g("next2060__s6e12-next"), "oof.csv", "test.csv"), ("judge", g("next2060__s6e12-oof"), "base_oof.csv", "base_test.csv"),
                         ("vedant", g("vedant"), "gpt2_oof.parquet", "gpt2_test.parquet")]:
        a, b = frame(d / o, 0), frame(d / t, NTR)
        for c in a.columns.intersection(b.columns): yield f"{tag}:{c}", a[c], b[c]
    for tag in ("superduper", "samets", "jinusun", "areebbb", "megayak"):
        for o in sorted(g(tag).glob("*.npy")):
            n = o.name
            if "oof" not in n or SKIP.search(n): continue
            t = o.with_name(n.replace("oof_", "foldavg_" if tag == "megayak" else "test_") if n.startswith("oof_") else n.replace("_oof", "_test"))
            if t.exists(): yield f"{tag}:{o.stem}", np.load(o), np.load(t)


def pairs2():
    """Second batch, kept separate so it can be tested as a group."""
    B2 = C.ROOT / "data/banks2"; g = lambda s: next(B2.glob(s + "*"))
    for d in sorted(B2.iterdir()):
        for o in sorted(d.glob("*.npy")):
            n = o.name
            if "oof" not in n or SKIP.search(o.stem): continue
            t = o.with_name(n.replace("oof_", "test_") if n.startswith("oof_") else n.replace("_oof", "_test"))
            if t.exists(): yield f"{d.name.split('__')[0]}:{o.stem}", np.load(o), np.load(t)
    m = g("manmandeai") / "S6E12-Dataset"
    for tag, o, t in [("manman", m / "oof/predictions.parquet", m / "test/predictions.parquet"),
                      ("aphor", g("aphor") / "oof.parquet", g("aphor") / "test.parquet"),
                      ("zhurunda", g("zhurunda") / "oof_predictions.parquet", g("zhurunda") / "test_predictions.parquet"),
                      ("sanikamal", g("sanikamal") / "oof_predictions_v2.csv", g("sanikamal") / "test_logits_v2.csv")]:
        a, b = frame(o, 0), frame(t, NTR)
        for c in a.columns.intersection(b.columns): yield f"{tag}:{c}", a[c], b[c]
    for o in sorted(g("noir1112").glob("oof_*.csv")):
        if SKIP.search(o.stem): continue
        yield f"noir:{o.stem}", frame(o, 0)["pred"], frame(o.with_name(o.name.replace("oof_", "test_")), NTR)["pred"]


if __name__ == "__main__":
    names, A, T = [], [], []
    for n, a, t in [*pairs(), *(pairs2() if (C.ROOT / 'data/banks2').exists() else [])]:
        a, t = np.asarray(a), np.asarray(t)
        if a.ndim != 1 or len(a) != NTR or len(t) != NTE: print("skip shape", n, a.shape, t.shape); continue
        a, t = norm(a), norm(t)
        gap = abs(a.mean() - t.mean()) / a.std()
        if gap > .05 or not .9 < t.std() / a.std() < 1.1: print(f"skip OOF/test mismatch {n} shift {gap:.3f} sd ratio {t.std()/a.std():.3f}"); continue
        names.append(n); A.append(a); T.append(t)
    A, T = np.stack(A, 1), np.stack(T, 1)
    Z = A[::7]; R = np.corrcoef(Z, rowvar=False); keep = []
    for j in range(len(names)):                                   # drop near copies
        if all(R[j, i] < .9998 for i in keep): keep.append(j)
    print(f"{len(names)} usable members, {len(keep)} after removing near-copies")
    np.save(C.ROOT / "oof/bank_oof.npy", A[:, keep]); np.save(C.ROOT / "oof/bank_test.npy", T[:, keep])
    (C.ROOT / "oof/bank_names.json").write_text(json.dumps([names[j] for j in keep], indent=0))
