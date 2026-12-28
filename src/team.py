"""Do Will's 252 models improve clean.csv?   python src/team.py <folder with Will's files>
Fixed on 29 Dec, before the files were opened. Two groups join our 5-fold group (new5), which is then averaged with
the 10-fold group as in clean.csv:
  core   every type except the interaction logistic models, their replicas and the boosters built on them
  all    all 252 models
Those logistic models were designed on folds 0-3 and Will's own check showed them 0.00085 worse on fold 4, so nested CV
can flatter them. Rule for a group to PASS, all of:
  1. better than clean.csv on all three stacking splits   2. by more than 2 paired DeLong standard errors
  3. by at least 0.00003                                  4. by more than the same models with rows shuffled inside folds
  5. better on the rows of fold 4 alone, on all three splits
If both pass, "all" is used only when it is also ahead of core on fold 4 on all three splits.
Nothing here looks at the leaderboard."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import common as C
D = Path(sys.argv[1]); _, y, _, ids, tid = C.load(); f = C.folds(y); auc = C.roc_auc_score
LOGISTIC = {"Interaction logistic", "Replica logistic", "Offset boosters"}


def read():
    p = C.OOF/"will.npz"
    if not p.exists():
        h = json.loads((D/"sha256.json").read_text()); h = h.get("files", h); n = 0
        for k, v in h.items():
            v = v.get("sha256") if isinstance(v, dict) else v
            if (D/k).exists() and isinstance(v, str) and len(v) == 64: assert hashlib.sha256((D/k).read_bytes()).hexdigest() == v, k; n += 1
        print(f"{n} files match Will's SHA-256 list"); O, T, N = [], [], []
        for o in sorted(D.glob("oof_5fold_*.parquet")):
            a, b = pd.read_parquet(o), pd.read_parquet(D/o.name.replace("oof", "test")); c = [x for x in a.columns if x not in ("id", "fold")]
            assert (a.id.values == ids).all() and (a.fold.values == f).all() and (b.id.values == tid).all() and c == [x for x in b.columns if x != "id"], o.name
            lo = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7)/(1 - np.clip(q, 1e-7, 1 - 1e-7))).astype(np.float32); O.append(lo(a[c].to_numpy(np.float64))); T.append(lo(b[c].to_numpy(np.float64))); N += c
        O, T = np.hstack(O), np.hstack(T); assert np.isfinite(O).all() and np.isfinite(T).all() and len(set(N)) == len(N); np.savez(p, oof=O, test=T, names=np.array(N))
    z = np.load(p); return z["oof"], z["test"], z["names"].astype(str)


if __name__ == "__main__":
    t0 = time.time(); O, T, N = read(); g = pd.read_csv(D/"models.csv"); print(g.columns.tolist(), O.shape, T.shape)
    r = pd.DataFrame({"model": N, "folds0_3": [np.mean([auc(y[f == k], O[f == k, j]) for k in range(4)]) for j in range(len(N))], "fold4": [auc(y[f == 4], O[f == 4, j]) for j in range(len(N))], "shift": (T.mean(0) - O.mean(0))/O.std(0), "spread": T.std(0)/O.std(0)})
    r.to_csv(C.REP/"will_members.csv", index=False); print(r.sort_values("folds0_3", ascending=False).head(12).to_string(index=False)); print("odd test columns:", r[(r["shift"].abs() > .03) | ((r.spread - 1).abs() > .08)].to_string(index=False)); print(f"{time.time() - t0:.0f}s")
    if len(sys.argv) > 2 and sys.argv[2] == "check": sys.exit()
    import stack3 as Q
    from pretf_check_pair import pair
    key = next(c for c in ("model", "name", "pair", "column") if c in g.columns); typ = next(c for c in ("group", "type", "family_group", "family") if c in g.columns); G = g.set_index(key)[typ].reindex(N); assert G.notna().all()
    core = ~G.isin(LOGISTIC).to_numpy(); print("types:", G.value_counts().to_dict(), "| core", core.sum()); assert (~core).sum() > 50, "the logistic models were not recognised"
    A, B = np.hstack([Q.oa, Q.A[:, Q.five]]), np.hstack([Q.ob, Q.B[:, Q.five]]); ten = Q.run("ten", None, None); P0 = np.load(C.OOF/"s3/pair.npz")["oof"]; rng = np.random.default_rng(0); S = O.copy(); F4 = f == 4; R = {}
    for k in range(C.K): i = np.flatnonzero(f == k); S[i] = O[rng.permutation(i)]
    for name, m in (("core", core), ("all", np.ones(len(N), bool))):
        a = Q.run(f"team_{name}", np.hstack([A, O[:, m]]), np.hstack([B, T[:, m]])); P, Pt = pair(a, ten)
        c = Q.run(f"team_{name}_shuf", np.hstack([A, S[:, m]]), np.hstack([B, T[:, m]])); g0 = Q.verdict(pair(c, ten)[0], P0, f"{name} shuffled", "clean.csv")
        q = [Q.gain(y, P[:, i], P0[:, i]) for i in range(3)]; q4 = [Q.gain(y[F4], P[F4, i], P0[F4, i]) for i in range(3)]; g1 = Q.verdict(P, P0, name, "clean.csv")
        ok = [min(v[0] for v in q) > 0, g1 > 2*np.mean([v[1] for v in q]), g1 >= 3e-5, g1 > max(g0, 0), min(v[0] for v in q4) > 0]; R[name] = (P, Pt, all(ok))
        print(f"=== {name}: nested CV {np.mean([auc(y, P[:, i]) for i in range(3)]):.6f} (clean {np.mean([auc(y, P0[:, i]) for i in range(3)]):.6f}) | gain {g1:+.6f} | fold 4 {np.mean([auc(y[F4], P[F4, i]) for i in range(3)]):.6f} (clean {np.mean([auc(y[F4], P0[F4, i]) for i in range(3)]):.6f}), gain {np.mean([v[0] for v in q4]):+.6f} se {np.mean([v[1] for v in q4]):.6f} | checks {ok} | {'PASS' if all(ok) else 'NO REAL GAIN'} | {time.time() - t0:.0f}s", flush=True)
        np.savez(C.OOF/f"s3/teampair_{name}.npz", oof=P, test=Pt)
    ahead = all(auc(y[F4], R["all"][0][F4, i]) > auc(y[F4], R["core"][0][F4, i]) for i in range(3)); w = "all" if R["all"][2] and (ahead or not R["core"][2]) else "core" if R["core"][2] else None
    print("all ahead of core on fold 4 on every split:", ahead, "| CHOSEN:", w)
    if w: pd.DataFrame({"id": tid, C.TARGET: 1/(1 + np.exp(-R[w][1]))}).to_csv(C.SUB/"team.csv", index=False); print("wrote submissions/team.csv")
