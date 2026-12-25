"""Plan step 1. Two questions, answered on rows no model involved has seen.
  python src/more_data.py fit lgb | fit nn     train and cache everything (resumable)
  python src/more_data.py teach                train the students
  python src/more_data.py report
For each of three outer folds H, with D = the other rows:
  A. MORE ROWS   five models on 80% of D each, averaged (how our test predictions are made today) against
                 five models on ALL of D, averaged. Also a curve at 25, 50, 75 and 100% of D.
  B. TEACHING    a teacher blend (lgb + nn) built only from D gives soft targets for D (held-out predictions), H and
                 the test rows. A student network learns from those. Clean: no label from H is used anywhere.
                 "Leaky" student: the same, but its targets come from the ordinary 5-fold predictions, whose models
                 did see H's labels. That is what teaching from our real 313-model blend would be like.
Rule, fixed before any result. A helps if the gain is above 2 paired DeLong standard errors on the three folds
together and positive on each. B helps if teacher + student beats the teacher by the same rule, clean version only."""
import sys, time
import numpy as np, scipy.sparse as sp
import common as C, train as T
from check_new import gain
from joblib import Parallel, delayed

OUTER = (0, 1, 2); BASE = T.f.copy(); y = T.y; DIR = C.OUT / "cache/md"; DIR.mkdir(parents=True, exist_ok=True); n = len(y)


def one(A, yt, i, inner): return T.fit_glm(A[inner != i], yt[inner != i])


def glm_fold(k):
    """train.glm_fold without its cache and with the five inner fits side by side"""
    tr = T.f != k; yt = y[tr]; inner = C.folds(yt, seed=100 + k); A, V, E = T.onehot(T.tok_tr[tr]), T.onehot(T.tok_tr[~tr]), T.onehot(T.tok_te)
    W = Parallel(n_jobs=3)(delayed(one)(A, yt, i, inner) for i in range(C.K)); m = np.empty(len(yt))
    for i, w in enumerate(W): m[inner == i] = A[inner == i] @ w[1:] + w[0]
    w = np.mean(W, 0); return m, V @ w[1:] + w[0], E @ w[1:] + w[0]


T.glm_fold = glm_fold


def fit(model, tag, use, r):
    """train on the rows in `use`; r only changes the random parts. -> scores for every other row (NaN on `use`), test"""
    p = DIR / f"{model}_{tag}.npz"
    if not p.exists():
        t = time.time(); T.f = np.where(use, -1, r); va, te = T.MODELS[model](r)
        a = np.full(n, np.nan, np.float32); a[~use] = va; np.savez(p, a=a, te=np.asarray(te, np.float32)); print(f"{model} {tag}: {use.sum()} rows, {time.time() - t:.0f}s", flush=True)
    z = np.load(p); return z["a"], z["te"]


def inner_split(k):
    g = np.full(n, -1); D = BASE != k; g[D] = C.folds(y[D], seed=500 + k); return D, g


def today(model, k):
    D, g = inner_split(k); return [fit(model, f"o{k}_in{i}", D & (g != i), i) for i in range(C.K)]


def full(model, k):
    D, _ = inner_split(k); return [fit(model, f"o{k}_all{r}", D, r) for r in range(C.K)]


def curve(model, k):
    D, _ = inner_split(k); u = np.random.default_rng(k).random(n); return [fit(model, f"o{k}_c{q}", D & (u < q/100), 0) for q in (25, 50, 75)]


def teacher(k):
    """-> soft logits for all train rows and test rows, using labels from D only"""
    D, g = inner_split(k); H = ~D; S, E = [], []
    for m in ("lgb", "nn"):
        r = today(m, k); s = np.empty(n)
        for i in range(C.K): s[g == i] = r[i][0][g == i]
        s[H] = np.mean([a[H] for a, _ in r], 0); S.append(s); E.append(np.mean([e for _, e in r], 0))
    w = T.fit_glm(sp.csr_matrix(np.stack(S, 1)[D]), y[D], 1.)
    return np.stack(S, 1) @ w[1:] + w[0], np.stack(E, 1) @ w[1:] + w[0]


def student(k, kind):
    """the nn from train.py, larger, on train + test rows; target = the teacher's probability"""
    p = DIR / f"student_{kind}_{k}.npy"
    if p.exists(): return np.load(p)
    import torch, torch.nn as nn_
    t0 = time.time(); s, e = teacher(k)
    if kind == "leaky":                                               # ordinary 5-fold predictions on D: their models saw H's labels
        L = np.stack([np.load(C.OOF / f"own_{m}_oof.npy") for m in ("lgb", "nn")], 1); D = BASE != k
        w = T.fit_glm(sp.csr_matrix(L[D]), y[D], 1.); s = np.where(D, L @ w[1:] + w[0], s)
    q = torch.sigmoid(torch.tensor(np.r_[s, e], dtype=torch.float32)); X = np.vstack([T.num_tr, T.num_te]); X = (X - X.mean(0))/(X.std(0) + 1e-6)
    dev = "mps"; X = torch.tensor(X, dtype=torch.float32, device=dev); Z = torch.tensor((np.vstack([T.tok_tr, T.tok_te]) + T.off).astype(np.int64), device=dev); q = q.to(dev)
    use = torch.arange(len(q), device=dev)
    d, m, nT = 12, X.shape[1], Z.shape[1]
    class Net(nn_.Module):
        def __init__(s_):
            super().__init__(); s_.emb = nn_.Embedding(int(T.cards.sum()), d); nn_.init.normal_(s_.emb.weight, std=.05); s_.lin = nn_.Embedding(int(T.cards.sum()), 1); nn_.init.zeros_(s_.lin.weight)
            s_.fr = nn_.Parameter(torch.randn(m, 8)*.3); s_.pl = nn_.Parameter(torch.randn(m, 16, 6)*.2); h = 512
            s_.mlp = nn_.Sequential(nn_.Linear(nT*d + m*7, h), nn_.LayerNorm(h), nn_.SiLU(), nn_.Dropout(.05), nn_.Linear(h, h), nn_.LayerNorm(h), nn_.SiLU(), nn_.Dropout(.05), nn_.Linear(h, 1))
        def forward(s_, x, t):
            a = x[..., None]*s_.fr*6.2832; v = torch.einsum("bmf,mfd->bmd", torch.cat([a.sin(), a.cos()], -1), s_.pl)
            return (s_.mlp(torch.cat([s_.emb(t).flatten(1), x, v.flatten(1)], 1)) + s_.lin(t).sum(1)).squeeze(1)
    out = 0; S, EP, B = (1, 3, 256) if C.SMOKE else (2, 12, 2048)
    for r in range(S):
        torch.manual_seed(77 + r); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.01); N = len(use); st = N//B
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EP*st, pct_start=.15); lf = nn_.BCEWithLogitsLoss()
        for _ in range(EP):
            o = use[torch.randperm(N, device=dev)]
            for i in range(st):
                j = o[i*B:(i + 1)*B]; opt.zero_grad(); lf(net(X[j], Z[j]), q[j]).backward(); nn_.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        net.eval()
        with torch.no_grad(): out = out + torch.cat([net(X[i:i + 16384], Z[i:i + 16384]) for i in range(0, n, 16384)])[:n].cpu().numpy()/S
    np.save(p, out); H = BASE == k; print(f"student {kind} outer {k}: teacher {C.roc_auc_score(y[H], s[H]):.5f} student {C.roc_auc_score(y[H], out[H]):.5f} ({time.time() - t0:.0f}s)", flush=True); return out


def verdict(name, new, old):
    """new, old: one score vector per outer fold"""
    r = [gain(y[BASE == k], a, b) for k, a, b in zip(OUTER, new, old)]; g = np.array([a for a, _ in r]); se = np.sqrt(sum(b*b for _, b in r))/len(r)
    print(f"{name:52s} gain {g.mean():+.6f} (se {se:.6f}, {g.mean()/se:+.1f}) | folds {' '.join(f'{a:+.6f}' for a in g)} | {'HELPS' if g.min() > 0 and g.mean() > 2*se else 'no real gain'}", flush=True)


def report():
    auc = lambda k, s: C.roc_auc_score(y[BASE == k], s)
    for m in ("lgb", "nn"):
        a = [np.mean([z[0][BASE == k] for z in today(m, k)], 0) for k in OUTER]; b = [np.mean([z[0][BASE == k] for z in full(m, k)], 0) for k in OUTER]; s1 = [full(m, k)[0][0][BASE == k] for k in OUTER]
        c = [[auc(k, z[0][BASE == k]) for z in curve(m, k)] for k in OUTER]; c = np.r_[np.mean(c, 0), np.mean([auc(k, v) for k, v in zip(OUTER, s1)])]
        print(f"\nA. {m}: one model on 25, 50, 75, 100% of the rows: {' '.join(f'{v:.5f}' for v in c)} | five averaged: at 80% {np.mean([auc(k, v) for k, v in zip(OUTER, a)]):.5f}, at 100% {np.mean([auc(k, v) for k, v in zip(OUTER, b)]):.5f}")
        verdict(f"A. {m}, all rows against 80% five times", b, a)
    t = [teacher(k)[0][BASE == k] for k in OUTER]; sg = lambda v: (v - v.mean())/v.std(); print(f"\nB. teacher alone {np.mean([auc(k, v) for k, v in zip(OUTER, t)]):.5f}")
    for kind in ("clean", "leaky"):
        s = [student(k, kind)[BASE == k] for k in OUTER]; print(f"B. {kind} student alone {np.mean([auc(k, v) for k, v in zip(OUTER, s)]):.5f}")
        verdict(f"B. {kind} student against teacher", s, t); verdict(f"B. teacher + {kind} student against teacher", [sg(a) + sg(b) for a, b in zip(s, t)], t)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        for k in OUTER: today(sys.argv[2], k); full(sys.argv[2], k)
        for k in OUTER: curve(sys.argv[2], k)
    elif sys.argv[1] == "teach": [student(k, kind) for kind in ("clean", "leaky") for k in OUTER]
    else: report()
