"""Bigger generative transformer for Kaggle's T4 x2. Same idea as src/gentf.py (label first, then the row token by
token; score = log P(row | leaves) - log P(row | stays)), with a wider and deeper net, eight column orders and averaged
weights. Test rows and the held-out fold are used without labels.   python gentf_big.py <gpu> <fold> [<fold> ...]"""
import os, sys, time, math
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
TEST = os.environ.get("REHEARSAL") == "1"; V = int(os.environ.get("VERSION", "1"))   # version 2: finer income tokens, eight new random orders, more dropout, longer
D, L, H, EPOCHS, B, LR, UNLAB, NORD, DROP = (48, 2, 4, 5, 256, 6e-3, .35, 8, 0.) if TEST else (256, 6, 8, 16, 1024, 1.5e-3, .35, 8, .1)
if V == 2 and not TEST: EPOCHS, DROP = 20, .15
BUDGET_H = float(os.environ.get("BUDGET_H", "7.5"))                  # whole run, so output is saved before the session limit
IN = next(p.parent for r in os.environ.get("DATA", "/kaggle/input").split(":") for p in Path(r).rglob("train.csv")); OUT = Path(os.environ.get("OUT", "/kaggle/working"))
gpu = sys.argv[1]; dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"; typ = dev.split(":")[0]; T0 = time.time()
if typ == "cuda": torch.backends.cuda.matmul.allow_tf32 = True
amp = lambda: torch.autocast(typ, torch.float16 if typ == "cuda" else torch.bfloat16)


def tokenise(a):
    T = {}
    for c in a:
        s = a[c]
        if s.dtype.kind == "f": r = (s*10).round().astype(int); T[c] = r//10; T[c + ".d"] = r % 10
        elif s.dtype.kind in "iu" and s.nunique() > 500 and V == 2: T[c] = s//1000; T[c + ".d"] = s % 1000//50
        elif s.dtype.kind in "iu" and s.nunique() > 500: T[c] = s//200
        else: T[c] = s.astype(str)
    out, base = [], 3                                               # 0 stays, 1 leaves, 2 unknown
    for s in T.values():
        s = pd.Series(np.asarray(s)); n = s.map(s.value_counts()); code = pd.factorize(s.where(n >= 30, s.mode()[0]), sort=True)[0]
        out.append(code + base); base += code.max() + 1
    return np.stack(out, 1).astype(np.int64), int(base), list(T)


def orders(names):
    main = ["engagement_score", "burnout_score", "work_life_balance_score", "overtime_hours_per_week", "manager_support_score", "stock_option_level", "monthly_income"]
    cols = [n for n in names if not n.endswith(".d")]; first = [c for c in main if c in cols] + [c for c in cols if c not in main]
    ex = lambda cs: [names.index(x) for c in cs for x in (c, c + ".d") if x in names]; r = np.random.default_rng(6 + V)
    if V == 2: return torch.tensor([ex(list(r.permutation(cols))) for _ in range(NORD)])
    return torch.tensor([ex(cols), ex(cols[::-1]), ex(first), ex(first[::-1])] + [ex(list(r.permutation(cols))) for _ in range(NORD - 4)])


class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D); s.q, s.o = nn.Linear(D, 3*D, bias=False), nn.Linear(D, D, bias=False)
        s.f = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D)); s.p = nn.Dropout(DROP)
    def forward(s, x):
        b, t, _ = x.shape; q, k, v = s.q(s.n1(x)).view(b, t, 3, H, D//H).permute(2, 0, 3, 1, 4)
        x = x + s.p(s.o(Fn.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, D)))
        return x + s.p(s.f(s.n2(x)))


class Gen(nn.Module):
    def __init__(s, vocab, m, ords):
        super().__init__(); s.register_buffer("ords", ords); s.e = nn.Embedding(vocab, D); s.nxt = nn.Embedding(m, D); s.od = nn.Embedding(len(ords), D)
        s.b = nn.ModuleList(Block() for _ in range(L)); s.n = nn.LayerNorm(D); s.out = nn.Linear(D, vocab)
        for w in (s.e, s.nxt, s.od): nn.init.normal_(w.weight, std=.02)
    def forward(s, lab, x, o):
        p = s.ords[o]; x = x[:, p]; h = s.e(torch.cat([lab[:, None], x[:, :-1]], 1)) + s.nxt(p) + s.od.weight[o]
        for b in s.b: h = b(h)
        return Fn.cross_entropy(s.out(s.n(h)).float().flatten(0, 1), x.flatten(), reduction="none").view(x.shape)


tr, te = pd.read_csv(IN / "train.csv"), pd.read_csv(IN / "test.csv")
if TEST: tr, te = tr.iloc[:int(os.environ.get("ROWS", 40000))], te.iloc[:4000]
y = tr["attrition"]; y = (y.to_numpy() if y.dtype.kind in "biuf" else y.astype(str).str.lower().isin(["yes", "1", "true"]).to_numpy()).astype(np.int8); n = len(y)
f = np.empty(n, np.int8)
for i, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)): f[v] = i
X, vocab, names = tokenise(pd.concat([tr.drop(columns=["attrition", "id"]), te.drop(columns="id")], ignore_index=True)); X = torch.tensor(X, device=dev); ords = orders(names)
print(f"gpu {gpu}: {dev}, torch {torch.__version__}, {n} train, {len(te)} test, base rate {y.mean():.4f}, {X.shape[1]} tokens, vocab {vocab}", flush=True)


def run(k, left):
    """left = folds still to do on this GPU, counting this one; epochs shrink if the clock would run out"""
    lab = torch.full((len(X),), 2, device=dev); trn = np.flatnonzero(f != k); lab[torch.tensor(trn, device=dev)] = torch.tensor(y[trn].astype(np.int64), device=dev)
    un = np.r_[np.flatnonzero(f == k), np.arange(n, len(X))]; rng = np.random.default_rng(1000*V + k); torch.manual_seed(1000*V + k)
    net = Gen(vocab, X.shape[1], ords).to(dev); ema = Gen(vocab, X.shape[1], ords).to(dev); ema.load_state_dict(net.state_dict()); ema.eval()
    P, Q = list(net.parameters()), list(ema.parameters()); per = (len(trn) + int(UNLAB*len(un)))//B
    opt = torch.optim.AdamW([dict(params=[p for p in P if p.ndim > 1], weight_decay=.05), dict(params=[p for p in P if p.ndim < 2], weight_decay=0)], lr=LR, betas=(.9, .98))
    sc = torch.amp.GradScaler(typ, enabled=typ == "cuda"); epochs = EPOCHS; step = 0; va = torch.tensor(np.flatnonzero(f == k), device=dev); t0 = time.time()

    @torch.no_grad()
    def score(ix, bs=4096):
        r = np.zeros((len(ix), X.shape[1]), np.float32)
        for i in range(0, len(ix), bs):
            x = X[ix[i:i + bs]]; z = 0
            for o in range(len(ords)):
                with amp(): a, b = (ema(torch.full((len(x),), c, device=dev), x, o) for c in (0, 1))
                z = z + (a - b)[:, torch.argsort(ema.ords[o])]/len(ords)
            r[i:i + bs] = z.cpu().numpy()
        return r
    ep = 0
    while ep < epochs:
        idx = torch.tensor(rng.permutation(np.r_[trn, rng.choice(un, int(UNLAB*len(un)), replace=False)]), device=dev); tot = torch.zeros((), device=dev)
        for i in range(per):
            lr = LR*min((step + 1)/min(800, epochs*per//10 + 1), .5*(1 + math.cos(math.pi*min(1, step/(epochs*per)))) + .005)
            for g in opt.param_groups: g["lr"] = lr
            j = idx[i*B:(i + 1)*B]
            with amp(): loss = net(lab[j], X[j], int(rng.integers(len(ords)))).sum(1).mean()
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(P, 1.); sc.step(opt); sc.update(); tot += loss.detach(); step += 1
            with torch.no_grad(): d = min(.999, step/(step + 10)); torch._foreach_mul_(Q, d); torch._foreach_add_(Q, P, alpha=1 - d)
        ep += 1; q = va[::8]; m = score(q); mins = (time.time() - t0)/60
        if ep == 1:
            room = (BUDGET_H*3600 - (time.time() - T0) + (time.time() - t0))/left - 25*60*(not TEST); epochs = int(max(4, min(EPOCHS, room//(time.time() - t0))))
            print(f"fold {k}: {per} steps per epoch, {mins:.1f} min per epoch, running {epochs} epochs", flush=True)
        print(f"  fold {k} epoch {ep}/{epochs} loss {tot.item()/per:.4f} | AUC on 1/8 of held-out fold {roc_auc_score(y[q.cpu().numpy()], m.sum(1)):.5f} ({mins:.0f} min)", flush=True)
    v, t = score(va), score(torch.arange(n, len(X), device=dev)); assert np.isfinite(v).all() and np.isfinite(t).all()
    np.savez_compressed(OUT / f"gentf_big{V if V > 1 else ''}_pred_{k}.npz", idx=va.cpu().numpy(), va=v.sum(1), te=t.sum(1), test_id=te["id"].to_numpy())
    print(f"fold {k} done: AUC {roc_auc_score(y[f == k], v.sum(1)):.5f}, {(time.time() - T0)/3600:.2f} h so far", flush=True)


ks = [int(a) for a in sys.argv[2:]]
for i, k in enumerate(ks): run(k, len(ks) - i)
