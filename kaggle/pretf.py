"""Transformer that first learns the rows without labels, then the label.   python pretf.py <gpu> <seed> [<fold> ...]
Our own code for the recipe Subodh Dahal describes in "S6E12 | Only My Own Models" (ideas credited there to Fritz Cremer
and Altan Sener). It reads the whole row at once.
  1. pretraining, all train and test rows, no labels: some columns are hidden and some swapped with another row's value;
     the net guesses the true values and says which columns were swapped. Done once per seed.
  2. stage 1, per fold: a few passes on the label, training folds only.
  3. stage 2, per fold: start again from the pretrained net; the unlabelled rows (held-out fold and test) also take part,
     with soft labels from models that never saw the held-out fold's labels: stage 1 of the same fold from every seed and,
     if attached, the same fold of gentf_big.
The number of passes is fixed in advance and nothing is chosen on the held-out fold."""
import os, sys, time, math
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
E = lambda k, d: type(d)(os.environ.get(k, d))
D, L, H, DROP = E("D", 256), E("L", 6), E("H", 8), E("DROP", .1)
PRE, PB, PLR, HIDE, SWAP = E("PRE", 100), E("PB", 2048), E("PLR", 2e-3), E("HIDE", .25), E("SWAP", .1)
FT, FB, FLR, FHIDE, WD = E("FT", 4), E("FB", 1024), E("FLR", 5e-4), E("FHIDE", .1), E("WD", .05)
ROWS, BUDGET_H, SEEDS = E("ROWS", 0), E("BUDGET_H", 10.5), [int(s) for s in E("SEEDS", "1 2").split()]
OUT = Path(E("OUT", "/kaggle/working")); IND = E("DATA", "/kaggle/input").split(":")
gpu, seed = sys.argv[1], int(sys.argv[2]); FOLDS = [int(a) for a in sys.argv[3:]] or list(range(5)); T0 = time.time()
dev = f"cuda:{gpu}" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; typ = dev.split(":")[0]
if typ == "cuda": torch.backends.cuda.matmul.allow_tf32 = True
amp = lambda: torch.autocast(typ, torch.float16, enabled=typ != "cpu")
say = lambda *a: print(f"[seed {seed}, {(time.time() - T0)/3600:.2f} h]", *a, flush=True)


def tokenise(a):
    """whole numbers and first decimals apart; income as its first three digits and the rest, by length"""
    T, col = [], []
    for j, c in enumerate(a):
        s = a[c]
        if s.dtype.kind == "f": r = (s*10).round().astype(int); p = [r//10, r % 10]
        elif s.dtype.kind in "iu" and s.nunique() > 500: b = np.where(s >= 10000, 100, 10); p = [s//b + 1000*(b == 100), s % b + 1000*(b == 100)]
        else: p = [s.astype(str)]
        T += p; col += [j]*len(p)
    out, base = [], 1                                                # 0 = hidden
    for s in T:
        s = pd.Series(np.asarray(s)); n = s.map(s.value_counts()); code = pd.factorize(s, sort=True)[0]; keep = np.unique(code[n >= 20])
        m = np.zeros(code.max() + 1, int); m[keep] = np.arange(1, len(keep) + 1); out.append(m[code] + base); base += len(keep) + 1   # m = 0: rare value
    return np.stack(out, 1).astype(np.int64), int(base), np.array(col)


class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D); s.q, s.o = nn.Linear(D, 3*D, bias=False), nn.Linear(D, D, bias=False)
        s.f = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D)); s.p = nn.Dropout(DROP)
    def forward(s, x):
        b, t, _ = x.shape; q, k, v = s.q(s.n1(x)).view(b, t, 3, H, D//H).permute(2, 0, 3, 1, 4)
        x = x + s.p(s.o(Fn.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, D)))
        return x + s.p(s.f(s.n2(x)))


class Net(nn.Module):
    def __init__(s, vocab, m):
        super().__init__(); s.e, s.pos = nn.Embedding(vocab, D), nn.Embedding(m + 1, D); s.b = nn.ModuleList(Block() for _ in range(L)); s.n = nn.LayerNorm(D)
        s.guess, s.spot = nn.Linear(D, vocab), nn.Linear(D, 1); s.add = nn.Embedding(vocab, 1); s.head = nn.Sequential(nn.Linear(2*D, D), nn.GELU(), nn.Dropout(DROP), nn.Linear(D, 1))
        for w in (s.e, s.pos): nn.init.normal_(w.weight, std=.02)
        nn.init.zeros_(s.add.weight); nn.init.zeros_(s.head[-1].weight); nn.init.constant_(s.head[-1].bias, -1.53)   # base rate 17.8%
    def body(s, x):
        h = torch.cat([s.pos.weight[-1].expand(len(x), 1, D), s.e(x) + s.pos.weight[:-1]], 1)
        for b in s.b: h = b(h)
        return s.n(h)
    def forward(s, x): h = s.body(x); return (s.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))[:, 0] + s.add(x).sum((1, 2))).float()


IN = next(p.parent for r in IND for p in Path(r).rglob("train.csv")); tr, te = pd.read_csv(IN/"train.csv"), pd.read_csv(IN/"test.csv")
if ROWS: tr, te = tr.iloc[:ROWS], te.iloc[:ROWS*3//7]
y = tr["attrition"]; y = (y.to_numpy() if y.dtype.kind in "biuf" else y.astype(str).str.lower().isin(["yes", "1", "true"]).to_numpy()).astype(np.int8); n = len(y)
f = np.empty(n, np.int8)
for i, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)): f[v] = i
X, vocab, col = tokenise(pd.concat([tr.drop(columns=["attrition", "id"]), te.drop(columns="id")], ignore_index=True))
X, col = torch.tensor(X, device=dev), torch.tensor(col, device=dev); N, m = X.shape; nc = int(col.max()) + 1; ar = torch.arange(m, device=dev)
say(f"{dev}, torch {torch.__version__}, {n} train, {N - n} test, {nc} columns, {m} tokens, vocab {vocab}")


def corrupt(x, hide, swap):
    r = torch.rand(len(x), nc, device=dev)[:, col]; other = X[torch.randint(N, (len(x), nc), device=dev)[:, col], ar]
    hid, sw = r < hide, (r >= hide) & (r < hide + swap); return torch.where(hid, 0, torch.where(sw, other, x)), hid, sw


def trainer(net, lr, steps, warm, slow=()):
    P = [(k, p) for k, p in net.named_parameters()]; g = [dict(params=[p for k, p in P if p.ndim > 1 and not k.startswith("add")], weight_decay=WD), dict(params=[p for k, p in P if p.ndim < 2 or k.startswith("add")], weight_decay=0)]
    opt = torch.optim.AdamW(g, lr=lr, betas=(.9, .98)); sc = torch.amp.GradScaler(typ, enabled=typ == "cuda"); P = [p for _, p in P]
    def step(loss, i):
        for q in opt.param_groups: q["lr"] = lr*min((i + 1)/warm, .5*(1 + math.cos(math.pi*min(1, i/steps))) + .003)
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(P, 1.); sc.step(opt); sc.update()
    return step


@torch.no_grad()
def follow(ema, net, i, top):
    d = min(top, (i + 1)/(i + 10)); Q, P = list(ema.parameters()), list(net.parameters()); torch._foreach_mul_(Q, d); torch._foreach_add_(Q, P, alpha=1 - d)


def twin(net): e = Net(vocab, m).to(dev); e.load_state_dict(net.state_dict()); return e.eval()


def pretrain():
    p = OUT/f"pretf{seed}.pt"; old = next((q for r in [str(OUT)] + IND for q in Path(r).rglob(p.name)), None); net = Net(vocab, m).to(dev)
    if old: net.load_state_dict(torch.load(old, map_location=dev)); say("pretrained net loaded from", old); return net
    if not PRE: return net
    ema = twin(net); per, epochs = N//PB, PRE; do = trainer(net, PLR, per*epochs, min(1000, per)); i = 0; ep = 0; t0 = time.time()
    while ep < epochs:
        idx = torch.randperm(N, device=dev); tot = torch.zeros(4, device=dev)
        for b in range(per):
            x = X[idx[b*PB:(b + 1)*PB]]; z, hid, sw = corrupt(x, HIDE, SWAP); w = hid | sw; ch = (z != x) & ~hid
            with amp(): h = net.body(z)[:, 1:]; g, s = net.guess(h[w]), net.spot(h[~hid])[:, 0]
            a, c = Fn.cross_entropy(g.float(), x[w]), Fn.binary_cross_entropy_with_logits(s.float(), ch[~hid].float()); do(a + 2*c, i); follow(ema, net, i, .9995); i += 1
            tot += torch.stack([a.detach().nan_to_num(99., 99.), c.detach().nan_to_num(99., 99.), (g.argmax(1) == x[w]).float().mean(), torch.ones((), device=dev)])
        ep += 1; t = tot.tolist()
        if ep == 1:                                                  # keep about 2.6 h for the label stages
            each = time.time() - t0; room = int((BUDGET_H - 2.6*(not ROWS))*3600/each)
            if room < epochs: epochs = max(5, room); do = trainer(net, PLR, per*epochs, min(1000, per))
            say(f"pretraining: {per} steps, {each/60:.1f} min per pass, {epochs} passes")
        if ep in (1, 2, 5) or ep % 10 == 0 or ep == epochs: say(f"  pass {ep}/{epochs}: guess loss {t[0]/t[3]:.4f}, right {t[2]/t[3]:.4f}, swap loss {t[1]/t[3]:.4f}"); assert all(torch.isfinite(q).all() for q in ema.parameters()), "training broke down"; torch.save({k: v.half() for k, v in ema.state_dict().items()}, p)
    return ema


def label(base, k, soft=None):
    """-> logits for the held-out fold and for test. soft: probabilities for all unlabelled rows, or None"""
    trn, un = np.flatnonzero(f != k), np.r_[np.flatnonzero(f == k), np.arange(n, N)]; rows = np.r_[trn, un] if soft is not None else trn
    t = torch.zeros(N, device=dev); t[torch.tensor(trn, device=dev)] = torch.tensor(y[trn].astype(np.float32), device=dev)
    if soft is not None: t[torch.tensor(un, device=dev)] = torch.tensor(soft.astype(np.float32), device=dev)
    torch.manual_seed(100*seed + k + 50*(soft is not None)); net = twin(base).train(); ema = twin(net); rows = torch.tensor(rows, device=dev); per = len(rows)//FB; do = trainer(net, FLR, per*FT, max(20, per//4)); i = 0
    for _ in range(FT):
        idx = rows[torch.randperm(len(rows), device=dev)]
        for b in range(per):
            j = idx[b*FB:(b + 1)*FB]; z = corrupt(X[j], FHIDE, 0.)[0] if FHIDE else X[j]
            with amp(): o = net(z)
            do(Fn.binary_cross_entropy_with_logits(o, t[j]), i); follow(ema, net, i, .998); i += 1
    with torch.no_grad(), amp(): p = torch.cat([ema(X[torch.tensor(un[q:q + 8192], device=dev)]) for q in range(0, len(un), 8192)]).cpu().numpy()
    assert np.isfinite(p).all(); nv = int((f == k).sum()); return p[:nv], p[nv:]


def put(name, k, v, t):
    q = OUT/f"{name}{seed}_pred_{k}.npz"; np.savez_compressed(OUT/f"tmp{seed}.npz", idx=np.flatnonzero(f == k), va=v, te=t, test_id=te["id"].to_numpy()); os.replace(OUT/f"tmp{seed}.npz", q)


def teacher(k):
    """soft labels for the held-out fold and test, from models trained without fold k's labels"""
    P, names = [], []
    for s in SEEDS:
        q = OUT/f"pretf{s}_pred_{k}.npz"
        while s != seed and not q.exists() and not (OUT/f"stopped{s}").exists() and (time.time() - T0)/3600 < BUDGET_H - 1.3: time.sleep(20)
        if q.exists(): z = np.load(q); P.append(np.r_[z["va"], z["te"]]); names.append(q.name)
    for q in sorted(q for r in IND for q in Path(r).rglob(f"gentf_big*_pred_{k}.npz")):
        z = np.load(q)
        if len(z["idx"]) == (f == k).sum() and len(z["te"]) == N - n and (z["idx"] == np.flatnonzero(f == k)).all(): P.append(np.r_[z["va"], z["te"]]); names.append(q.name)
    a = np.mean([(p - p.mean())/p.std() for p in P], 0); own = np.mean(P[:1], 0); a = a*own.std() + own.mean(); return 1/(1 + np.exp(-a)), names


if __name__ == "__main__":
    base = pretrain(); R1, R2 = np.full(n, np.nan), np.full(n, np.nan)
    for k in FOLDS: v, t = label(base, k); put("pretf", k, v, t); R1[f == k] = v; say(f"stage 1 fold {k}: AUC {roc_auc_score(y[f == k], v):.5f}")
    if E("STAGE2", 1):
        for k in FOLDS: s, who = teacher(k); v, t = label(base, k, s); put("pretfs", k, v, t); R2[f == k] = v; say(f"stage 2 fold {k}: AUC {roc_auc_score(y[f == k], v):.5f}, teacher {roc_auc_score(y[f == k], s[:(f == k).sum()]):.5f} from {who}")
    for a, R in (("stage 1", R1), ("stage 2", R2)):
        q = np.isfinite(R); q.any() and say(f"{a}: AUC over {q.sum()} rows {roc_auc_score(y[q], R[q]):.6f}")
