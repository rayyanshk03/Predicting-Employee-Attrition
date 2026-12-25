"""Generative transformer: reads the label first, then predicts the row one token at a time.
Score = log P(row | leaves) - log P(row | stays), averaged over several column orders.
Twist: test rows and the held-out fold join training with an "unknown" label token, so the model
also learns how rows look without ever seeing their labels.
Usage: python src/gentf.py [fold ...] | python src/gentf.py bench     Checkpoints every epoch; re-run to resume."""
import sys, time, math
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
import common as C
D, L, H, EPOCHS, B, LR, UNLAB, NORD = 192, 4, 6, 14, 1024, 2e-3, .35, 4
dev = "mps" if torch.backends.mps.is_available() else "cpu"
CACHE = C.OUT / "cache"; CACHE.mkdir(exist_ok=True)


def tokenise(a):
    """One-decimal columns become a whole-number token and a decimal token; income keeps its leading digits."""
    T = {}
    for c in a:
        s = a[c]
        if s.dtype.kind == "f": r = (s*10).round().astype(int); T[c] = r//10; T[c + ".d"] = r % 10
        elif s.dtype.kind in "iu" and s.nunique() > 500: T[c] = s//200
        else: T[c] = s.astype(str)
    out, base = [], 3                                               # 0 stays, 1 leaves, 2 unknown
    for s in T.values():
        s = pd.Series(np.asarray(s)); n = s.map(s.value_counts()); code = pd.factorize(s.where(n >= 30, s.mode()[0]), sort=True)[0]
        out.append(code + base); base += code.max() + 1
    return np.stack(out, 1).astype(np.int64), base, list(T)


def orders(names):
    """CSV order, reversed, strongest drivers first, strongest drivers last (decimals stay after their whole number)."""
    main = ["engagement_score", "burnout_score", "work_life_balance_score", "overtime_hours_per_week", "manager_support_score", "stock_option_level", "monthly_income"]
    cols = [n for n in names if not n.endswith(".d")]; first = [c for c in main if c in cols] + [c for c in cols if c not in main]
    ex = lambda cs: [names.index(x) for c in cs for x in (c, c + ".d") if x in names]
    return torch.tensor([ex(cols), ex(cols[::-1]), ex(first), ex(first[::-1])][:NORD])


class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D); s.q, s.o = nn.Linear(D, 3*D, bias=False), nn.Linear(D, D, bias=False)
        s.f = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D)); s.p = nn.Dropout(.1)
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
        """per-token negative log-likelihood, in the order used"""
        p = s.ords[o]; x = x[:, p]; h = s.e(torch.cat([lab[:, None], x[:, :-1]], 1)) + s.nxt(p) + s.od.weight[o]
        for b in s.b: h = b(h)
        return Fn.cross_entropy(s.out(s.n(h)).float().flatten(0, 1), x.flatten(), reduction="none").view(x.shape)


def run(k, seed=0, bench=False):
    Xtr, y, Xte, _, _ = C.load(); f = C.folds(y); X, vocab, names = tokenise(pd.concat([Xtr, Xte], ignore_index=True)); n = len(y)
    X = torch.tensor(X, device=dev); lab = torch.full((len(X),), 2, device=dev); tr = np.flatnonzero(f != k); lab[torch.tensor(tr, device=dev)] = torch.tensor(y[tr].astype(np.int64), device=dev)
    un = np.r_[np.flatnonzero(f == k), np.arange(n, len(X))]; rng = np.random.default_rng(100*k + seed); torch.manual_seed(100*k + seed)
    net = Gen(vocab, X.shape[1], orders(names)).to(dev); per = (len(tr) + int(UNLAB*len(un)))//B; total = EPOCHS*per
    dec = [p for p in net.parameters() if p.ndim > 1]; opt = torch.optim.AdamW([dict(params=dec, weight_decay=.05), dict(params=[p for p in net.parameters() if p.ndim < 2], weight_decay=0)], lr=LR, betas=(.9, .98))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1)/500, .5*(1 + math.cos(math.pi*min(1, i/total))) + .005)); ck = CACHE / f"gentf_{k}_{seed}.pt"; ep0 = 0
    if ck.exists() and not bench: z = torch.load(ck, map_location=dev, weights_only=False); net.load_state_dict(z["net"]); opt.load_state_dict(z["opt"]); sch.load_state_dict(z["sch"]); ep0, rng = z["ep"], z["rng"]
    print(f"fold {k}: {X.shape[1]} tokens, vocab {vocab}, {per} steps/epoch, start epoch {ep0}", flush=True) if ep0 == 0 or bench else None
    va = torch.tensor(np.flatnonzero(f == k), device=dev)

    @torch.no_grad()
    def score(ix):
        net.eval(); r = np.zeros((len(ix), X.shape[1]), np.float32)
        for i in range(0, len(ix), 4096):
            x = X[ix[i:i + 4096]]; z = 0
            for o in range(len(net.ords)):
                with torch.autocast(dev, torch.bfloat16): a, b = (net(torch.full((len(x),), c, device=dev), x, o) for c in (0, 1))
                z = z + (a - b)[:, torch.argsort(net.ords[o])]/len(net.ords)
            r[i:i + 4096] = z.cpu().numpy()
        net.train(); return r                                        # per-field evidence, sums to the log-likelihood ratio
    for ep in range(ep0, EPOCHS):
        idx = torch.tensor(rng.permutation(np.r_[tr, rng.choice(un, int(UNLAB*len(un)), replace=False)]), device=dev); t = time.time(); tot = 0.
        for i in range(per):
            j = idx[i*B:(i + 1)*B]
            with torch.autocast(dev, torch.bfloat16): loss = net(lab[j], X[j], int(rng.integers(len(net.ords)))).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot += loss.detach()
            if bench and i == 60: loss.item(); t = time.time()
            if bench and i == 160:
                loss.item(); s = (time.time() - t)/100; t = time.time(); score(va[:20480]); e = (time.time() - t)/20480
                print(f"{s*1000:.0f} ms/step -> {s*per/60:.1f} min/epoch, {s*total/60:.0f} min/fold training + {e*(len(va) + len(Xte))/60:.0f} min scoring | loss {loss.item():.2f}"); return
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), ep=ep + 1, rng=rng), ck)
        q = va[::8]; print(f"  fold {k} epoch {ep + 1}/{EPOCHS} loss {tot.item()/per:.4f} | AUC on 1/8 of held-out fold {C.roc_auc_score(y[q.cpu().numpy()], score(q).sum(1)):.5f} ({(time.time() - t)/60:.1f} min)", flush=True)
    v, te = score(va), score(torch.arange(n, len(X), device=dev)); np.savez(CACHE / f"gentf_pred_{k}_{seed}.npz", va=v, te=te); ck.unlink()
    print(f"fold {k} done: AUC {C.roc_auc_score(y[f == k], v.sum(1)):.5f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["bench"]: run(0, bench=True); sys.exit()
    for k in map(int, sys.argv[1:] or range(C.K)):
        if not (CACHE / f"gentf_pred_{k}_0.npz").exists(): run(k)
    if all((CACHE / f"gentf_pred_{k}_0.npz").exists() for k in range(C.K)):
        _, y, _, _, _ = C.load(); f = C.folds(y); oof = np.empty(len(y)); te = 0
        for k in range(C.K): z = np.load(CACHE / f"gentf_pred_{k}_0.npz"); oof[f == k] = z["va"].sum(1); te = te + z["te"].sum(1)/C.K
        C.report("gentf", y, oof, f); C.save("own_gentf", oof, te)
