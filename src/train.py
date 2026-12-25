"""Train our own out-of-fold models. Usage: python src/train.py glm lgb xgb cat nn
Every model is fitted inside each outer fold; early stopping uses a slice of the TRAINING rows,
never the scored fold. Finished (model, fold) pairs are cached, so an interrupted run resumes."""
import sys, time
import numpy as np, scipy.sparse as sp
from scipy.special import expit
from scipy.optimize import minimize
import common as C, features as F

Xtr, y, Xte, _, _ = C.load(); f = C.folds(y)
num_tr, num_te = F.numeric(Xtr), F.numeric(Xte); ncols = list(num_tr)
num_tr, num_te = num_tr.to_numpy(), num_te.to_numpy()
tok_tr, tok_te, tcols, cards = F.tokens(Xtr, Xte)
off = np.r_[0, np.cumsum(cards)[:-1]]
CACHE = C.OUT / "cache"; CACHE.mkdir(exist_ok=True)
FAST = C.SMOKE


def onehot(t):
    n, m = t.shape
    return sp.csr_matrix((np.ones(n*m, np.float64), (t + off).ravel(), np.arange(0, n*m + 1, m)), shape=(n, int(cards.sum())))


def fit_glm(X, yy, l2=3.0):
    yy = yy.astype(float); Xt = X.T.tocsr()
    def fg(w):
        z = X @ w[1:] + w[0]; r = expit(z) - yy
        loss = np.logaddexp(0, z).sum() - yy @ z + .5*l2*(w[1:] @ w[1:])
        return loss, np.r_[r.sum(), Xt @ r + l2*w[1:]]
    w0 = np.zeros(X.shape[1] + 1); w0[0] = np.log(yy.mean() / (1 - yy.mean()))
    return minimize(fg, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=200, maxcor=20)).x


def glm_fold(k):
    """Additive per-value logistic model with inner OOF margins for the training rows."""
    p = CACHE / f"glm_{k}.npz"
    if p.exists(): z = np.load(p); return z["tr"], z["va"], z["te"]
    tr = f != k; yt = y[tr]; inner = C.folds(yt, seed=100 + k); A, V, T = onehot(tok_tr[tr]), onehot(tok_tr[~tr]), onehot(tok_te)
    m = np.empty(tr.sum()); va = 0; te = 0
    for i in range(C.K):
        w = fit_glm(A[inner != i], yt[inner != i]); m[inner == i] = A[inner == i] @ w[1:] + w[0]
        va = va + (V @ w[1:] + w[0]) / C.K; te = te + (T @ w[1:] + w[0]) / C.K
    np.savez(p, tr=m, va=va, te=te); return m, va, te


def tree_data(k):
    tr = f != k; yt = y[tr]; inner = C.folds(yt, seed=100 + k)
    te_tr, (te_va, te_te) = F.inner_te(tok_tr[tr], yt, inner, [tok_tr[~tr], tok_te], cards)
    g = glm_fold(k); es = C.folds(yt, seed=7, k=20) == 0
    return (np.hstack([num_tr[tr], te_tr]), np.hstack([num_tr[~tr], te_va]), np.hstack([num_te, te_te])), yt, es, g


def lgb(k):
    import lightgbm as L
    (A, V, T), yt, es, (m, mv, mt) = tree_data(k); va = te = 0; S = 1 if FAST else 2
    for s in range(S):
        P = dict(objective="binary", metric="auc", learning_rate=.03, num_leaves=5, min_child_samples=200, feature_fraction=.35,
                 bagging_fraction=.8, bagging_freq=1, lambda_l2=20, max_bin=255, seed=s, verbose=-1, num_threads=8)
        d = L.Dataset(A[~es], yt[~es], init_score=m[~es]); v = L.Dataset(A[es], yt[es], init_score=m[es], reference=d)
        b = L.train(P, d, 200 if FAST else 4000, [v], callbacks=[L.early_stopping(150, verbose=False)])
        va = va + (b.predict(V, raw_score=True) + mv)/S; te = te + (b.predict(T, raw_score=True) + mt)/S
    return va, te


def xgb(k):
    import xgboost as X
    (A, V, T), yt, es, (m, mv, mt) = tree_data(k); va = te = 0; S = 1
    for s in range(S):
        P = dict(objective="binary:logistic", eval_metric="auc", eta=.06, max_depth=3, min_child_weight=50, subsample=.8,
                 colsample_bytree=.35, reg_lambda=20, tree_method="hist", seed=s, nthread=4, base_score=.5)
        b = X.train(P, X.DMatrix(A[~es], yt[~es], base_margin=m[~es]), 200 if FAST else 1500,
                    evals=[(X.DMatrix(A[es], yt[es], base_margin=m[es]), "v")], early_stopping_rounds=100, verbose_eval=False)
        r = (0, b.best_iteration + 1)
        va = va + b.predict(X.DMatrix(V, base_margin=mv), output_margin=True, iteration_range=r)/S
        te = te + b.predict(X.DMatrix(T, base_margin=mt), output_margin=True, iteration_range=r)/S
    return va, te


def cat(k):
    """No GLM start and no hand-made encodings, so its errors differ from the other trees."""
    from catboost import CatBoostClassifier, Pool
    import pandas as pd
    tr = f != k; yt = y[tr]; es = C.folds(yt, seed=7, k=20) == 0
    keep = [i for i, c in enumerate(tcols) if "*" not in c and not c.endswith(("_int", "_b50"))]
    def mk(n, t): return pd.concat([pd.DataFrame(n, columns=ncols), pd.DataFrame(t[:, keep], columns=["t_" + tcols[i] for i in keep])], axis=1)
    cats = ["t_" + tcols[i] for i in keep]; A = mk(num_tr[tr], tok_tr[tr])
    b = CatBoostClassifier(iterations=150 if FAST else 2500, learning_rate=.06, depth=5, l2_leaf_reg=10, max_ctr_complexity=1, one_hot_max_size=4,
                           eval_metric="Logloss", od_type="Iter", od_wait=100, random_seed=1, verbose=0, thread_count=8, allow_writing_files=False)
    b.fit(Pool(A[~es], yt[~es], cats), eval_set=Pool(A[es], yt[es], cats))
    return tuple(b.predict(mk(n, t), prediction_type="RawFormulaVal") for n, t in ((num_tr[~tr], tok_tr[~tr]), (num_te, tok_te)))


def nn(k):
    """Per-value embeddings + periodic numeric embeddings -> MLP, with an additive skip path."""
    import torch, torch.nn as nn_
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tr = f != k; mu, sd = num_tr[tr].mean(0), num_tr[tr].std(0) + 1e-6
    N = lambda a: torch.tensor((a - mu)/sd, dtype=torch.float32, device=dev)
    Tk = lambda t: torch.tensor((t + off).astype(np.int64), device=dev)
    A, At, V, Vt, E, Et = N(num_tr[tr]), Tk(tok_tr[tr]), N(num_tr[~tr]), Tk(tok_tr[~tr]), N(num_te), Tk(tok_te)
    Y = torch.tensor(y[tr].astype(np.float32), device=dev); d, m, nT = 8, A.shape[1], At.shape[1]
    class Net(nn_.Module):
        def __init__(s):
            super().__init__()
            s.emb = nn_.Embedding(int(cards.sum()), d); nn_.init.normal_(s.emb.weight, std=.05)
            s.lin = nn_.Embedding(int(cards.sum()), 1); nn_.init.zeros_(s.lin.weight)
            s.fr = nn_.Parameter(torch.randn(m, 8)*.3); s.pl = nn_.Parameter(torch.randn(m, 16, 6)*.2)
            h = 384; s.mlp = nn_.Sequential(nn_.Linear(nT*d + m*7, h), nn_.LayerNorm(h), nn_.SiLU(), nn_.Dropout(.25), nn_.Linear(h, h),
                                          nn_.LayerNorm(h), nn_.SiLU(), nn_.Dropout(.25), nn_.Linear(h, 1))
        def forward(s, x, t):
            a = x[..., None]*s.fr*6.2832; e = torch.einsum("bmf,mfd->bmd", torch.cat([a.sin(), a.cos()], -1), s.pl)
            return (s.mlp(torch.cat([s.emb(t).flatten(1), x, e.flatten(1)], 1)) + s.lin(t).sum(1)).squeeze(1)
    va = te = 0; S, EP, B = (1, 4, 256) if FAST else (3, 8, 2048)
    for s in range(S):
        torch.manual_seed(1000*k + s); net = Net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.02); n = len(Y); steps = EP*(n//B)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=.15); lf = nn_.BCEWithLogitsLoss()
        for _ in range(EP):
            p = torch.randperm(n, device=dev)
            for i in range(n//B):
                j = p[i*B:(i + 1)*B]; opt.zero_grad(); lf(net(A[j], At[j]), Y[j]).backward()
                nn_.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            pr = lambda x, t: torch.cat([net(x[i:i + 16384], t[i:i + 16384]) for i in range(0, len(x), 16384)]).cpu().numpy()
            va, te = va + pr(V, Vt)/S, te + pr(E, Et)/S
    return va, te


MODELS = dict(glm=lambda k: glm_fold(k)[1:], lgb=lgb, xgb=xgb, cat=cat, nn=nn)
if __name__ == "__main__":
    print(f"train {Xtr.shape} test {Xte.shape} | base rate {y.mean():.4f} | {len(tcols)} token columns, {cards.sum()} levels", flush=True)
    for name in sys.argv[1:] or MODELS:
        oof, test = np.empty(len(y)), 0
        for k in range(C.K):
            p = CACHE / f"{name}_pred_{k}.npz"; t = time.time()
            if p.exists(): z = np.load(p); va, te = z["va"], z["te"]
            else:
                va, te = MODELS[name](k); np.savez(p, va=va, te=te)
                print(f"  {name} fold {k}: {C.roc_auc_score(y[f == k], va):.5f} ({time.time() - t:.0f}s)", flush=True)
            oof[f == k] = va; test = test + te / C.K
        C.report(name, y, oof, f); C.save("own_" + name, oof, test)
