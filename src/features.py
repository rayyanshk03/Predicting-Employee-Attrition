"""Features. Nothing here looks at the target except inner_te(), which is nested."""
import numpy as np, pandas as pd


def numeric(df):
    """Raw columns plus residuals from the data-generating recipe of the original dataset
    (recovered publicly by Masaya Kawamata, discussion 764069)."""
    X = pd.DataFrame(index=df.index)
    for c in df:
        X[c] = df[c].astype(float) if df[c].dtype.kind in "biuf" else pd.factorize(df[c].astype(str), sort=True)[0].astype(float)
    onsite = (df.work_mode.astype(str) == "Onsite").astype(float)
    X["burnout_resid"] = X.burnout_score - (3.4 + .2*X.overtime_hours_per_week - .28*X.manager_support_score
                         + .015*X.commute_minutes + .1*X.perceived_ai_job_risk + .4*onsite)
    X["wlb_resid"] = X.work_life_balance_score - (8.4 - .14*X.overtime_hours_per_week - .22*X.burnout_score - .014*X.commute_minutes)
    X["income_per_level"] = X.monthly_income / X.job_level
    X["tenure_share"] = X.years_at_company / (X.total_working_years + 1)
    X["promo_gap"] = X.years_at_company - X.years_since_promotion
    X["strain"] = X.burnout_score - X.engagement_score
    X["support_gap"] = X.burnout_score - X.manager_support_score
    return X.astype(np.float32)


def tokens(tr, te, min_count=20):
    """Integer code per exact value, plus whole-number and decimal-digit parts, plus a few pairs.
    Attrition jumps at whole numbers in this synthetic data, which smooth features miss."""
    a = pd.concat([tr, te], ignore_index=True); T = {}
    for c in a:
        s = a[c]
        if s.dtype.kind == "f":
            r = (s * 10).round()
            T[c] = r; T[c + "_int"] = r // 10; T[c + "_dec"] = r % 10
        elif s.dtype.kind in "iu" and s.nunique() > 500:
            T[c + "_b50"] = s // 50; T[c + "_b250"] = s // 250; T[c + "_mod10"] = s % 10
        else: T[c] = s.astype(str)
    q = {c: (a[c]).round().astype(int).astype(str) for c in
         ["burnout_score", "engagement_score", "work_life_balance_score", "manager_support_score", "job_level", "stock_option_level"]}
    q["overtime_hours_per_week"] = (a.overtime_hours_per_week // 2).astype(int).astype(str)
    for u, v in [("burnout_score", "engagement_score"), ("burnout_score", "work_life_balance_score"),
                 ("engagement_score", "manager_support_score"), ("overtime_hours_per_week", "burnout_score"),
                 ("job_level", "stock_option_level"), ("overtime_hours_per_week", "work_life_balance_score")]:
        T[f"{u}*{v}"] = q[u] + "|" + q[v]
    out = {}
    for k, s in T.items():
        s = pd.Series(np.asarray(s)); n = s.map(s.value_counts())
        code = pd.factorize(s, sort=True)[0]
        out[k] = np.where(n >= min_count, code + 1, 0).astype(np.int32)   # 0 = rare
    M = pd.DataFrame(out)
    for c in M: M[c] = pd.factorize(M[c], sort=True)[0].astype(np.int32)
    return M.iloc[:len(tr)].to_numpy(), M.iloc[len(tr):].to_numpy(), list(M), (M.max().to_numpy() + 1)


def inner_te(codes, y, inner, apply_to, cards, smooth=20.):
    """Target-mean encoding. Training rows are encoded by the other inner folds only."""
    k = inner.max() + 1; prior = y.mean()
    tr = np.empty(codes.shape, np.float32); outs = [np.empty(a.shape, np.float32) for a in apply_to]
    for j, card in enumerate(cards):
        c = codes[:, j]
        n = np.stack([np.bincount(c[inner == i], minlength=card) for i in range(k)]).astype(float)
        s = np.stack([np.bincount(c[inner == i], y[inner == i], minlength=card) for i in range(k)])
        N, S = n.sum(0), s.sum(0)
        tr[:, j] = ((S - s + smooth*prior) / (N - n + smooth))[inner, c]
        full = (S + smooth*prior) / (N + smooth)
        for o, a in zip(outs, apply_to): o[:, j] = full[a[:, j]]
    return tr, outs
