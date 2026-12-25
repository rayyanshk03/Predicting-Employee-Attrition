"""Paths, data loading and the one fold split everything shares."""
import os, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
SMOKE = os.environ.get("SMOKE") == "1"      # 5,000-row rehearsal on the original dataset
OUT = ROOT / ("smoke" if SMOKE else ".")
OOF, SUB, REP = OUT / "oof", OUT / "submissions", OUT / "reports"
for d in (OOF, SUB, REP): d.mkdir(parents=True, exist_ok=True)
RAW = ROOT / "data" / "competition"
TARGET, SEED, K = "attrition", 42, 5


def load():
    """-> train features, y, test features, train ids, test ids"""
    if SMOKE:
        d = pd.read_csv(ROOT / "data/original/employee_attrition_hr_2026.csv").rename(columns={"employee_id": "id"})
        tr, te = d.iloc[:3500].reset_index(drop=True), d.iloc[3500:].reset_index(drop=True)
        (OUT / "truth.npy").exists() or np.save(OUT / "truth.npy", to01(te[TARGET]))
        te = te.drop(columns=TARGET)
    else:
        tr, te = pd.read_csv(RAW / "train.csv"), pd.read_csv(RAW / "test.csv")
    y = to01(tr[TARGET])
    return tr.drop(columns=[TARGET, "id"]), y, te.drop(columns="id"), tr["id"].values, te["id"].values


def to01(s):
    if s.dtype.kind in "biuf": return s.to_numpy().astype(np.int8)
    m = s.astype(str).str.lower().map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0})
    assert m.notna().all(), f"unexpected target values {s.unique()[:5]}"
    return m.to_numpy().astype(np.int8)


def folds(y, seed=SEED, k=K):
    """StratifiedKFold(5, shuffle, 42): the split the public OOF banks use."""
    f = np.empty(len(y), np.int8)
    for i, (_, v) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)): f[v] = i
    return f


def report(name, y, p, f):
    a = [roc_auc_score(y[f == i], p[f == i]) for i in range(K)]
    print(f"{name:22s} OOF {roc_auc_score(y, p):.6f} | folds " + " ".join(f"{x:.5f}" for x in a), flush=True)


def save(name, oof, test):
    np.save(OOF / f"{name}_oof.npy", oof.astype(np.float32)); np.save(OOF / f"{name}_test.npy", test.astype(np.float32))
