"""
Shared evaluation for Phase 4 (pooled out-of-fold, same conventions as the WSP study).

A pipeline is a dict: {"name", "group", "prob" (N,), "thr_by_fold" {f: t}} over the full cohort in manifest
order; each image's probability comes from the fold in which it is a test image.
Metrics: AUC (+ stratified bootstrap CI), AP, Brier, log loss, ECE (10 bins), calibration slope/intercept
(logistic recalibration of logit p), calibration-in-the-large (offset intercept), E/O and O/E, pooled 2x2 at each
fold's dev threshold, within-view AUC, view-leak / NA-leak AUC, mean within-scanner AUC, Spearman with lung-box
intensity, paired DeLong and paired stratified bootstrap ΔAUC.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(FF)
sys.path.insert(0, os.path.join(ROOT, "src"))
from wsp_lib import delong_test, dev_threshold, ece  # noqa: E402,F401  (dev_threshold re-exported)

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _logistic_fit(x, y, offset=None, slope=True, iters=50):
    """Newton IRLS for y ~ a + b*x (+offset). Returns (a, b)."""
    X = np.column_stack([np.ones_like(x), x]) if slope else np.ones((len(x), 1))
    off = np.zeros_like(x) if offset is None else offset
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ w + off
        mu = 1 / (1 + np.exp(-eta))
        g = X.T @ (y - mu)
        H = (X * (mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return (w[0], w[1]) if slope else (w[0], 1.0)


def platt_fit(p_dev, y_dev):
    return _logistic_fit(logit(p_dev), y_dev)


def intercept_shift_fit(p_dev, y_dev):
    a, _ = _logistic_fit(np.zeros_like(p_dev), y_dev, offset=logit(p_dev), slope=False)
    return a, 1.0


def apply_map(p, ab):
    a, b = ab
    return 1 / (1 + np.exp(-(a + b * logit(p))))


def calibration(y, p):
    a, b = _logistic_fit(logit(p), y)
    citl, _ = _logistic_fit(np.zeros_like(p), y, offset=logit(p), slope=False)
    return {"cal_slope": b, "cal_intercept": a, "CITL": citl,
            "E_O": float(p.mean() / y.mean()), "O_E": float(y.mean() / p.mean())}


def auc_ci(y, p, n=2000, seed=42):
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    a = [roc_auc_score(y[i], p[i]) for i in
         (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n))]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def paired_delta(y, p_ref, p_new, n=2000, seed=42):
    """ΔAUC = AUC(new) − AUC(ref): DeLong p and stratified paired bootstrap 95% CI."""
    d, _, pd_ = delong_test(y, p_ref, p_new)
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    bs = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        bs.append(roc_auc_score(y[i], p_new[i]) - roc_auc_score(y[i], p_ref[i]))
    return {"dAUC": d, "dAUC_lo": float(np.percentile(bs, 2.5)), "dAUC_hi": float(np.percentile(bs, 97.5)),
            "p_DeLong": pd_}


def _auc_or_nan(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def evaluate(pipe, ctx, subset=None):
    """ctx: dict with y, fold, view, scanner, lung_mean, lung_sd (arrays in manifest order)."""
    y, p = ctx["y"], np.clip(pipe["prob"], EPS, 1 - EPS)
    keep = np.ones(len(y), bool) if subset is None else subset
    y, p = y[keep], p[keep]
    fold, view, scan = ctx["fold"][keep], ctx["view"][keep], ctx["scanner"][keep]
    thr = np.array([pipe["thr_by_fold"][f] for f in fold])
    yb = (p >= thr).astype(int)
    tp, fn = int(((yb == 1) & (y == 1)).sum()), int(((yb == 0) & (y == 1)).sum())
    fp, tn = int(((yb == 1) & (y == 0)).sum()), int(((yb == 0) & (y == 0)).sum())
    out = {"pipeline": pipe["name"], "group": pipe["group"], "n": int(len(y)), "events": int(y.sum())}
    out["AUC"] = _auc_or_nan(y, p)
    out["AUC_lo"], out["AUC_hi"] = auc_ci(y, p) if pipe.get("ci", True) else (np.nan, np.nan)
    out.update({"AP": float(average_precision_score(y, p)), "Brier": float(np.mean((p - y) ** 2)),
                "LogLoss": float(log_loss(y, p)), "ECE": float(ece(y, p))})
    out.update(calibration(y, p))
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    out.update({"TP": tp, "FN": fn, "FP": fp, "TN": tn, "Sens": sens, "Spec": spec, "BalAcc": (sens + spec) / 2,
                "PPV": tp / max(tp + fp, 1), "NPV": tn / max(tn + fn, 1)})
    for v in ["AP", "PA", "NA"]:
        mk = view == v
        out[f"AUC_within_{v}"] = _auc_or_nan(y[mk], p[mk])
    known = view != "NA"
    out["view_leak_AUC_AP_vs_PA"] = _auc_or_nan((view[known] == "AP").astype(int), p[known])
    out["NA_leak_AUC"] = _auc_or_nan((view == "NA").astype(int), p)
    sc = [(_auc_or_nan(y[scan == s], p[scan == s]), (y[scan == s]).sum()) for s in np.unique(scan)]
    sc = [a for a, e in sc if e >= 5 and not np.isnan(a)]
    out["AUC_within_scanner_mean"] = float(np.mean(sc)) if sc else np.nan
    out["n_scanners_ge5_events"] = len(sc)
    out["rho_lung_mean"] = float(stats.spearmanr(p, ctx["lung_mean"][keep]).correlation)
    out["rho_lung_sd"] = float(stats.spearmanr(p, ctx["lung_sd"][keep]).correlation)
    return out


def context(manifest):
    st = np.nan_to_num(np.load(os.path.join(ROOT, "data", "image_intensity_stats.npy")))
    return {"y": manifest.label.values.astype(int), "fold": manifest.fold.values.astype(int),
            "view": manifest.view.fillna("NA").values, "scanner": manifest.scanner.values,
            "lung_mean": st[:, 0], "lung_sd": st[:, 1]}


def conflict_mask(n):
    """True for the 19 patients with conflicting death coding (P4.0 finding 5)."""
    p = os.path.join(ROOT, "notes", "data_owner_query", "death_coding_conflicts_19.csv")
    m = np.zeros(n, bool)
    m[pd.read_csv(p).idx.values] = True
    return m
