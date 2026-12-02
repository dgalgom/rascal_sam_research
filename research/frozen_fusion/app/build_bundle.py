"""
Builds the local model bundle for the clinician app (RESTRICTED: derived from CDSL; stays under app/bundle/, gitignored).

Model (user decision 2026-12-02): CheXFound CLS (full image) -> StandardScaler -> L2 logistic (direct probe), refitted
on all 1,112 images with C chosen by inner stratified 4-fold CV (log loss, 1-SE; the rule used in the evaluation), then
Platt-recalibrated on cross-fitted (5-fold) logits. Uncertainty: 200 stratified bootstrap refits of the whole head
(scaler + logistic + Platt, C fixed). Each head is stored as one linear map on the raw CLS vector:
    raw_logit = c0 + w . x ;  calibrated logit = a + b * raw_logit.
Also stored: the default threshold (mean of the 4 per-fold dev thresholds maximising balanced accuracy, Platt
version, from the evaluated pipeline), an operating-point table from the evaluated OOF Platt probabilities, the cohort
risk distribution, observed mortality by age band, an out-of-distribution reference (Mahalanobis distance in 32 PCs),
GLoRI finding quantiles and QC references. Performance shown in the app comes from the OOF evaluation, not this refit.
Run with the project venv: ../.venv/bin/python app/build_bundle.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FF = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(FF, "src"))
import evalkit as ek  # noqa: E402
import p4_4_embed as pe  # noqa: E402
from p4_4_proxy_audit import covariates  # noqa: E402

OUT = os.path.join(HERE, "bundle")
CS = [0.0001, 0.001, 0.01, 0.1, 1]
N_BOOT = 200


def fit_head(X, y, c, seed, groups=None):
    """Scaler + logistic (C fixed) + Platt on 5-fold cross-fitted logits -> (w, c0, a, b).
    groups: original patient index, so bootstrap duplicates never sit on both sides of a cross-fit split."""
    z = np.zeros(len(y))
    g = np.arange(len(y)) if groups is None else groups
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        s = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=c, max_iter=5000).fit(s.transform(X[tr]), y[tr])
        z[te] = lr.decision_function(s.transform(X[te]))
    a, b = ek._logistic_fit(z, y)
    s = StandardScaler().fit(X)
    lr = LogisticRegression(C=c, max_iter=5000).fit(s.transform(X), y)
    w = lr.coef_.ravel() / s.scale_
    c0 = float(lr.intercept_[0] - w @ s.mean_)
    return w, c0, float(a), float(b)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    M = pe.M
    y = pe.Y
    X = np.load(os.path.join(FF, "cache", "chexfound_P0_I0_full.npz"))["cls"].astype(np.float64)
    assert np.isfinite(X).all()

    # C by inner CV on all data (1-SE, most regularised within 1 SE)
    L = {c: [] for c in CS}
    for tr, te in StratifiedKFold(4, shuffle=True, random_state=42).split(X, y):
        s = StandardScaler().fit(X[tr])
        for c in CS:
            p = LogisticRegression(C=c, max_iter=5000).fit(s.transform(X[tr]), y[tr]).predict_proba(s.transform(X[te]))[:, 1]
            L[c].append(log_loss(y[te], p))
    mean = {c: np.mean(v) for c, v in L.items()}
    se = {c: np.std(v, ddof=1) / 2 for c, v in L.items()}
    best = min(mean, key=mean.get)
    C = min(c for c in CS if mean[c] <= mean[best] + se[best])

    heads = [fit_head(X, y, C, seed=0)]
    rng = np.random.RandomState(2026)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for i in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        heads.append(fit_head(X[idx], y[idx], C, seed=i + 1, groups=idx))
    W = np.stack([h[0] for h in heads]).astype(np.float32)
    P = np.array([[h[1], h[2], h[3]] for h in heads], np.float64)  # c0, a, b

    # evaluated pipeline: per-fold dev thresholds (Platt) and OOF Platt probabilities
    ok = np.ones(len(y), bool)
    outs, _ = pe.fit(X, "chexfound|direct|I0_full", "1se", ok)
    platt = outs["platt"]
    thr_folds = [float(platt["thr_by_fold"][f]) for f in range(4)]
    oof = platt["prob"]
    stored = pd.read_csv(os.path.join(FF, "runs", "P4_4", "preds_test_chexfound_chexfound_patch.csv.gz"))[
        "chexfound|direct|I0_full|1se|platt"].values
    assert np.abs(oof - stored).max() < 1e-6, "refitted evaluation does not reproduce stored OOF predictions"
    grid = np.round(np.arange(0.01, 0.601, 0.005), 3)
    ops = []
    for t in grid:
        yb = oof >= t
        tp, fp = int((yb & (y == 1)).sum()), int((yb & (y == 0)).sum())
        fn, tn = int((~yb & (y == 1)).sum()), int((~yb & (y == 0)).sum())
        ops.append({"thr": float(t), "sens": tp / (tp + fn), "spec": tn / (tn + fp),
                    "ppv": tp / (tp + fp) if tp + fp else None, "npv": tn / (tn + fn) if tn + fn else None,
                    "flagged_frac": (tp + fp) / len(y)})
    met = pd.read_csv(os.path.join(FF, "results", "P4_4_chexfound_chexfound_patch_metrics.csv")).set_index("pipeline")
    r = met.loc["chexfound|direct|I0_full|1se|platt"]

    # age bands (observed mortality, Wilson 95% CI)
    _, cv = covariates()
    age = cv.age.values
    bands = []
    for lo, hi, lab in [(0, 60, "< 60"), (60, 70, "60–69"), (70, 80, "70–79"), (80, 200, "≥ 80")]:
        m = (age >= lo) & (age < hi)
        n, d = int(m.sum()), int(y[m].sum())
        p, z = d / n, 1.96
        den = 1 + z * z / n
        cen = (p + z * z / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        bands.append({"label": lab, "lo": lo, "hi": hi, "n": n, "deaths": d, "rate": p,
                      "lo95": max(0.0, cen - half), "hi95": min(1.0, cen + half),
                      "median_oof_risk": float(np.median(oof[m]))})

    # OOD reference: Mahalanobis distance in 32 standardised PCs of the training CLS vectors
    s = StandardScaler().fit(X)
    Z = s.transform(X)
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    k = 32
    comp, ev = Vt[:k], (S[:k] ** 2) / (len(Z) - 1)
    d2 = (((Z - Z.mean(0)) @ comp.T) ** 2 / ev).sum(1)

    # GLoRI quantiles (sigmoid probabilities, full image) and QC references
    G = np.load(os.path.join(FF, "cache", "glori_P0_I0_full.npz"))
    gp = 1 / (1 + np.exp(-G["logits"].astype(np.float64)))
    gq = np.quantile(gp, np.linspace(0, 1, 101), axis=0)

    np.savez_compressed(os.path.join(OUT, "heads.npz"), W=W, P=P, ood_mean=s.mean_, ood_scale=s.scale_,
                        ood_center=Z.mean(0), ood_comp=comp, ood_ev=ev, ood_d2=np.sort(d2),
                        cohort_risk=np.sort(oof), glori_q=gq)
    meta = {
        "built": time.strftime("%Y-%m-%d %H:%M"), "model": "CheXFound ViT-L/16 CLS (512 px, full image) + ridge logistic"
        " (direct probe) + Platt", "C": C, "n_train": int(len(y)), "events": int(y.sum()), "n_bootstrap": N_BOOT,
        "default_threshold": float(np.mean(thr_folds)), "threshold_by_fold": thr_folds,
        "glori_classes": [str(c) for c in G["classes"]],
        "oof_performance": {k: float(r[k]) for k in ["AUC", "AUC_lo", "AUC_hi", "AUC_within_AP", "ECE", "cal_slope",
                                                       "cal_intercept", "E_O", "Brier", "Sens", "Spec"]}
        | dict(zip(["AUC_lo", "AUC_hi"], ek.auc_ci(y, oof))),
        "operating_points": ops, "age_bands": bands, "cohort_mortality": float(y.mean()),
        "ood_pct": {q: float(np.percentile(d2, q)) for q in [50, 95, 99]} | {"max": float(d2.max())},
        "inner_cv_logloss": {str(c): float(v) for c, v in mean.items()},
        "bootstrap_in_sample_AUC_main_head": float(roc_auc_score(y, P[0, 0] + X @ W[0].astype(np.float64))),
    }
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ["C", "default_threshold", "threshold_by_fold", "oof_performance",
                                           "ood_pct"]}, indent=1))
    print(f"built in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
