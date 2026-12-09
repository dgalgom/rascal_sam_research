"""
P4.4 — Single-encoder embedding probes (plan F04) for frozen foundation / MoCo encoders, per condition I0–I3.

Probe "pca" (primary F04): StandardScaler -> PCA(k) -> StandardScaler -> L2 logistic (unweighted), with (k, C) chosen
jointly by inner stratified 4-fold CV on outer-train only (neg log loss), k in {4, 8, 16}, C in {0.001 … 10}.
Rule "1se" (locked): the most parsimonious (smallest k, then smallest C) within 1 SE of the best; rule "best"
(sensitivity A, D37): the best inner-CV pair.
Probe "direct" (plan §7.2 secondary): StandardScaler -> L2 logistic on all dimensions, C grid {1e-4 … 1}.
Dev is used only for the threshold and the secondary calibration maps (ishift, platt); outer-test never for fitting.
Encoders: moco (CovidPrognosis MoCo, 1,024-d pooled), chexfound (CLS, 1,024-d); chexfound_patch (mean patch tokens,
registered ablation); glori (40 CheXFound-GLoRI pathology logits, sensitivity
only, D39). Outputs: results/P4_4_{metrics,contrasts,fits}.csv/json; runs/P4_4/preds_test.csv.gz (restricted).
Usage: python src/p4_4_embed.py --encoders moco chexfound chexfound_patch
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import evalkit as ek

FF = ek.FF
CONDS = ["I0_full", "I1_experts", "I2_sam_bbox", "I3_sam_mask"]
ENC = {"moco": ("moco_P0_{c}.npz", "emb"), "chexfound": ("chexfound_P0_{c}.npz", "cls"),
       "chexfound_patch": ("chexfound_P0_{c}.npz", "patch_mean"),
       "medsiglip": ("medsiglip_P0_{c}.npz", "emb"),  # D49 companion encoder (MedSigLIP-448 pooled)
       "glori": ("glori_P0_{c}.npz", "logits")}  # D39 sensitivity: 40 GLoRI pathology logits (never in primary sets)
KS, CS, CS_DIRECT = [4, 8, 16], [0.001, 0.01, 0.1, 1, 10], [0.0001, 0.001, 0.01, 0.1, 1]
M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
CTX = ek.context(M)
Y, N = CTX["y"], len(M)
ROLES = {f: M[f"role_f{f}"].values for f in range(4)}


def make(probe, k, c, f):
    lr = ("lr", LogisticRegression(C=c, max_iter=5000))
    if probe == "pca":
        return Pipeline([("s1", StandardScaler()), ("pca", PCA(n_components=k, random_state=f)),
                         ("s2", StandardScaler()), lr])
    return Pipeline([("s1", StandardScaler()), lr])


def tune(X, f, probe, rule, ok):
    tr = (ROLES[f] == "train") & ok
    Xtr, ytr = X[tr], Y[tr]
    grid = [(k, c) for k in KS for c in CS] if probe == "pca" else [(None, c) for c in CS_DIRECT]
    L = {g: [] for g in grid}
    for a, b in StratifiedKFold(4, shuffle=True, random_state=42 + f).split(Xtr, ytr):
        for g in grid:
            p = make(probe, *g, f).fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]
            L[g].append(log_loss(ytr[b], p, labels=[0, 1]))
    mean = {g: np.mean(v) for g, v in L.items()}
    se = {g: np.std(v, ddof=1) / 2 for g, v in L.items()}
    best = min(mean, key=mean.get)
    if rule == "best":
        chosen = best
    else:  # parsimony order: smaller k first, then stronger regularisation
        chosen = min((g for g in grid if mean[g] <= mean[best] + se[best]),
                     key=lambda g: ((g[0] or 0), g[1]))
    return make(probe, *chosen, f).fit(Xtr, ytr), {"best": list(best), "chosen": list(chosen)}


def fit(X, name, rule, ok):
    """ok: rows with finite features. Per-image failures are excluded (no imputation; plan §6.2)."""
    probs = {v: np.full(N, np.nan) for v in ["raw", "ishift", "platt"]}
    thr = {v: {} for v in probs}
    reg, t0 = [], time.time()
    probe = name.split("|")[1]
    for f in range(4):
        tf = time.time()
        pipe, info = tune(X, f, probe, rule, ok)
        dv, te = (ROLES[f] == "dev") & ok, (ROLES[f] == "test") & ok
        pdv, pt = pipe.predict_proba(X[dv])[:, 1], pipe.predict_proba(X[te])[:, 1]
        maps = {"raw": (0.0, 1.0), "ishift": ek.intercept_shift_fit(pdv, Y[dv]), "platt": ek.platt_fit(pdv, Y[dv])}
        for v, ab in maps.items():
            a, b = (pdv, pt) if v == "raw" else (ek.apply_map(pdv, ab), ek.apply_map(pt, ab))
            probs[v][te] = b
            thr[v][f] = ek.dev_threshold(Y[dv], a)
        reg.append({"fold": f, **info, "dev_AUC": round(roc_auc_score(Y[dv], pdv), 4),
                    "fit_seconds": round(time.time() - tf, 2)})
    out = {v: {"name": f"{name}|{rule}|{v}", "group": f"P4.4 {name.split('|')[0]}", "prob": probs[v],
               "thr_by_fold": thr[v], "ci": v == "raw", "ok": ok} for v in probs}
    return out, {"pipeline": f"{name}|{rule}", "seconds_total": round(time.time() - t0, 1), "folds": reg}


def main(encoders):
    t0 = time.time()
    import p4_2_xrv  # comparators (B0–B4) with identical conventions
    comps = {p["name"]: p for p in p4_2_xrv.comparators()}
    pipes, regs = [], []
    for enc in encoders:
        pat, key = ENC[enc]
        for cond in CONDS:
            fpath = os.path.join(FF, "cache", pat.format(c=cond))
            if not os.path.exists(fpath):
                print("missing", fpath); continue
            z = np.load(fpath)
            assert (z["idx"] == M.idx.values).all()
            X = z[key].astype(np.float64)
            ok = np.isfinite(X).all(1)
            X = np.where(ok[:, None], X, 0.0)  # placeholder rows never used: excluded from fit and evaluation
            if (~ok).any():
                print(f"{enc} {cond}: {(~ok).sum()} images with non-finite features excluded (complete-case)")
            for probe in (["pca", "direct"] if enc != "chexfound_patch" else ["pca"]):
                for rule in ["1se", "best"]:
                    p, r = fit(X, f"{enc}|{probe}|{cond}", rule, ok)
                    r["n_excluded_nonfinite"] = int((~ok).sum())
                    pipes += list(p.values()); regs.append(r)
                    print(r["pipeline"], r["seconds_total"], "s", [x["chosen"] for x in r["folds"]], flush=True)
    t_fit = time.time() - t0
    met = pd.DataFrame([ek.evaluate(p, CTX) for p in comps.values()] +
                       [ek.evaluate(p, CTX, subset=p["ok"]) for p in pipes])
    tag = "_".join(encoders)
    met.to_csv(os.path.join(FF, "results", f"P4_4_{tag}_metrics.csv"), index=False)
    keep = ~ek.conflict_mask(N)
    raw = [p for p in pipes if p["name"].endswith("|raw")]
    pd.DataFrame([ek.evaluate(p, CTX, subset=keep & p["ok"]) for p in raw] +
                 [ek.evaluate(comps["B2 std-input ens30 dev-platt"], CTX, subset=keep)]).to_csv(
        os.path.join(FF, "results", f"P4_4_{tag}_metrics_excl_conflicts.csv"), index=False)
    best_xrv = pd.read_csv(os.path.join(FF, "runs", "P4_2", "preds_test.csv.gz"))["F01_xrv18_I0_full_raw"].values
    con = []
    for p in raw:
        ok = p["ok"]  # paired contrasts on the same complete cases
        for rn in ["B2 std-input ens30 dev-platt", "B1 B_single s42"]:
            con.append({"pipeline": p["name"], "reference": rn, "n": int(ok.sum()),
                        **ek.paired_delta(Y[ok], comps[rn]["prob"][ok], p["prob"][ok])})
        con.append({"pipeline": p["name"], "reference": "P4.2 XRV-18 full image", "n": int(ok.sum()),
                    **ek.paired_delta(Y[ok], best_xrv[ok], p["prob"][ok])})
    pd.DataFrame(con).to_csv(os.path.join(FF, "results", f"P4_4_{tag}_contrasts.csv"), index=False)
    json.dump({"fit_seconds": round(t_fit, 1), "pipelines": regs},
              open(os.path.join(FF, "results", f"P4_4_{tag}_fits.json"), "w"), indent=1)
    os.makedirs(os.path.join(FF, "runs", "P4_4"), exist_ok=True)
    pr = pd.DataFrame({"idx": M.idx, "label": Y, "fold": M.fold})
    for p in pipes:
        pr[p["name"]] = p["prob"]
    pr.to_csv(os.path.join(FF, "runs", "P4_4", f"preds_test_{tag}.csv.gz"), index=False)
    show = ["pipeline", "AUC", "AUC_lo", "AUC_hi", "AUC_within_AP", "ECE", "cal_slope", "E_O", "NA_leak_AUC",
            "view_leak_AUC_AP_vs_PA"]
    print(f"fit {t_fit:.0f}s, total {time.time() - t0:.0f}s")
    print(met[met.pipeline.str.endswith("|raw") | met.pipeline.str.startswith("B2")][show].round(3).to_string(index=False))


if __name__ == "__main__":
    a = sys.argv
    main([e for e in (a[a.index("--encoders") + 1:] if "--encoders" in a else ["moco"]) if e in ENC])
