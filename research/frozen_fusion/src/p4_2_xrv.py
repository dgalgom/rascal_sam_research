"""
P4.2 — XRV minimum viable fusion: frozen TorchXRayVision scores -> ridge logistic mortality head, per condition.

Pipelines (per condition I0–I3; P0 native preprocessing):
  F02fb_xrv6   the locked F02 fallback: 6 named XRV logits (Pneumonia, Edema, Infiltration, Consolidation,
               Lung Opacity, Effusion)
  F01_xrv18    the whole XRV block: all 18 logits
Each is fitted per outer fold on outer-train only. Inner stratified 4-fold CV on outer-train selects C
(neg log loss, most regularised C within 1 SE of the best). Unweighted likelihood. Dev is used only for the
threshold and the secondary calibration maps. Calibration variants:
  raw (primary), ishift (dev intercept shift, secondary), platt (dev Platt, sensitivity).
Comparators: B2 (standardised-input retrain ens30: raw, dev Platt, dev intercept shift), B1 (B_single s42,
original ens30), B3 (E8b, E8b_inv), B4 (metadata only), B0 (outer-train prevalence).
Outputs: results/P4_2_metrics.csv, P4_2_contrasts.csv, P4_2_source_scores.csv, P4_2_fits.json (aggregate);
runs/P4_2/preds.csv.gz (restricted); figures/P4_2_*.png.
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import evalkit as ek  # noqa: E402

FF, ROOT = ek.FF, ek.ROOT
# Sensitivity analyses agreed 2026-11-27 (D37): --rule best (A: best inner-CV C instead of the 1-SE rule),
# --prep P0pad (B: pad to square before the official XRV crop). Defaults reproduce the locked P4.2 run.
RULE = sys.argv[sys.argv.index("--rule") + 1] if "--rule" in sys.argv else "1se"
PREP = sys.argv[sys.argv.index("--prep") + 1] if "--prep" in sys.argv else "P0"
assert RULE in ("1se", "best") and PREP in ("P0", "P0pad")
SUF = ("" if RULE == "1se" else "_bestC") + ("" if PREP == "P0" else "_pad")
CONDS = ["I0_full", "I1_experts", "I2_sam_bbox", "I3_sam_mask"]
XRV6 = ["Pneumonia", "Edema", "Infiltration", "Consolidation", "Lung Opacity", "Effusion"]
GRID = [0.001, 0.01, 0.1, 1, 10]
for d in ["results", "figures", f"runs/P4_2{SUF}"]:
    os.makedirs(os.path.join(FF, d), exist_ok=True)

M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
CTX = ek.context(M)
Y, N = CTX["y"], len(M)
ROLES = {f: M[f"role_f{f}"].values for f in range(4)}


def tune_and_fit(X, f):
    tr = ROLES[f] == "train"
    Xtr, ytr = X[tr], Y[tr]
    skf = StratifiedKFold(4, shuffle=True, random_state=42 + f)
    losses = {c: [] for c in GRID}
    for a, b in skf.split(Xtr, ytr):
        for c in GRID:
            pipe = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=c, max_iter=5000))])
            pipe.fit(Xtr[a], ytr[a])
            losses[c].append(log_loss(ytr[b], pipe.predict_proba(Xtr[b])[:, 1], labels=[0, 1]))
    mean = {c: np.mean(v) for c, v in losses.items()}
    se = {c: np.std(v, ddof=1) / np.sqrt(len(v)) for c, v in losses.items()}
    best = min(mean, key=mean.get)
    chosen = best if RULE == "best" else min(c for c in GRID if mean[c] <= mean[best] + se[best])  # 1-SE: most regularised within 1 SE
    pipe = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=chosen, max_iter=5000))]).fit(Xtr, ytr)
    return pipe, {"C_best": best, "C_chosen": chosen, "inner_logloss": {str(c): round(mean[c], 5) for c in GRID}}


def fit_family(name, X, cond):
    """Returns pipelines {variant: pipe-dict} and a fit registry."""
    probs = {v: np.full(N, np.nan) for v in ["raw", "ishift", "platt"]}
    thr = {v: {} for v in probs}
    reg, t0 = [], time.time()
    dev_rows = []
    for f in range(4):
        tf = time.time()
        pipe, info = tune_and_fit(X, f)
        dv, te = ROLES[f] == "dev", ROLES[f] == "test"
        pd_, pt = pipe.predict_proba(X[dv])[:, 1], pipe.predict_proba(X[te])[:, 1]
        maps = {"raw": (0.0, 1.0), "ishift": ek.intercept_shift_fit(pd_, Y[dv]), "platt": ek.platt_fit(pd_, Y[dv])}
        for v, ab in maps.items():
            pdv, ptv = (pd_, pt) if v == "raw" else (ek.apply_map(pd_, ab), ek.apply_map(pt, ab))
            probs[v][te] = ptv
            thr[v][f] = ek.dev_threshold(Y[dv], pdv)
            dev_rows.append(pd.DataFrame({"pipeline": f"{name}_{cond}_{v}", "fold": f, "idx": np.where(dv)[0],
                                          "prob": pdv}))
        lr = pipe.named_steps["lr"]
        reg.append({"fold": f, **info, "coef_std_units": np.round(lr.coef_.ravel(), 4).tolist(),
                    "intercept": round(float(lr.intercept_[0]), 4), "dev_AUC": round(roc_auc_score(Y[dv], pd_), 4),
                    "ishift": [round(float(x), 4) for x in maps["ishift"]],
                    "platt": [round(float(x), 4) for x in maps["platt"]],
                    "fit_seconds": round(time.time() - tf, 2)})
    secs = round(time.time() - t0, 2)
    pipes = {v: {"name": f"{name}_{cond}_{v}", "group": f"P4.2 {name}", "prob": probs[v], "thr_by_fold": thr[v],
                 "cond": cond, "family": name, "calib": v} for v in probs}
    return pipes, {"pipeline": f"{name}_{cond}", "seconds_total": secs, "folds": reg}, pd.concat(dev_rows)


def comparators():
    P = pd.read_csv(os.path.join(ROOT, "results", "all_models", "all_models_preds.csv.gz")).set_index("idx").sort_index()
    A = pd.read_csv(os.path.join(ROOT, "results", "all_models", "all_models_metrics.csv")).set_index("model")
    assert (P.label.values == Y).all()
    out = []
    spec = {"B1 B_single s42": "B_single s42", "B1 B_ensemble30 original": "B_ensemble30 (3 seeds)",
            "B2 std-input ens30 raw": "Retrain std-input ens30 (3 seeds)", "B3 E8b": "E8b t1 fusion*",
            "B3 E8b_inv": "E8b_inv t1 fusion*", "B4 metadata only": "Metadata only (view, scanner, modality)"}
    for nm, src in spec.items():
        t = [float(x) for x in A.loc[src, "dev_thresholds"].split(";")]
        out.append({"name": nm, "group": nm.split()[0], "prob": P[f"{src}__prob"].values,
                    "thr_by_fold": dict(enumerate(t))})
    # B2 dev-recalibrated: rebuild dev/test means from the 30 checkpoints
    raw = np.full(N, np.nan)
    rec = {"platt": np.full(N, np.nan), "ishift": np.full(N, np.nan)}
    thr = {"platt": {}, "ishift": {}}
    for f in range(4):
        dps, tps = [], []
        for s in [42, 123, 7]:
            d = os.path.join(ROOT, "runs", "experts", f"fold_{f}", f"seed_{s}_inputstd")
            dvi, tei = np.load(os.path.join(d, "dev_idx.npy")), np.load(os.path.join(d, "test_idx.npy"))
            dps.append(np.mean([np.load(os.path.join(d, f"dev_probs_e{e:02d}.npy")).ravel() for e in range(1, 11)], 0))
            tps.append(np.mean([np.load(os.path.join(d, f"test_probs_e{e:02d}.npy")).ravel() for e in range(1, 11)], 0))
        dp, tp = np.mean(dps, 0), np.mean(tps, 0)
        raw[tei] = tp
        for v, fn in [("platt", ek.platt_fit), ("ishift", ek.intercept_shift_fit)]:
            ab = fn(dp, Y[dvi])
            rec[v][tei] = ek.apply_map(tp, ab)
            thr[v][f] = ek.dev_threshold(Y[dvi], ek.apply_map(dp, ab))
    assert np.allclose(raw, P["Retrain std-input ens30 (3 seeds)__prob"].values, atol=1e-6), "B2 rebuild mismatch"
    for v in ["platt", "ishift"]:
        out.append({"name": f"B2 std-input ens30 dev-{v}", "group": "B2", "prob": rec[v], "thr_by_fold": thr[v]})
    # B0: outer-train prevalence
    b0 = np.full(N, np.nan)
    for f in range(4):
        b0[ROLES[f] == "test"] = Y[ROLES[f] == "train"].mean()
    out.append({"name": "B0 prevalence", "group": "B0", "prob": b0, "thr_by_fold": {f: 0.0 for f in range(4)},
                "ci": False})
    return out


def source_score_audit():
    rows = []
    for cond in ["I0_full", "I1_experts"]:
        z = np.load(os.path.join(FF, "cache", f"xrv_all_{PREP}_{cond}.npz"))
        for j, pth in enumerate(z["pathologies"]):
            s = z["logits"][:, j]
            e = ek.evaluate({"name": f"{cond}:{pth}", "group": "source score", "prob": 1 / (1 + np.exp(-s)),
                             "thr_by_fold": {f: 0.5 for f in range(4)}, "ci": False}, CTX)
            rows.append({k: e[k] for k in ["pipeline", "AUC", "AUC_within_AP", "view_leak_AUC_AP_vs_PA", "NA_leak_AUC",
                                           "rho_lung_mean", "rho_lung_sd"]} | {"in_F02": pth in XRV6})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    pipes, regs, devs = [], [], []
    for cond in CONDS:
        z = np.load(os.path.join(FF, "cache", f"xrv_all_{PREP}_{cond}.npz"))
        assert (z["idx"] == M.idx.values).all()
        names = list(z["pathologies"])
        for fam, cols in [("F02fb_xrv6", XRV6), ("F01_xrv18", names)]:
            X = z["logits"][:, [names.index(c) for c in cols]].astype(np.float64)
            p, r, d = fit_family(fam, X, cond)
            pipes += list(p.values()); regs.append(r); devs.append(d)
    t_fit = time.time() - t0
    comps = comparators()
    allp = comps + pipes
    rows = [ek.evaluate(p, CTX) for p in allp]
    met = pd.DataFrame(rows)
    for p, r in zip(allp, rows):
        met.loc[met.pipeline == p["name"], ["cond", "family", "calib"]] = [p.get("cond", ""), p.get("family", ""),
                                                                           p.get("calib", "")]
    met.to_csv(os.path.join(FF, "results", f"P4_2{SUF}_metrics.csv"), index=False)
    # sensitivity: without the 19 conflicting-label patients (agreed 2026-11-27)
    keep = ~ek.conflict_mask(N)
    key = [p for p in allp if p["name"].startswith(("B2", "B1 B_single", "F02fb_xrv6", "F01_xrv18")) and
           p.get("calib", "raw") in ("raw", "ishift")]
    pd.DataFrame([ek.evaluate(p, CTX, subset=keep) for p in key]).to_csv(
        os.path.join(FF, "results", f"P4_2{SUF}_metrics_excl_conflicts.csv"), index=False)
    # paired contrasts
    ref = {p["name"]: p["prob"] for p in comps}
    con = []
    for p in pipes:
        for rn in ["B2 std-input ens30 dev-platt", "B2 std-input ens30 raw", "B1 B_single s42"]:
            con.append({"pipeline": p["name"], "reference": rn, **ek.paired_delta(Y, ref[rn], p["prob"])})
    for c in CONDS:
        if c != "I0_full":
            a = next(p for p in pipes if p["name"] == "F02fb_xrv6_I0_full_raw")
            b = next(p for p in pipes if p["name"] == f"F02fb_xrv6_{c}_raw")
            con.append({"pipeline": b["name"], "reference": a["name"], **ek.paired_delta(Y, a["prob"], b["prob"])})
    for c in CONDS:
        a = next(p for p in pipes if p["name"] == f"F02fb_xrv6_{c}_raw")
        b = next(p for p in pipes if p["name"] == f"F01_xrv18_{c}_raw")
        con.append({"pipeline": b["name"], "reference": a["name"], **ek.paired_delta(Y, a["prob"], b["prob"])})
    pd.DataFrame(con).to_csv(os.path.join(FF, "results", f"P4_2{SUF}_contrasts.csv"), index=False)
    source_score_audit().to_csv(os.path.join(FF, "results", f"P4_2{SUF}_source_scores.csv"), index=False)
    with open(os.path.join(FF, "results", f"P4_2{SUF}_fits.json"), "w") as fh:
        json.dump({"rule": RULE, "prep": PREP, "fit_seconds_all_pipelines": round(t_fit, 1), "pipelines": regs}, fh, indent=1)
    # restricted predictions
    pr = pd.DataFrame({"idx": M.idx, "label": Y, "fold": M.fold})
    for p in allp:
        pr[p["name"]] = p["prob"]
    pr.to_csv(os.path.join(FF, "runs", f"P4_2{SUF}", "preds_test.csv.gz"), index=False)
    pd.concat(devs).to_csv(os.path.join(FF, "runs", f"P4_2{SUF}", "preds_dev.csv.gz"), index=False)
    figures(allp, met)
    print(f"fit {t_fit:.1f}s, total {time.time() - t0:.1f}s")
    show = ["pipeline", "AUC", "AUC_lo", "AUC_hi", "AUC_within_AP", "Brier", "ECE", "cal_slope", "CITL", "E_O",
            "Sens", "Spec", "NA_leak_AUC", "view_leak_AUC_AP_vs_PA"]
    print(met[show].round(3).to_string(index=False))


def figures(allp, met):
    sel = ["B2 std-input ens30 raw", "B2 std-input ens30 dev-platt", "B1 B_single s42"] + \
          [f"F02fb_xrv6_{c}_raw" for c in CONDS]
    byn = {p["name"]: p for p in allp}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for i, nm in enumerate(sel):
        p = byn[nm]["prob"]
        q = np.quantile(p, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 9)
        xs = [p[b == k].mean() for k in range(10)]
        ys = [Y[b == k].mean() for k in range(10)]
        r = met.set_index("pipeline").loc[nm]
        lab = f"{nm} (AUC {r.AUC:.3f}, ECE {r.ECE:.3f})"
        for a in ax:
            a.plot(xs, ys, "o-", ms=3, lw=1.2, color=plt.cm.tab10(i), label=lab)
    ax[0].set_xlim(0, 1); ax[1].set_xlim(0, 0.35); ax[1].set_ylim(0, 0.35)
    for a in ax:
        a.plot([0, 1], [0, 1], "k--", lw=.7); a.axhline(Y.mean(), color="grey", ls=":", lw=.7)
        a.set_xlabel("mean predicted risk (decile)"); a.set_ylabel("observed 30-day mortality")
    ax[0].set_ylim(0, 0.35); ax[0].set_title("Reliability, full range"); ax[1].set_title("Zoom 0–0.35")
    ax[1].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"P4.2{SUF} ({RULE}, {PREP}): frozen XRV scores + ridge logistic (raw probabilities) vs comparators; pooled OOF, 1,112 images, 98 deaths")
    fig.tight_layout(); fig.savefig(os.path.join(FF, "figures", f"P4_2{SUF}_calibration.png"), dpi=150); plt.close(fig)

    sel2 = sel + [f"F01_xrv18_{c}_raw" for c in CONDS]
    fig, axs = plt.subplots(2, 6, figsize=(20, 7.5))
    for a, nm in zip(axs.ravel(), sel2):
        r = met.set_index("pipeline").loc[nm]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]], float)
        rn = cm / cm.sum(1, keepdims=True)
        a.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{int(cm[i, j])}\n{rn[i, j]:.0%}", ha="center", va="center",
                       color="white" if rn[i, j] > .6 else "black", fontsize=9)
        a.set_xticks([0, 1], ["pred surv", "pred death"], fontsize=7); a.set_yticks([0, 1], ["survived", "died"], fontsize=7)
        a.set_title(f"{nm}\nAUC {r.AUC:.3f} · BalAcc {r.BalAcc:.3f}", fontsize=8)
    for a in axs.ravel()[len(sel2):]:
        a.axis("off")
    fig.suptitle(f"P4.2{SUF} ({RULE}, {PREP}): pooled 2×2 at each fold's dev-chosen threshold (row-normalised)")
    fig.tight_layout(); fig.savefig(os.path.join(FF, "figures", f"P4_2{SUF}_confusion_matrices.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
