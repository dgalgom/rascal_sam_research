"""
Step 14 — Calibration and 2×2 confusion matrices for ALL experimental models (D32).

Collects pooled out-of-fold (OOF) test predictions for every model of the study, in one place:
  baselines      B_single per seed (42/123/7), B_ensemble10 (seed 42), B_ensemble30 (3 seeds × 10 epochs)
  WSP E1–E3      dev-selected variant of each family (as in s08), E2c uniform soup, s08 ensembles
  WSP Phase 3    E6 (dev-selected), E7 (registered), E7_inv, E8b, E8b_inv   (E8 = label-fitted head, D27)
  retrain        input-standardised training (non-WSP comparator, D25): per seed + 3-seed ensemble when present
  SAM bbox/mask  B_single, B_ensemble10, E1d bias shift, E2c uniform soup, weighted ensemble (per-fold weights)
  reference      metadata-only logistic model
Thresholds are each fold's dev threshold (stored with the predictions, or find_threshold_clinical on
dev for models rebuilt from training runs); nothing is chosen on test.

Outputs
  results/all_models/all_models_metrics.csv     AUC [95% CI], Brier, ECE, calibration slope/intercept,
                                                E/O (mean predicted / observed) and O/E, 2×2 counts, Sens/Spec/BalAcc/PPV, DeLong vs B_single s42
  results/all_models/all_models_preds.csv.gz    one row per image, one column per model (prob + pred)
  figures/all_models_calibration.png            reliability curves (pooled OOF, risk deciles) per group
  figures/all_models_calibration_summary.png    calibration slope / intercept / ECE / Brier per model
  figures/all_models_confusion_matrices.png     2×2 matrices at dev thresholds, all models
Usage: python s14_all_models_figures.py        (re-run after new runs; missing models are skipped)
"""
import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from common import ROOT, DATA, save_json
from wsp_lib import full_metrics, dev_threshold, delong_test

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(RES, "all_models")
os.makedirs(OUT, exist_ok=True)
EPS = 1e-6
SEEDS = [42, 123, 7]

df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
Y = df["label"].values
N = len(df)
TESTFOLD = df["fold"].values


# ------------------------------------------------------------------ loaders
def from_preds(pred_dir, spec):
    """spec(fold) -> (exp or None, variant). Returns {fold: dict} from a preds directory, or None."""
    files = glob.glob(os.path.join(pred_dir, "*_preds.csv.gz"))
    if not files:
        return None
    P = pd.concat([pd.read_csv(f) for f in files])
    out = {}
    for f in range(4):
        try:
            exp, v = spec(f)
        except (FileNotFoundError, KeyError, TypeError):
            return None
        q = P[(P.fold == f) & (P.variant == v)]
        if exp is not None:
            q = q[q.exp == exp]
        q = q.drop_duplicates(["role", "idx"])
        dv, te = q[q.role == "dev"].sort_values("idx"), q[q.role == "test"].sort_values("idx")
        if len(te) == 0:
            return None
        out[f] = {"variant": v, "dev_idx": dv.idx.values, "dev_p": dv.prob.values,
                  "test_idx": te.idx.values, "test_p": te.prob.values, "thr": float(te.threshold.iloc[0])}
    return out


def best_epoch(h):
    return int(h.sort_values(["dev_balacc@0.5", "dev_auc"], ascending=False).epoch.iloc[0])


def from_runs(seg, subs, kind):
    """kind: 'single' (best dev checkpoint) or 'ens' (mean of 10 epochs); several subs are averaged."""
    out = {}
    for f in range(4):
        dps, tps, dvi, tei = [], [], None, None
        for sub in subs:
            d = os.path.join(ROOT, "runs", seg, f"fold_{f}", sub)
            if not os.path.exists(os.path.join(d, "history.csv")):
                return None
            h = pd.read_csv(os.path.join(d, "history.csv"))
            eps = [best_epoch(h)] if kind == "single" else range(1, 11)
            dvi, tei = np.load(os.path.join(d, "dev_idx.npy")), np.load(os.path.join(d, "test_idx.npy"))
            dps.append(np.mean([np.load(os.path.join(d, f"dev_probs_e{e:02d}.npy")).ravel() for e in eps], 0))
            tps.append(np.mean([np.load(os.path.join(d, f"test_probs_e{e:02d}.npy")).ravel() for e in eps], 0))
        dp, tp = np.mean(dps, 0), np.mean(tps, 0)
        out[f] = {"variant": "+".join(subs), "dev_idx": dvi, "dev_p": dp, "test_idx": tei, "test_p": tp,
                  "thr": dev_threshold(Y[dvi], dp)}
    return out


def sel_reader(res_dir):
    def sel(prefix, f, key):
        return json.load(open(os.path.join(res_dir, f"{prefix}_fold{f}_selection.json")))[key]
    return sel


def wsp_models(seg, res_dir, full):
    """WSP E1–E3 models of one condition (dev-selected variant per family, as in s08)."""
    sel = sel_reader(res_dir)
    pd_ = os.path.join(res_dir, "preds")
    specs = [("E1d bias shift", lambda f: (None, "E1d_bias_prior_shift")),
             ("E2c uniform soup", lambda f: (None, "E2c_uniform_soup_e2-10"))]
    if full:
        specs = [("E1b sparse head", lambda f: (None, sel("E1E3_head", f, "E1b"))),
                 ("E1c prior head", lambda f: (None, sel("E1E3_head", f, "E1c"))),
                 specs[0],
                 ("E3b zero-shot fusion", lambda f: (None, sel("E1E3_head", f, "E3b"))),
                 ("E2a WiSE-FT", lambda f: (None, sel("E2_backbone", f, "E2a"))),
                 ("E2b block revert", lambda f: (None, sel("E2_backbone", f, "E2b"))),
                 ("E2c greedy soup", lambda f: (None, sel("E2_backbone", f, "E2c"))),
                 specs[1]]
    return [(n, from_preds(pd_, s)) for n, s in specs]


def ensemble_from_comparison(res_dir, v):
    p = os.path.join(res_dir, "comparison", "ensemble_preds.csv.gz")
    if not os.path.exists(p):
        return None
    P = pd.read_csv(p)
    out = {}
    for f in range(4):
        q = P[(P.fold == f) & (P.variant == v)]
        dv, te = q[q.role == "dev"].sort_values("idx"), q[q.role == "test"].sort_values("idx")
        if len(te) == 0:
            return None
        out[f] = {"variant": v, "dev_idx": dv.idx.values, "dev_p": dv.prob.values,
                  "test_idx": te.idx.values, "test_p": te.prob.values, "thr": float(te.threshold.iloc[0])}
    return out


# ------------------------------------------------------------------ registry
REG = []   # (name, group, per-fold dict)


def add(name, group, d):
    if d is not None:
        REG.append((name, group, d))
    else:
        print(f"  skipped (not available): {name}")


G_BASE, G_WSP, G_P3, G_RT, G_SAMB, G_SAMM, G_REF = ("Baselines (experts)", "WSP edits E1–E3 (experts)",
                                                   "WSP Phase 3 (experts)", "Retrain, standardised input",
                                                   "SAM bbox", "SAM mask", "Reference")
for s in SEEDS:
    add(f"B_single s{s}", G_BASE, from_runs("experts", [f"seed_{s}"], "single"))
add("B_ensemble10 s42", G_BASE, from_runs("experts", ["seed_42"], "ens"))
add("B_ensemble30 (3 seeds)", G_BASE, from_runs("experts", [f"seed_{s}" for s in SEEDS], "ens"))

for n, d in wsp_models("experts", RES, full=True):
    add(n, G_WSP, d)
for n, v in (("Weighted ensemble (per fold)", "ENS_weighted_perfold"),
             ("Weighted ensemble (pooled)", "ENS_weighted_pooled"), ("Uniform ensemble", "ENS_uniform")):
    add(n, G_WSP, ensemble_from_comparison(RES, v))

P3 = os.path.join(RES, "phase3")
sel3 = sel_reader(P3)
e6 = lambda f: ("E6_contrast", sel3("E6_contrast", f, "E6"))
add("E6 contrast (dev-sel.)", G_P3, from_preds(os.path.join(P3, "preds"), e6))
add("E7 geometry (registered)", G_P3, from_preds(os.path.join(P3, "preds"),
                                                 lambda f: ("E7_geometry", sel3("E7_geometry", f, "E7"))))
add("E7_inv (fallback E6)", G_P3, from_preds(os.path.join(P3, "preds"), lambda f: (
    ("E7_geometry", sel3("E7_geometry", f, "E7_inv")) if sel3("E7_geometry", f, "E7_inv") else e6(f))))
add("E8b t1 fusion*", G_P3, from_preds(os.path.join(P3, "preds"),
                                       lambda f: ("E8_t1probe", sel3("E8_t1probe", f, "E8b"))))
add("E8b_inv t1 fusion*", G_P3, from_preds(os.path.join(P3, "preds"),
                                           lambda f: ("E8_t1probe", sel3("E8_t1probe", f, "E8b_inv"))))

rt = [s for s in SEEDS if from_runs("experts", [f"seed_{s}_inputstd"], "single") is not None]
for s in rt:
    add(f"Retrain std-input s{s}", G_RT, from_runs("experts", [f"seed_{s}_inputstd"], "single"))
add("Retrain std-input ens10 s42", G_RT, from_runs("experts", ["seed_42_inputstd"], "ens"))
if len(rt) == 3:
    add("Retrain std-input ens30 (3 seeds)", G_RT,
        from_runs("experts", [f"seed_{s}_inputstd" for s in SEEDS], "ens"))

for seg, grp in (("sam_bbox", G_SAMB), ("sam_mask", G_SAMM)):
    tag = "SAM-bbox" if seg == "sam_bbox" else "SAM-mask"
    add(f"{tag} B_single", grp, from_runs(seg, ["seed_42"], "single"))
    add(f"{tag} B_ensemble10", grp, from_runs(seg, ["seed_42"], "ens"))
    rd = os.path.join(RES, seg)
    for n, d in wsp_models(seg, rd, full=False):
        add(f"{tag} {n}", grp, d)
    add(f"{tag} Weighted ensemble (per fold)", grp, ensemble_from_comparison(rd, "ENS_weighted_perfold"))

add("Metadata only (view, scanner, modality)", G_REF,
    from_preds(os.path.join(RES, "preds"), lambda f: ("E1E3_head", "REF_metadata_only")))


# ------------------------------------------------------------------ pooled OOF + metrics
def pooled(d):
    p, yb = np.full(N, np.nan), np.full(N, -1)
    for f, r in d.items():
        assert (TESTFOLD[r["test_idx"]] == f).all() and (TESTFOLD[r["dev_idx"]] != f).all()
        p[r["test_idx"]] = r["test_p"]
        yb[r["test_idx"]] = (r["test_p"] >= r["thr"]).astype(int)
    assert not np.isnan(p).any(), "incomplete OOF coverage"
    return np.clip(p, EPS, 1 - EPS), yb


def cal_fit(p):
    lg = np.log(p / (1 - p))
    slope = LogisticRegression(penalty=None).fit(lg[:, None], Y).coef_[0, 0]
    # calibration-in-the-large: intercept with the logit as offset (one Newton solve)
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lg)))
        a += (Y - q).sum() / (q * (1 - q)).sum()
    return float(slope), float(a)


def auc_ci(p, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    a = []
    for _ in range(n):
        i = rng.randint(0, N, N)
        if 0 < Y[i].sum() < N:
            a.append(roc_auc_score(Y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])


POOL = {name: pooled(d) for name, _, d in REG}
ref = POOL["B_single s42"][0]
rows = []
for name, grp, d in REG:
    p, yb = POOL[name]
    t = np.array([d[f]["thr"] for f in range(4)])
    m = full_metrics(Y, p, 0.5)                                   # threshold metrics recomputed below
    tp, fn = int(((yb == 1) & (Y == 1)).sum()), int(((yb == 0) & (Y == 1)).sum())
    fp, tn = int(((yb == 1) & (Y == 0)).sum()), int(((yb == 0) & (Y == 0)).sum())
    sl, it = cal_fit(p)
    lo, hi = auc_ci(p)
    dl = delong_test(Y, ref, p) if name != "B_single s42" else (0.0, 0.0, 1.0)
    rows.append({"model": name, "group": grp, "AUC": m["AUC"], "AUC_lo": lo, "AUC_hi": hi,
                 "dAUC_vs_B_single_s42": dl[0], "p_DeLong": dl[2], "AUPRC": m["AUPRC"],
                 "Brier": m["Brier"], "ECE": m["ECE"], "cal_slope": sl, "cal_intercept": it,
                 "E_O": float(p.mean() / Y.mean()), "O_E": float(Y.mean() / p.mean()), "mean_pred": float(p.mean()),
                 "TP": tp, "FN": fn, "FP": fp, "TN": tn, "Sens": tp / (tp + fn), "Spec": tn / (tn + fp),
                 "BalAcc": (tp / (tp + fn) + tn / (tn + fp)) / 2, "PPV": tp / max(tp + fp, 1),
                 "pred_pos_rate": (tp + fp) / N, "dev_thresholds": ";".join(f"{x:.3f}" for x in t),
                 "variants": ";".join(str(d[f]["variant"]) for f in range(4))})
M = pd.DataFrame(rows)
M.to_csv(os.path.join(OUT, "all_models_metrics.csv"), index=False)
W = pd.DataFrame({"idx": np.arange(N), "label": Y, "fold": TESTFOLD,
                  "view": df["ViewPosition"].fillna("NA").values})
for name in POOL:
    W[f"{name}__prob"], W[f"{name}__pred"] = POOL[name][0], POOL[name][1]
W.to_csv(os.path.join(OUT, "all_models_preds.csv.gz"), index=False)

# ------------------------------------------------------------------ figures
GROUPS = list(dict.fromkeys(g for _, g, _ in REG))
CMAP = plt.get_cmap("tab10")


def reliability(p, nb=10):
    b = np.quantile(p, np.linspace(0, 1, nb + 1))
    k = np.clip(np.digitize(p, b[1:-1]), 0, nb - 1)
    return np.array([p[k == i].mean() for i in range(nb)]), np.array([Y[k == i].mean() for i in range(nb)])


# 1. reliability curves, one panel per group (B_single s42 in grey on every panel)
nc = 3
nr = int(np.ceil(len(GROUPS) / nc))
fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 4.6 * nr), squeeze=False)
for ax, g in zip(axes.ravel(), GROUPS):
    x, yv = reliability(ref)
    ax.plot(x, yv, "o-", color="0.6", lw=1, ms=3, label="B_single s42 (ref.)")
    for j, (name, grp, _) in enumerate([r for r in REG if r[1] == g]):
        if name == "B_single s42":
            continue
        x, yv = reliability(POOL[name][0])
        r = M.set_index("model").loc[name]
        ax.plot(x, yv, "o-", color=plt.get_cmap("tab20")(j % 20), lw=1.2, ms=3,
                label=f"{name}  (slope {r.cal_slope:.2f}, ECE {r.ECE:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.6)
    ax.axhline(Y.mean(), color="0.8", lw=.6, ls=":")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.5)
    ax.set_title(g, fontsize=10); ax.set_xlabel("mean predicted risk (decile)"); ax.set_ylabel("observed 30-day mortality")
    ax.legend(fontsize=6.5, loc="upper left")
for ax in axes.ravel()[len(GROUPS):]:
    ax.axis("off")
fig.suptitle("Calibration of all models (pooled out-of-fold, 1,112 images, 98 deaths; dotted = prevalence 8.8%)",
             fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "all_models_calibration.png"), dpi=130); plt.close()

# 2. calibration summary: slope, intercept, ECE, Brier, AUC per model
order = M.index[::-1]
fig, axes = plt.subplots(1, 5, figsize=(19, 0.32 * len(M) + 1.6), sharey=True)
colors = [CMAP(GROUPS.index(g) % 10) for g in M.group]
for ax, col, ref_line, title in zip(axes, ["AUC", "cal_slope", "cal_intercept", "ECE", "Brier"],
                                    [0.5, 1.0, 0.0, None, None],
                                    ["AUC [95% CI]", "calibration slope (1 = ideal)",
                                     "calibration intercept (0 = ideal)", "ECE", "Brier"]):
    ax.barh(np.arange(len(M)), M[col], color=colors, alpha=.85)
    if col == "AUC":
        ax.errorbar(M.AUC, np.arange(len(M)), xerr=[M.AUC - M.AUC_lo, M.AUC_hi - M.AUC], fmt="none", ecolor="k", lw=.7)
        ax.set_xlim(0.4, 0.8)
    if ref_line is not None:
        ax.axvline(ref_line, color="k", lw=.7, ls="--")
    ax.set_title(title, fontsize=9)
axes[0].set_yticks(np.arange(len(M))); axes[0].set_yticklabels(M.model, fontsize=7); axes[0].invert_yaxis()
handles = [plt.Rectangle((0, 0), 1, 1, color=CMAP(i % 10)) for i in range(len(GROUPS))]
fig.legend(handles, GROUPS, loc="lower center", ncol=len(GROUPS), fontsize=7.5, frameon=False)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(os.path.join(FIG, "all_models_calibration_summary.png"), dpi=130); plt.close()

# 3. 2×2 confusion matrices at each fold's dev threshold
nc = 7
nr = int(np.ceil(len(M) / nc))
fig, axes = plt.subplots(nr, nc, figsize=(2.35 * nc, 2.55 * nr), squeeze=False)
for ax, (_, r) in zip(axes.ravel(), M.iterrows()):
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    rate = cm / cm.sum(1, keepdims=True)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                    color="white" if rate[i, j] > .55 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred surv", "pred death"], fontsize=6)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["survived", "died"], fontsize=6)
    c = CMAP(GROUPS.index(r.group) % 10)
    for s in ax.spines.values():
        s.set_edgecolor(c); s.set_linewidth(2.2)
    ax.set_title(f"{r.model}\nAUC {r.AUC:.3f} · BalAcc {r.BalAcc:.3f}", fontsize=6.8)
for ax in axes.ravel()[len(M):]:
    ax.axis("off")
fig.legend(handles, GROUPS, loc="lower center", ncol=len(GROUPS), fontsize=7.5, frameon=False)
fig.suptitle("2×2 confusion matrices, pooled out-of-fold at each fold's dev-chosen threshold "
             "(row-normalised; frame colour = group; * = label-fitted head)", fontsize=10)
plt.tight_layout(rect=(0, 0.03, 1, 0.97))
plt.savefig(os.path.join(FIG, "all_models_confusion_matrices.png"), dpi=130); plt.close()

save_json({"models": [n for n, _, _ in REG], "groups": GROUPS, "n": N, "deaths": int(Y.sum())},
          os.path.join(OUT, "config.json"))
pd.set_option("display.width", 220)
print(M[["model", "AUC", "AUC_lo", "AUC_hi", "p_DeLong", "Brier", "ECE", "cal_slope", "cal_intercept",
         "E_O", "Sens", "Spec", "BalAcc"]].round(3).to_string(index=False))
