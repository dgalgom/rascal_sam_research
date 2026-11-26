"""
Step 07 — Aggregate all experiments, compare against the baselines and the
original published-notebook results, produce tables and figures.

Pooled out-of-fold (OOF) evaluation: test predictions of the 4 outer folds are
concatenated (as in the original notebook 04). Threshold metrics use each fold's
DEV-chosen threshold applied to its own test fold.
"Selected" pipelines apply, per fold, the variant that the dev-only selection rule
picked — these are the honest estimates of what each WSP strategy delivers.
"""
import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

from common import DATA, RESULTS, FIGURES, save_json, SEG
from wsp_lib import (bootstrap_ci, paired_bootstrap_delta, delong_test, threshold_metrics, ece)

# Original repository results (notebook 04 output, expert segmentation, 3 seeds x 10
# checkpoints, threshold chosen on the TEST fold). Reported for reference only.
ORIGINAL = {"AUC": (0.649, 0.588, 0.704), "AUPRC": (0.146, 0.104, 0.193), "BalAcc": (0.670, 0.621, 0.716),
            "Recall": (0.693, 0.600, 0.779), "Specificity": (0.646, 0.618, 0.675), "F1": (0.259, 0.206, 0.309),
            "F2": (0.414, 0.345, 0.478), "MCC": (0.198, 0.139, 0.255), "Precision": (0.160, 0.124, 0.195)}

df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
Y = df["label"].values
VIEW = df["ViewPosition"].fillna("NA").values

summ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "*_fold?_summary.csv")))])
preds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "preds", "*_preds.csv.gz")))])
preds = preds[preds.variant != "tmp"]
test = preds[preds.role == "test"]
folds = sorted(test.fold.unique())

# --------------------------------------------------------------- selections
sel = {}
for f in folds:
    for p in glob.glob(os.path.join(RESULTS, f"*_fold{f}_selection.json")):
        s = json.load(open(p))
        for fam in ("E1b", "E1c", "E3b", "E2a", "E2b", "E2c"):
            if fam in s:
                sel.setdefault(fam, {})[f] = s[fam]


def oof(variant_by_fold, exp_by_fold=None):
    parts = []
    for f in folds:
        v = variant_by_fold[f] if isinstance(variant_by_fold, dict) else variant_by_fold
        d = test[(test.fold == f) & (test.variant == v)]
        if exp_by_fold:
            d = d[d.exp == exp_by_fold]
        if v.startswith("B_") and d.exp.nunique() > 1:      # baselines exist in both experiment files
            d = d[d.exp == d.exp.iloc[0]]
        parts.append(d)
    d = pd.concat(parts).sort_values("idx")
    return d.idx.values, d.prob.values, (d.prob.values >= d.threshold.values).astype(int)


pipelines = {"B_single (baseline: best dev checkpoint)": "B_single",
             "B_ensemble10 (baseline: 10-ckpt ensemble)": "B_ensemble10",
             "E1a_erase_view": "E1a_erase_view", "E1a_erase_scanner": "E1a_erase_scanner",
             "E1a_erase_both": "E1a_erase_both",
             "E1b_sparse (dev-selected k)": sel.get("E1b"), "E1c_prior (dev-selected λ)": sel.get("E1c"),
             "E1d_bias_prior_shift": "E1d_bias_prior_shift",
             "E3a_programmed_zero_shot": "E3a_programmed_zero_shot",
             "E3b_fusion (dev-selected γ)": sel.get("E3b"),
             "E2a_wiseft (dev-selected α)": sel.get("E2a"), "E2b_block_revert (dev-selected)": sel.get("E2b"),
             "E2c_greedy_soup": sel.get("E2c"), "E2c_uniform_soup": "E2c_uniform_soup_e2-10",
             "E2d_ens10_epoch1_repaired": "E2d_ens10_epoch1_repaired", "E2d_ens9_drop_epoch1": "E2d_ens9_drop_epoch1",
             "E2d_epoch1_alone_before_repair": "E2d_epoch1_alone_before_repair",
             "E2d_epoch1_alone_after_repair": "E2d_epoch1_alone_after_repair"}
pipelines = {k: v for k, v in pipelines.items() if v is not None and
             (isinstance(v, dict) or v in set(test.variant))}

base_idx, base_p, _ = oof("B_single")
ens_idx, ens_p, _ = oof("B_ensemble10")
assert (base_idx == ens_idx).all()
y = Y[base_idx]
rows, store = [], {}
for name, v in pipelines.items():
    idx, p, yb = oof(v)
    assert (idx == base_idx).all()
    store[name] = p
    ci = bootstrap_ci(y, p, yb)
    tm = threshold_metrics(y, p, 0.5) if False else None
    r = {"pipeline": name}
    for k, (m, lo, hi) in ci.items():
        r[k] = m; r[f"{k}_lo"] = lo; r[f"{k}_hi"] = hi
    r["AUC_point"] = roc_auc_score(y, p)
    r["AUPRC_point"] = average_precision_score(y, p)
    r["ECE"] = ece(y, p)
    ap = VIEW[idx] == "AP"
    r["AUC_within_AP"] = roc_auc_score(y[ap], p[ap])
    m = np.isin(VIEW[idx], ["AP", "PA"])
    r["view_leak_AUC"] = roc_auc_score(VIEW[idx][m] == "AP", p[m])
    pf = summ[summ.variant.isin(list(v.values()) if isinstance(v, dict) else [v])]
    if isinstance(v, dict):
        pf = pd.concat([summ[(summ.fold == f) & (summ.variant == v[f])].head(1) for f in folds])
    else:
        pf = pf.drop_duplicates(["fold", "variant"])
    r["per_fold_AUC_mean"] = pf["test_AUC"].mean(); r["per_fold_AUC_sd"] = pf["test_AUC"].std()
    for refname, refp in (("vs_single", base_p), ("vs_ens10", ens_p)):
        d, lo, hi, pe = paired_bootstrap_delta(y, refp, p)
        _, zz, pdl = delong_test(y, refp, p)
        r[f"dAUC_{refname}"] = d; r[f"dAUC_{refname}_lo"] = lo; r[f"dAUC_{refname}_hi"] = hi
        r[f"p_boot_{refname}"] = pe; r[f"p_delong_{refname}"] = pdl
    if isinstance(v, dict):
        r["selected_variants"] = json.dumps({int(k): vv for k, vv in v.items()})
    rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(RESULTS, "final_comparison_pooled_oof.csv"), index=False)

# all individual variants (per-fold mean and pooled AUC) — descriptive, includes non-selected grid points
grid = []
for (exp, v), g in summ.groupby(["exp", "variant"]):
    if v == "tmp":
        continue
    idx, p, _ = oof(v, exp)
    grid.append({"exp": exp, "variant": v, "dev_AUC_mean": g.dev_AUC.mean(), "test_AUC_fold_mean": g.test_AUC.mean(),
                 "test_AUC_fold_sd": g.test_AUC.std(), "pooled_test_AUC": roc_auc_score(Y[idx], p),
                 "pooled_test_AUPRC": average_precision_score(Y[idx], p),
                 "test_Brier_mean": g.test_Brier.mean(), "test_ECE_mean": g.test_ECE.mean(),
                 "test_BalAcc_mean": g.test_BalAcc.mean(),
                 "AUC_within_AP_mean": g.get("test_AUC_within_AP", pd.Series([np.nan])).mean(),
                 "view_leak_mean": g.get("test_view_leak_AUC(AP_vs_PA)", pd.Series([np.nan])).mean()})
grid = pd.DataFrame(grid)
grid.to_csv(os.path.join(RESULTS, "all_variants_grid.csv"), index=False)

# --------------------------------------------------------------- markdown table
def fmt(r, k):
    return f"{r[k]:.3f} [{r[k+'_lo']:.3f}, {r[k+'_hi']:.3f}]"


lines = ["| Pipeline | AUC [95% CI] | AUPRC | BalAcc | Sens | Spec | F2 | MCC | Brier | ΔAUC vs single [95% CI] (p_DeLong) | AUC within AP | View-leak AUC |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in res.iterrows():
    lines.append(f"| {r.pipeline} | {fmt(r,'AUC')} | {r.AUPRC_point:.3f} | {r.BalAcc:.3f} | {r.Recall:.3f} | "
                 f"{r.Specificity:.3f} | {r.F2:.3f} | {r.MCC:.3f} | {r.Brier:.3f} | "
                 f"{r.dAUC_vs_single:+.3f} [{r.dAUC_vs_single_lo:+.3f}, {r.dAUC_vs_single_hi:+.3f}] ({r.p_delong_vs_single:.3f}) | "
                 f"{r.AUC_within_AP:.3f} | {r.view_leak_AUC:.3f} |")
lines.append(f"| *Original repo (3 seeds×10 ckpts, test-fold threshold)* | {ORIGINAL['AUC'][0]:.3f} [{ORIGINAL['AUC'][1]:.3f}, {ORIGINAL['AUC'][2]:.3f}] | "
             f"{ORIGINAL['AUPRC'][0]:.3f} | {ORIGINAL['BalAcc'][0]:.3f} | {ORIGINAL['Recall'][0]:.3f} | {ORIGINAL['Specificity'][0]:.3f} | "
             f"{ORIGINAL['F2'][0]:.3f} | {ORIGINAL['MCC'][0]:.3f} | – | – | – | – |")
open(os.path.join(RESULTS, "final_comparison_table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# --------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 10})
# 1. forest plot of ΔAUC vs baseline single
fig, ax = plt.subplots(figsize=(8, 0.45 * len(res) + 1))
rr = res.iloc[::-1]
ax.errorbar(rr.dAUC_vs_single, range(len(rr)), xerr=[rr.dAUC_vs_single - rr.dAUC_vs_single_lo,
            rr.dAUC_vs_single_hi - rr.dAUC_vs_single], fmt="o", color="#2f5f8a", capsize=3)
ax.axvline(0, color="k", lw=.7)
ax.set_yticks(range(len(rr))); ax.set_yticklabels(rr.pipeline)
ax.set_xlabel("ΔAUC vs baseline single checkpoint (pooled OOF, paired bootstrap 95% CI)")
plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "forest_delta_auc.png"), dpi=130); plt.close()

# 2. ROC curves of key pipelines
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for name in list(store)[:2] + [n for n in store if n.startswith(("E1a_erase_view", "E2a", "E2c_greedy", "E3a", "E3b"))]:
    fpr, tpr, _ = roc_curve(y, store[name])
    ax.plot(fpr, tpr, lw=1.4, label=f"{name.split(' (')[0]} ({roc_auc_score(y, store[name]):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=.6); ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity")
ax.legend(fontsize=7, loc="lower right"); ax.set_title(f"Pooled OOF ROC ({SEG} segmentation)")
plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "roc_key_pipelines.png"), dpi=130); plt.close()

# 3. WiSE-FT curve and sparse-k curve
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
g2 = grid[grid.exp == "E2_backbone"]
for suf, ls in (("", "--"), ("_bnrecal", "-")):
    al, dv, tt = [], [], []
    for a in (0.5, 0.75, 1.0, 1.25, 1.5):
        v = ("B_single" + suf) if a == 1.0 else f"E2a_alpha{a}{suf}"
        rw = g2[g2.variant == v]
        if len(rw):
            al.append(a); dv.append(rw.dev_AUC_mean.iloc[0]); tt.append(rw.test_AUC_fold_mean.iloc[0])
    ax[0].plot(al, dv, "o" + ls, color="#999", label=f"dev{suf or ' (no recal)'}")
    ax[0].plot(al, tt, "o" + ls, color="#2f5f8a", label=f"test{suf or ' (no recal)'}")
ax[0].set_xlabel("α  (θ_pre + α·τ)"); ax[0].set_ylabel("AUC (mean of folds)"); ax[0].legend(fontsize=7)
ax[0].set_title("E2a WiSE-FT interpolation / extrapolation")
g1 = grid[grid.exp == "E1E3_head"]
ks = [8, 16, 32, 64, 128, 256, 512, 1024]
dv = [g1[g1.variant == (f"E1b_sparse_k{k}" if k < 1024 else "B_single")].dev_AUC_mean.iloc[0] for k in ks]
tt = [g1[g1.variant == (f"E1b_sparse_k{k}" if k < 1024 else "B_single")].test_AUC_fold_mean.iloc[0] for k in ks]
ax[1].semilogx(ks, dv, "o-", color="#999", label="dev"); ax[1].semilogx(ks, tt, "o-", color="#2f5f8a", label="test")
ax[1].set_xlabel("channels kept in head (k)"); ax[1].set_title("E1b sparse head"); ax[1].legend()
lams = [0, 0.25, 0.5, 1.0, 2.0]
dv = [g1[g1.variant == (f"E1c_prior_lambda{l}" if l else "B_single")].dev_AUC_mean.iloc[0] for l in lams]
tt = [g1[g1.variant == (f"E1c_prior_lambda{l}" if l else "B_single")].test_AUC_fold_mean.iloc[0] for l in lams]
ax[2].plot(lams, dv, "o-", color="#999", label="dev"); ax[2].plot(lams, tt, "o-", color="#2f5f8a", label="test")
ax[2].set_xlabel("λ (weight of clinical prior direction)"); ax[2].set_title("E1c concept-prior blend"); ax[2].legend()
plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "edit_strength_curves.png"), dpi=130); plt.close()

# 4. calibration: baseline vs bias prior-shift
fig, ax = plt.subplots(figsize=(5, 5))
for name in ("B_single (baseline: best dev checkpoint)", "E1d_bias_prior_shift"):
    p = store[name]
    bins = np.quantile(p, np.linspace(0, 1, 11)); bins[-1] += 1e-9
    b = np.digitize(p, bins[1:-1])
    ax.plot([p[b == i].mean() for i in range(10)], [y[b == i].mean() for i in range(10)], "o-",
            label=f"{name.split(' (')[0]} (Brier {np.mean((p-y)**2):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=.6); ax.set_xlabel("mean predicted risk"); ax.set_ylabel("observed 30-day mortality")
ax.legend(fontsize=8); ax.set_title("Calibration (pooled OOF, deciles)")
plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "calibration_bias_edit.png"), dpi=130); plt.close()

# 5. shortcut reliance vs within-view discrimination
fig, ax = plt.subplots(figsize=(6, 4.5))
for _, r in res.iterrows():
    ax.scatter(r.view_leak_AUC, r.AUC_within_AP, s=30)
    ax.annotate(r.pipeline.split(" (")[0], (r.view_leak_AUC, r.AUC_within_AP), fontsize=7)
ax.set_xlabel("view-leak AUC (score predicts AP vs PA)  ← less shortcut"); ax.set_ylabel("mortality AUC within AP images")
plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "shortcut_vs_within_view_auc.png"), dpi=130); plt.close()
print("saved", RESULTS, FIGURES)
