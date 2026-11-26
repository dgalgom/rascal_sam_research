"""
Step 08 — Standard comparison package (METHODS §5b; DECISION_LOG D18–D20).

Built only from existing per-image predictions (results/preds/*_preds.csv.gz):
no network is re-run. For the baselines and every weight-space-programmed (WSP)
network it produces:

  1. performance metrics, per fold and pooled out-of-fold (OOF);
  2. 2×2 confusion matrices at each fold's dev-chosen threshold;
  3. per-image prediction dataframes for error analysis (hard cases, flips vs the
     baselines with McNemar's test, error rates by view / scanner / failed segmentation);
  4. weighted ensembles of the dev-selected edit families
     (weights from dev AUC, per fold and pooled across folds) plus a uniform control;
  5. a sensitivity analysis excluding the 12 failed expert segmentations (D17b, D19).

Every choice (member scaling, weights, calibration, threshold) uses dev data only.
Outputs: results/comparison/, figures/comparison_*.png
"""
import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression

from common import DATA, RESULTS, FIGURES, save_json, seg_data, SEG
from wsp_lib import bootstrap_ci, paired_bootstrap_delta, delong_test, full_metrics, dev_threshold, ece

OUT = os.path.join(RESULTS, "comparison")
os.makedirs(OUT, exist_ok=True)
NBOOT = int(os.environ.get("NBOOT", 1000))
EPS = 1e-6
DUP_R = 0.9999            # members whose dev AND test z-logits correlate above this are the same network

# ------------------------------------------------------------------ data
df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
Y = df["label"].values
TESTFOLD = df["fold"].values
VIEW = df["ViewPosition"].fillna("NA").values
_st = np.load(seg_data("image_intensity_stats.npy"))  # lung region of this condition: mean, std, non-zero fraction
# The sensitivity set is always the 12 failed *expert* segmentations (11 all-black + 1 near-empty, D17b),
# in every condition, so that conditions are compared on identical image sets (D30). SAM segments all 12.
FAILED = np.nan_to_num(np.load(os.path.join(DATA, "image_intensity_stats.npy"))[:, 2]) < 0.05
_root_counts = df["uid_root"].value_counts()
SCANNER = df["uid_root"].where(df["uid_root"].map(_root_counts) >= 50, "other").fillna("NA").values

P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "preds", "*_preds.csv.gz")))])
P = P[P.variant != "tmp"].drop_duplicates(["fold", "variant", "role", "idx"])  # B_single is in both exp files
FOLDS = sorted(P.fold.unique())
G = {k: g.sort_values("idx") for k, g in P.groupby(["fold", "variant", "role"])}

sel = {}
for f in FOLDS:
    for p in glob.glob(os.path.join(RESULTS, f"*_fold{f}_selection.json")):
        s = json.load(open(p))
        for fam in ("E1b", "E1c", "E3b", "E2a", "E2b", "E2c"):
            if fam in s:
                sel.setdefault(fam, {})[f] = s[fam]

# name, group, variant (str, or {fold: variant} for dev-selected families)
MODELS = [
    ("B_single", "baseline", "B_single"),
    ("B_ensemble10", "baseline", "B_ensemble10"),
    ("E1a_erase_view", "diagnostic", "E1a_erase_view"),
    ("E1a_erase_scanner", "diagnostic", "E1a_erase_scanner"),
    ("E1a_erase_both", "diagnostic", "E1a_erase_both"),
    ("E1b_sparse", "edit", sel["E1b"]),
    ("E1c_prior", "edit", sel["E1c"]),
    ("E1d_bias_shift", "edit", "E1d_bias_prior_shift"),
    ("E1e_rank1_keep_PC1", "diagnostic", "E1e_rank1_keep_PC1"),
    ("E1e_remove_PC1", "diagnostic", "E1e_remove_PC1"),
    ("E3a_zero_shot", "edit", "E3a_programmed_zero_shot"),
    ("E3b_fusion", "edit", sel["E3b"]),
    ("E2a_wiseft", "edit", sel["E2a"]),
    ("E2b_block_revert", "edit", sel["E2b"]),
    ("E2c_greedy_soup", "edit", sel["E2c"]),
    ("E2c_uniform_soup", "edit", "E2c_uniform_soup_e2-10"),
    ("E2d_ens10_epoch1_repaired", "edit", "E2d_ens10_epoch1_repaired"),
    ("E2d_ens9_drop_epoch1", "edit", "E2d_ens9_drop_epoch1"),
    ("E2d_epoch1_before_repair", "diagnostic", "E2d_epoch1_alone_before_repair"),
    ("E2d_epoch1_after_repair", "diagnostic", "E2d_epoch1_alone_after_repair"),
    ("REF_contrast_only", "reference", "REF_contrast_only"),
    ("REF_metadata_only", "reference", "REF_metadata_only"),
]
GROUP = {m: g for m, g, _ in MODELS}
# Ensemble members: B_single + the dev-selected variant of each edit family (D20). B_ensemble10 excluded.
MEMBERS = ["B_single", "E1b_sparse", "E1c_prior", "E1d_bias_shift", "E3b_fusion",
           "E2a_wiseft", "E2b_block_revert", "E2c_greedy_soup", "E2c_uniform_soup"]
ENSEMBLES = ["ENS_weighted_perfold", "ENS_weighted_pooled", "ENS_uniform"]

# D[model][fold] = dict(variant, dev_idx, dev_p, test_idx, test_p, thr)
D = {}
for name, group, spec in MODELS:
    D[name] = {}
    for f in FOLDS:
        v = spec[f] if isinstance(spec, dict) else spec
        dv, te = G[(f, v, "dev")], G[(f, v, "test")]
        D[name][f] = {"variant": v, "dev_idx": dv.idx.values, "dev_p": dv.prob.values,
                      "test_idx": te.idx.values, "test_p": te.prob.values, "thr": float(te.threshold.iloc[0])}
        assert (TESTFOLD[te.idx.values] == f).all() and (TESTFOLD[dv.idx.values] != f).all()


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def norm_w(raw):
    w = np.clip(np.asarray(raw, float), 0, None)
    return w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)


# ------------------------------------------------------------------ 4. weighted ensembles
# Each member's logit is z-scored with that fold's dev mean/SD (edits change calibration).
Z = {}
for m in MEMBERS:
    for f in FOLDS:
        d = D[m][f]
        ld, lt = logit(d["dev_p"]), logit(d["test_p"])
        mu, sd = ld.mean(), ld.std()
        Z[m, f] = ((ld - mu) / sd, (lt - mu) / sd)
        assert (d["dev_idx"] == D["B_single"][f]["dev_idx"]).all()
        assert (d["test_idx"] == D["B_single"][f]["test_idx"]).all()


def pooled_dev_auc(m, k):
    """Member AUC on the dev predictions of all 4 folds, pooled, after dropping every dev
    image that belongs to test fold k (other folds' dev splits contain fold-k test images)."""
    zs, ys = [], []
    for j in FOLDS:
        di = D[m][j]["dev_idx"]
        keep = TESTFOLD[di] != k
        zs.append(Z[m, j][0][keep]); ys.append(Y[di][keep])
    y, z = np.concatenate(ys), np.concatenate(zs)
    return roc_auc_score(y, z), len(y), int(y.sum())


wrows, ens_preds = [], []
for k in FOLDS:
    di, ti = D["B_single"][k]["dev_idx"], D["B_single"][k]["test_idx"]
    yd = Y[di]
    kept, merged = [], {}
    for m in MEMBERS:
        zd, zt = Z[m, k]
        dup = next((q for q in kept if np.corrcoef(zd, Z[q, k][0])[0, 1] > DUP_R
                    and np.corrcoef(zt, Z[q, k][1])[0, 1] > DUP_R), None)
        if dup:
            merged[m] = dup
        else:
            kept.append(m)
    auc_fold = {m: roc_auc_score(yd, Z[m, k][0]) for m in MEMBERS}
    auc_pool = {m: pooled_dev_auc(m, k) for m in MEMBERS}
    raw = {"ENS_weighted_perfold": [auc_fold[m] - 0.5 for m in kept],
           "ENS_weighted_pooled": [auc_pool[m][0] - 0.5 for m in kept],
           "ENS_uniform": [1.0] * len(kept)}
    for scheme, r in raw.items():
        w = norm_w(r)
        sd_ = sum(wi * Z[m, k][0] for wi, m in zip(w, kept))
        st_ = sum(wi * Z[m, k][1] for wi, m in zip(w, kept))
        platt = LogisticRegression(penalty=None).fit(sd_[:, None], yd)      # 2-param Platt scaling on dev
        pd_, pt_ = platt.predict_proba(sd_[:, None])[:, 1], platt.predict_proba(st_[:, None])[:, 1]
        thr = dev_threshold(yd, pd_)
        D.setdefault(scheme, {})[k] = {"variant": scheme, "dev_idx": di, "dev_p": pd_, "test_idx": ti,
                                       "test_p": pt_, "thr": thr}
        for role, ii, pp in (("dev", di, pd_), ("test", ti, pt_)):
            ens_preds.append(pd.DataFrame({"exp": "ENS", "fold": k, "variant": scheme, "role": role,
                                           "idx": ii, "prob": pp, "threshold": thr}))
        wmap = dict(zip(kept, w))
        for m in MEMBERS:
            wrows.append({"fold": k, "scheme": scheme, "member": m, "variant": D[m][k]["variant"],
                          "dev_AUC_fold": auc_fold[m], "dev_AUC_pooled_excl_testfold": auc_pool[m][0],
                          "pooled_dev_n": auc_pool[m][1], "pooled_dev_pos": auc_pool[m][2],
                          "merged_into": merged.get(m, ""), "weight": wmap.get(m, 0.0),
                          "platt_slope": float(platt.coef_[0, 0]), "platt_intercept": float(platt.intercept_[0]),
                          "dev_threshold": thr})
for s in ENSEMBLES:
    GROUP[s] = "ensemble"
W = pd.DataFrame(wrows)
W.to_csv(os.path.join(OUT, "ensemble_weights.csv"), index=False)
pd.concat(ens_preds).to_csv(os.path.join(OUT, "ensemble_preds.csv.gz"), index=False)

ALL = [m for m, _, _ in MODELS] + ENSEMBLES
CORE = ["B_single", "B_ensemble10"] + MEMBERS[1:] + ENSEMBLES   # models used for hard-case analysis


def oof(m):
    idx = np.concatenate([D[m][f]["test_idx"] for f in FOLDS])
    p = np.concatenate([D[m][f]["test_p"] for f in FOLDS])
    t = np.concatenate([np.full(len(D[m][f]["test_idx"]), D[m][f]["thr"]) for f in FOLDS])
    o = np.argsort(idx)
    assert (idx[o] == np.arange(len(df))).all()
    return p[o], t[o]


PRB, THR, PRED = {}, {}, {}
for m in ALL:
    PRB[m], THR[m] = oof(m)
    PRED[m] = (PRB[m] >= THR[m]).astype(int)


def cm(y, yb):
    tn, fp = int(((y == 0) & (yb == 0)).sum()), int(((y == 0) & (yb == 1)).sum())
    fn, tp = int(((y == 1) & (yb == 0)).sum()), int(((y == 1) & (yb == 1)).sum())
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "TNR(spec)": tn / max(tn + fp, 1), "FPR": fp / max(tn + fp, 1),
            "FNR": fn / max(fn + tp, 1), "TPR(sens)": tp / max(fn + tp, 1),
            "PPV": tp / max(tp + fp, 1), "NPV": tn / max(tn + fn, 1)}


# ------------------------------------------------------------------ 1. metrics (pooled OOF) + sensitivity
def pooled_metrics(mask, tag):
    rows = []
    y = Y[mask]
    for m in ALL:
        p, yb = PRB[m][mask], PRED[m][mask]
        r = {"model": m, "group": GROUP[m], "subset": tag, "n": int(mask.sum()), "n_pos": int(y.sum())}
        for key, (mu, lo, hi) in bootstrap_ci(y, p, yb, n=NBOOT).items():
            r[key] = mu; r[f"{key}_lo"] = lo; r[f"{key}_hi"] = hi
        r["AUC_point"] = roc_auc_score(y, p)
        r["AUPRC_point"] = average_precision_score(y, p)
        r["ECE"] = ece(y, p)
        ap = VIEW[mask] == "AP"
        r["AUC_within_AP"] = roc_auc_score(y[ap], p[ap])
        vm = np.isin(VIEW[mask], ["AP", "PA"])
        r["view_leak_AUC"] = roc_auc_score(VIEW[mask][vm] == "AP", p[vm])
        for ref in ("B_single", "B_ensemble10"):
            d, lo, hi, pe = paired_bootstrap_delta(y, PRB[ref][mask], p, n=NBOOT)
            _, _, pdl = delong_test(y, PRB[ref][mask], p)
            r[f"dAUC_vs_{ref}"] = d; r[f"dAUC_vs_{ref}_lo"] = lo; r[f"dAUC_vs_{ref}_hi"] = hi
            r[f"p_boot_vs_{ref}"] = pe; r[f"p_delong_vs_{ref}"] = pdl
        r.update({f"cm_{k}": v for k, v in cm(y, yb).items()})
        rows.append(r)
    return pd.DataFrame(rows)


ALLMASK = np.ones(len(df), bool)
print(f"pooled metrics (NBOOT={NBOOT}) ...", flush=True)
MET = pooled_metrics(ALLMASK, "all")
MET.to_csv(os.path.join(OUT, "metrics_pooled_oof.csv"), index=False)
print("sensitivity: excluding failed segmentations ...", flush=True)
SENS = pooled_metrics(~FAILED, "excl_failed_seg")
SENS.to_csv(os.path.join(OUT, "metrics_pooled_oof_excl_failed_seg.csv"), index=False)

# per-fold metrics + per-fold 2×2
pf = []
for m in ALL:
    for f in FOLDS:
        d = D[m][f]
        yt, yd = Y[d["test_idx"]], Y[d["dev_idx"]]
        r = {"model": m, "group": GROUP[m], "fold": f, "variant": d["variant"],
             "dev_AUC": roc_auc_score(yd, d["dev_p"])}
        r.update({f"test_{k}": v for k, v in full_metrics(yt, d["test_p"], d["thr"]).items()})
        r.update({f"cm_{k}": v for k, v in cm(yt, (d["test_p"] >= d["thr"]).astype(int)).items()})
        pf.append(r)
PF = pd.DataFrame(pf)
PF.to_csv(os.path.join(OUT, "metrics_per_fold.csv"), index=False)

# ------------------------------------------------------------------ 2. confusion matrices (long format)
cmr = []
for m in ALL:
    for f in FOLDS + ["pooled"]:
        mk = ALLMASK if f == "pooled" else TESTFOLD == f
        r = {"model": m, "group": GROUP[m], "fold": f,
             "threshold": np.nan if f == "pooled" else D[m][f]["thr"]}
        r.update(cm(Y[mk], PRED[m][mk]))
        cmr.append(r)
CM = pd.DataFrame(cmr)
CM.to_csv(os.path.join(OUT, "confusion_matrices.csv"), index=False)

# ------------------------------------------------------------------ 3. per-image prediction dataframes
OUTC = np.array(["TN", "FP", "FN", "TP"])
base = pd.DataFrame({"idx": np.arange(len(df)), "PATIENT_ID": df.PATIENT_ID, "Filename": df.Filename,
                     "test_fold": TESTFOLD, "label": Y, "ViewPosition": VIEW, "Modality": df.Modality,
                     "uid_root": df.uid_root, "scanner_group": SCANNER,
                     "lungbox_mean": _st[:, 0], "lungbox_contrast_std": _st[:, 1],
                     "lungbox_nonzero_frac": _st[:, 2], "failed_segmentation": FAILED})
wide = base.copy()
long_parts = []
for m in ALL:
    oc = OUTC[2 * Y + PRED[m]]
    wide[f"{m}__prob"] = PRB[m]; wide[f"{m}__thr"] = THR[m]
    wide[f"{m}__pred"] = PRED[m]; wide[f"{m}__outcome"] = oc
    long_parts.append(base[["idx", "test_fold", "label"]].assign(
        model=m, group=GROUP[m], variant=[D[m][f]["variant"] for f in TESTFOLD],
        prob=PRB[m], threshold=THR[m], pred=PRED[m], outcome=oc, correct=PRED[m] == Y))
wrong = np.stack([PRED[m] != Y for m in CORE], 1)
wide["n_core_models"] = len(CORE)
wide["n_core_wrong"] = wrong.sum(1)
wide["hard_case_all_wrong"] = wrong.all(1)
wide["all_core_correct"] = ~wrong.any(1)
wide.to_csv(os.path.join(OUT, "predictions_oof_wide.csv.gz"), index=False)
LONG = pd.concat(long_parts)
LONG.to_csv(os.path.join(OUT, "predictions_oof_long.csv.gz"), index=False)
fails = LONG[LONG.model.isin(CORE) & ~LONG.correct].merge(
    base.drop(columns=["test_fold", "label"]), on="idx")
fails.to_csv(os.path.join(OUT, "failed_predictions_core.csv.gz"), index=False)
keep_cols = list(base.columns) + ["n_core_wrong"] + [f"{m}__prob" for m in ("B_single", "B_ensemble10", "ENS_weighted_perfold")]
hard = wide[wide.hard_case_all_wrong][keep_cols].sort_values(["label", "B_single__prob"])
hard.to_csv(os.path.join(OUT, "hard_cases.csv"), index=False)
base[FAILED].assign(**{f"{m}__prob": PRB[m][FAILED] for m in ("B_single", "B_ensemble10")}).to_csv(
    os.path.join(OUT, "failed_segmentations_manifest.csv"), index=False)

# flips vs each baseline + exact McNemar test on paired errors
fl = []
for ref in ("B_single", "B_ensemble10"):
    rc = PRED[ref] == Y
    for m in ALL:
        if m == ref:
            continue
        mc = PRED[m] == Y
        fixed, broken = rc.__invert__() & mc, rc & ~mc
        b, c = int(broken.sum()), int(fixed.sum())
        def mcn(bb, cc):
            return stats.binomtest(min(bb, cc), bb + cc, 0.5).pvalue if bb + cc else 1.0
        fdth, ndth = int((fixed & (Y == 1)).sum()), int((broken & (Y == 1)).sum())
        fsur, nsur = int((fixed & (Y == 0)).sum()), int((broken & (Y == 0)).sum())
        # With ~9:1 imbalance the overall test is dominated by survivors (specificity);
        # the per-class tests show whether sensitivity was traded for it.
        fl.append({"reference": ref, "model": m, "group": GROUP[m],
                   "errors_fixed": c, "errors_introduced": b, "net_fixed": c - b,
                   "deaths_now_caught": fdth, "deaths_now_missed": ndth,
                   "survivors_now_correct": fsur, "survivors_now_FP": nsur,
                   "pred_agreement": float((PRED[m] == PRED[ref]).mean()),
                   "p_mcnemar_all": mcn(b, c), "p_mcnemar_deaths": mcn(ndth, fdth),
                   "p_mcnemar_survivors": mcn(nsur, fsur)})
FL = pd.DataFrame(fl)
FL.to_csv(os.path.join(OUT, "flips_vs_baselines.csv"), index=False)

# error rates by stratum
sr = []
STRATA = {"view": VIEW, "scanner": SCANNER, "segmentation": np.where(FAILED, "failed", "ok")}
for m in CORE + ["REF_contrast_only", "REF_metadata_only"]:
    for sname, svals in STRATA.items():
        for lv in sorted(pd.unique(svals)):
            mk = svals == lv
            y, yb, p = Y[mk], PRED[m][mk], PRB[m][mk]
            sr.append({"model": m, "group": GROUP[m], "stratum": sname, "level": lv,
                       "n": int(mk.sum()), "n_pos": int(y.sum()), "mortality": y.mean(),
                       "pred_pos_rate": yb.mean(), "error_rate": (yb != y).mean(),
                       "FNR": ((yb == 0) & (y == 1)).sum() / max(y.sum(), 1),
                       "FPR": ((yb == 1) & (y == 0)).sum() / max((1 - y).sum(), 1),
                       "AUC": roc_auc_score(y, p) if 5 <= y.sum() < len(y) - 5 else np.nan})
SR = pd.DataFrame(sr)
SR.to_csv(os.path.join(OUT, "errors_by_stratum.csv"), index=False)

# member diversity: correlation of pooled z-scored test logits + binary disagreement
DIV = MEMBERS + ["B_ensemble10"]
zt_pool = {}
for m in DIV:
    zz = np.zeros(len(df))
    for f in FOLDS:
        d = D[m][f]
        ld = logit(d["dev_p"])
        zz[d["test_idx"]] = (logit(d["test_p"]) - ld.mean()) / ld.std()
    zt_pool[m] = zz
CORR = pd.DataFrame(np.corrcoef(np.stack([zt_pool[m] for m in DIV])), index=DIV, columns=DIV)
DIS = pd.DataFrame([[float((PRED[a] != PRED[b]).mean()) for b in DIV] for a in DIV], index=DIV, columns=DIV)
CORR.to_csv(os.path.join(OUT, "member_correlation.csv"))
DIS.to_csv(os.path.join(OUT, "member_disagreement.csv"))

# ------------------------------------------------------------------ figures
INK, MUTED, ACCENT, NEUTRAL = "#1f2328", "#6e7781", "#c2410c", "#2f5f8a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

# confusion-matrix small multiples (pooled OOF), colour = row-normalised rate
ncol = 5
nrow = int(np.ceil(len(CORE) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.6 * nrow))
for ax, m in zip(axs.flat, CORE):
    r = CM[(CM.model == m) & (CM.fold == "pooled")].iloc[0]
    mat = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    rate = mat / mat.sum(1, keepdims=True)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]}\n{rate[i, j]:.2f}", ha="center", va="center",
                    color="white" if rate[i, j] > 0.55 else INK, fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred survive", "pred death"], fontsize=7)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["survived", "died"], fontsize=7)
    ax.set_title(m, fontsize=8, color=ACCENT if m in ENSEMBLES else INK)
for ax in list(axs.flat)[len(CORE):]:
    ax.axis("off")
fig.suptitle("Pooled OOF 2×2 matrices at each fold's dev threshold (count, row rate)", color=INK)
plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "comparison_confusion_matrices.png"), dpi=130); plt.close()

# member correlation heatmap
fig, ax = plt.subplots(figsize=(7.5, 6.5))
ax.imshow(CORR.values, cmap="Blues", vmin=0, vmax=1)
for i in range(len(DIV)):
    for j in range(len(DIV)):
        v = CORR.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK)
ax.set_xticks(range(len(DIV))); ax.set_xticklabels(DIV, rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(DIV))); ax.set_yticklabels(DIV, fontsize=7)
ax.set_title("Ensemble-member diversity: correlation of z-scored test logits (pooled OOF)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "comparison_member_correlation.png"), dpi=130); plt.close()

# forest plot ΔAUC vs B_single
fr = MET[MET.model != "B_single"].iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 0.36 * len(fr) + 1.2))
for i, (_, r) in enumerate(fr.iterrows()):
    c = ACCENT if r.group == "ensemble" else NEUTRAL
    ax.errorbar(r.dAUC_vs_B_single, i, xerr=[[r.dAUC_vs_B_single - r.dAUC_vs_B_single_lo],
                [r.dAUC_vs_B_single_hi - r.dAUC_vs_B_single]], fmt="o", color=c, ms=5, capsize=2, lw=1.2)
ax.axvline(0, color=MUTED, lw=.8)
ax.set_yticks(range(len(fr))); ax.set_yticklabels(fr.model, fontsize=8)
ax.set_xlabel("ΔAUC vs B_single (pooled OOF, paired bootstrap 95% CI); orange = weighted / uniform ensembles")
plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "comparison_forest_delta_auc.png"), dpi=130); plt.close()


# ------------------------------------------------------------------ markdown report
def md(frame, floatfmt="{:.3f}"):
    cols = list(frame.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return "\n".join(out)


def ci(r, k):
    return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"


def dauc(r, ref):
    return (f"{r[f'dAUC_vs_{ref}']:+.3f} [{r[f'dAUC_vs_{ref}_lo']:+.3f}, {r[f'dAUC_vs_{ref}_hi']:+.3f}] "
            f"(p={r[f'p_delong_vs_{ref}']:.3f})")


def headline(frame):
    return pd.DataFrame([{"model": r.model, "group": r.group, "AUC [95% CI]": ci(r, "AUC"),
                          "AUPRC": r.AUPRC_point, "BalAcc": r.BalAcc, "Sens": r.Recall, "Spec": r.Specificity,
                          "MCC": r.MCC, "Brier": r.Brier, "ΔAUC vs B_single": dauc(r, "B_single"),
                          "ΔAUC vs B_ens10": dauc(r, "B_ensemble10"), "AUC in AP": r.AUC_within_AP}
                         for _, r in frame.iterrows()])


cmp_ = CM[CM.fold == "pooled"][["model", "TN", "FP", "FN", "TP", "TPR(sens)", "TNR(spec)", "PPV", "NPV"]]
wsum = (W.groupby(["scheme", "member"]).agg(mean_weight=("weight", "mean"),
                                            folds_merged=("merged_into", lambda s: int((s != "").sum())),
                                            dev_AUC_fold_mean=("dev_AUC_fold", "mean"),
                                            dev_AUC_pooled_mean=("dev_AUC_pooled_excl_testfold", "mean"))
        .reset_index())
wpiv = wsum.pivot(index="member", columns="scheme", values="mean_weight").reindex(MEMBERS)
wpiv["dev_AUC_fold_mean"] = wsum.drop_duplicates("member").set_index("member").dev_AUC_fold_mean
wpiv["dev_AUC_pooled_mean"] = wsum.drop_duplicates("member").set_index("member").dev_AUC_pooled_mean
wpiv["folds_merged_as_duplicate"] = wsum.drop_duplicates("member").set_index("member").folds_merged
merges = W[(W.scheme == "ENS_uniform") & (W.merged_into != "")][["fold", "member", "variant", "merged_into"]]
flc = FL[(FL.reference == "B_single") & FL.model.isin(CORE)].drop(columns=["reference", "group"])
s_cmp = SENS.set_index("model")
sens_tab = pd.DataFrame([{"model": m, "AUC all": MET.set_index("model").loc[m, "AUC_point"],
                          "AUC excl. failed seg": s_cmp.loc[m, "AUC_point"],
                          "ΔAUC vs B_single (excl.)": dauc(s_cmp.loc[m], "B_single"),
                          "BalAcc excl.": s_cmp.loc[m, "BalAcc"]} for m in CORE + ["REF_contrast_only"]])
fseg = SR[(SR.stratum == "segmentation") & (SR.level == "failed")][["model", "n", "n_pos", "error_rate", "FNR", "FPR"]]
view = SR[(SR.stratum == "view") & SR.model.isin(["B_single", "B_ensemble10", "ENS_weighted_perfold",
                                                  "ENS_weighted_pooled", "E2c_uniform_soup"])]
hc = wide.hard_case_all_wrong
lines = [
    f"# Comparison package — {SEG} segmentation, seed 42",
    "",
    "Generated by `src/s08_compare.py` from existing predictions (METHODS §5b; D18–D20). "
    f"Pooled OOF over {len(df)} test images ({int(Y.sum())} deaths). Bootstrap n={NBOOT}. "
    "Thresholds: each fold's dev-chosen threshold.",
    "",
    "## 1. Performance (pooled OOF)",
    "",
    md(headline(MET)),
    "",
    "## 2. Pooled 2×2 confusion matrices (sum of the four folds)",
    "",
    md(cmp_), "",
    "Per-fold matrices: `confusion_matrices.csv`. Figure: `figures/comparison_confusion_matrices.png`.",
    "",
    "## 3. Weighted ensembles",
    "",
    "Mean weight per member over the 4 folds (0 = excluded or merged as a duplicate in that fold). "
    "`dev_AUC_pooled_mean` is computed on all four dev splits after removing the current test fold's images.",
    "",
    md(wpiv.reset_index()), "",
    "Members merged as duplicates of an earlier member (identical z-scored predictions):", "",
    md(merges) if len(merges) else "_none_", "",
    "Member correlation (z-scored test logits): `member_correlation.csv`, "
    "`figures/comparison_member_correlation.png`.",
    "",
    "## 4. Error analysis",
    "",
    f"* Hard cases (wrong for all {len(CORE)} core models): **{int(hc.sum())}** images, "
    f"{int((hc & (Y == 1)).sum())} deaths and {int((hc & (Y == 0)).sum())} survivors → `hard_cases.csv`.",
    f"* Correct for all core models: {int(wide.all_core_correct.sum())} images.",
    "",
    "### Flips vs B_single (exact McNemar on paired errors)",
    "",
    md(flc), "",
    "### Error rates by view (selected models)", "",
    md(view[["model", "level", "n", "n_pos", "mortality", "pred_pos_rate", "error_rate", "FNR", "FPR", "AUC"]]),
    "",
    "### The 12 failed expert segmentations (D17b)", "",
    md(fseg), "",
    "## 5. Sensitivity: excluding the 12 failed segmentations (D19)", "",
    "Models, thresholds and ensemble weights are unchanged; only the evaluation set changes "
    f"({int((~FAILED).sum())} images, {int(Y[~FAILED].sum())} deaths).", "",
    md(sens_tab), "",
    "## Files", "",
    "`metrics_pooled_oof.csv`, `metrics_per_fold.csv`, `metrics_pooled_oof_excl_failed_seg.csv`, "
    "`confusion_matrices.csv`, `predictions_oof_wide.csv.gz` (one row per image, all models), "
    "`predictions_oof_long.csv.gz`, `failed_predictions_core.csv.gz`, `hard_cases.csv`, "
    "`flips_vs_baselines.csv`, `errors_by_stratum.csv`, `ensemble_weights.csv`, `ensemble_preds.csv.gz`, "
    "`member_correlation.csv`, `member_disagreement.csv`, `failed_segmentations_manifest.csv`.",
]
open(os.path.join(OUT, "comparison_report.md"), "w").write("\n".join(lines) + "\n")
save_json({"members": MEMBERS, "ensembles": ENSEMBLES, "core": CORE, "nboot": NBOOT, "dup_r": DUP_R,
           "failed_segmentation_idx": np.where(FAILED)[0]}, os.path.join(OUT, "config.json"))
print("\n".join(lines[:8 + len(MET) + 2]))
print("saved", OUT)
