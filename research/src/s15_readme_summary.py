"""
Step 15 — One summary of every model in the study (WSP phases 0–3, SAM conditions, standardised-input retrain,
Phase 4 frozen-model fusion) for the repository README.

Inputs (aggregate or local predictions): results/all_models/all_models_{metrics.csv, preds.csv.gz} (s14) and
frozen_fusion/results/P4_2*_metrics.csv / *_contrasts.csv (P4.2 and sensitivities A/B, when present).
Outputs: results/all_models/summary_all_models.csv and figures/summary_auc_forest.png.
Within-AP AUC and leakage are computed from pooled OOF predictions; WSP CIs are the s14 bootstrap (1,000),
Phase 4 CIs the stratified bootstrap (2,000). p = paired DeLong vs B_single s42.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFR = os.path.join(ROOT, "frozen_fusion", "results")
A = pd.read_csv(os.path.join(ROOT, "results", "all_models", "all_models_metrics.csv"))
P = pd.read_csv(os.path.join(ROOT, "results", "all_models", "all_models_preds.csv.gz")).sort_values("idx")
y, view = P.label.values, P.view.fillna("NA").values


def auc(yy, s):
    return roc_auc_score(yy, s) if 0 < yy.sum() < len(yy) else np.nan


rows = []
for _, r in A.iterrows():
    s = P[f"{r.model}__prob"].values
    known = view != "NA"
    rows.append({"model": r.model, "family": r.group, "AUC": r.AUC, "AUC_lo": r.AUC_lo, "AUC_hi": r.AUC_hi,
                 "p_vs_B_single": r.p_DeLong, "AUC_within_AP": auc(y[view == "AP"], s[view == "AP"]),
                 "view_leak": auc((view[known] == "AP").astype(int), s[known]),
                 "NA_leak": auc((view == "NA").astype(int), s), "ECE": r.ECE, "Brier": r.Brier,
                 "E_O": r.E_O, "Sens": r.Sens, "Spec": r.Spec, "BalAcc": r.BalAcc})

P4 = {"": "Phase 4 frozen XRV + ridge (locked 1-SE)", "_bestC": "Phase 4 sensitivity A (best C)",
      "_pad": "Phase 4 sensitivity B (pad to square)"}
COND = {"I0_full": "full image", "I1_experts": "expert bbox", "I2_sam_bbox": "SAM bbox", "I3_sam_mask": "SAM mask"}
for suf, fam in P4.items():
    f = os.path.join(FFR, f"P4_2{suf}_metrics.csv")
    if not os.path.exists(f):
        continue
    m = pd.read_csv(f)
    c = pd.read_csv(os.path.join(FFR, f"P4_2{suf}_contrasts.csv"))
    for _, r in m[m.pipeline.str.startswith("F") & m.pipeline.str.endswith("_raw")].iterrows():
        fam_, rest = r.pipeline.split("_", 2)[:2], r.pipeline.split("_", 2)[2]
        cond = rest.rsplit("_", 1)[0]
        nm = f"XRV-{fam_[1][3:]} scores, {COND[cond]}" + {"": "", "_bestC": " (best C)", "_pad": " (padded)"}[suf]
        pv = c[(c.pipeline == r.pipeline) & (c.reference == "B1 B_single s42")].p_DeLong
        rows.append({"model": nm, "family": fam, "AUC": r.AUC, "AUC_lo": r.AUC_lo, "AUC_hi": r.AUC_hi,
                     "p_vs_B_single": float(pv.iloc[0]) if len(pv) else np.nan, "AUC_within_AP": r.AUC_within_AP,
                     "view_leak": r.view_leak_AUC_AP_vs_PA, "NA_leak": r.NA_leak_AUC, "ECE": r.ECE, "Brier": r.Brier,
                     "E_O": r.E_O, "Sens": r.Sens, "Spec": r.Spec, "BalAcc": r.BalAcc})
    if suf == "":
        r = m[m.pipeline == "B2 std-input ens30 dev-platt"].iloc[0]
        rows.append({"model": "Retrain std-input ens30, dev-Platt", "family": "Retrain, standardised input",
                     "AUC": r.AUC, "AUC_lo": r.AUC_lo, "AUC_hi": r.AUC_hi, "p_vs_B_single": np.nan,
                     "AUC_within_AP": r.AUC_within_AP, "view_leak": r.view_leak_AUC_AP_vs_PA, "NA_leak": r.NA_leak_AUC,
                     "ECE": r.ECE, "Brier": r.Brier, "E_O": r.E_O, "Sens": r.Sens, "Spec": r.Spec, "BalAcc": r.BalAcc})
# Phase 4 embedding probes (P4.4, F04): one file per encoder group
import glob  # noqa: E402
ENC_NAME = {"moco": "MoCo (CovidPrognosis)", "chexfound": "CheXFound CLS", "chexfound_patch": "CheXFound patch-mean",
            "glori": "GLoRI 40 pathology scores", "medsiglip": "MedSigLIP-448"}
for f in sorted(glob.glob(os.path.join(FFR, "P4_4_*_metrics.csv"))):
    if f.endswith("excl_conflicts.csv"):
        continue
    m = pd.read_csv(f)
    c = pd.read_csv(f.replace("_metrics.csv", "_contrasts.csv"))
    for _, r in m[m.pipeline.str.endswith("|raw")].iterrows():
        enc, probe, cond, rule, _ = r.pipeline.split("|")
        nm = f"{ENC_NAME.get(enc, enc)} {probe} probe, {COND[cond]}" + ("" if rule == "1se" else " (best C)")
        pv = c[(c.pipeline == r.pipeline) & (c.reference == "B1 B_single s42")].p_DeLong
        fam = ("Phase 4 GLoRI pathology scores (sensitivity)" if enc == "glori" else
               "Phase 4 MedSigLIP probes (D49)" + ("" if rule == "1se" else ", best C") if enc == "medsiglip" else
               "Phase 4 embedding probes (F04)" + ("" if rule == "1se" else ", sensitivity A"))
        rows.append({"model": nm, "family": fam,
                     "AUC": r.AUC, "AUC_lo": r.AUC_lo, "AUC_hi": r.AUC_hi,
                     "p_vs_B_single": float(pv.iloc[0]) if len(pv) else np.nan, "AUC_within_AP": r.AUC_within_AP,
                     "view_leak": r.view_leak_AUC_AP_vs_PA, "NA_leak": r.NA_leak_AUC, "ECE": r.ECE, "Brier": r.Brier,
                     "E_O": r.E_O, "Sens": r.Sens, "Spec": r.Spec, "BalAcc": r.BalAcc})
# Phase 4 fusion (P4.5): feature fusion F03/F05/F06/F07, late fusion F09; GLoRI-augmented = sensitivity
SETN = {"F01_cxr3": "CXR-3 score alone (F01)", "F03": "XRV-18 + CXR-3 (F03)", "F05": "MoCo + CheXFound PCA fusion (F05)",
        "F05w": "F05, block-weighted", "F06": "XRV-6 + MoCo + CheXFound PCA fusion (F06)", "F06w": "F06, block-weighted",
        "F07_minus_moco": "F06 without MoCo (F07)", "F07_minus_chexfound": "F06 without CheXFound (F07)",
        "S_F06_glori": "F06 + GLoRI scores", "F09": "Late fusion, PCA heads (F09)",
        "F09_direct": "Late fusion, direct heads (F09)", "S_F09_glori": "Late fusion + GLoRI head"}
f5 = os.path.join(FFR, "P4_5_metrics.csv")
if os.path.exists(f5):
    m = pd.read_csv(f5)
    c = pd.read_csv(os.path.join(FFR, "P4_5_contrasts.csv"))
    for _, r in m[m.pipeline.str.endswith("|raw") & ~m.pipeline.str.startswith("B")].iterrows():
        st, cond, rule, _ = r.pipeline.split("|")
        nm = f"{SETN.get(st, st)}, {COND[cond]}" + ("" if rule == "1se" else " (best C)")
        fam = ("Phase 4 fusion, GLoRI sensitivity" if st.startswith("S_") else
               "Phase 4 late fusion (F09)" if st.startswith("F09") else
               "Phase 4 feature fusion (F01/F03/F05–F07)")
        rows.append({"model": nm, "family": fam, "AUC": r.AUC, "AUC_lo": r.AUC_lo, "AUC_hi": r.AUC_hi,
                     "p_vs_B_single": np.nan, "AUC_within_AP": r.AUC_within_AP,
                     "view_leak": r.view_leak_AUC_AP_vs_PA, "NA_leak": r.NA_leak_AUC, "ECE": r.ECE, "Brier": r.Brier,
                     "E_O": r.E_O, "Sens": r.Sens, "Spec": r.Spec, "BalAcc": r.BalAcc})
# MedGemma 2 E4B (P4.7, D49–D51): embedding/question probes, Brixia F02 substitute, fusion + MedGemma/MedSigLIP (sensitivity)
MGN = {"mg_img_mean_mid": "MedGemma image tokens, mid layer", "mg_img_mean_last": "MedGemma image tokens, last layer",
       "mg_final_mid": "MedGemma final token, mid layer", "mg_final_last": "MedGemma final token, last layer",
       "mg_questions": "MedGemma 14 question scores", "S_F02_brixia": "XRV-6 + MedGemma Brixia substitute (F02 sens.)",
       "S_F09_medgemma": "Late fusion + MedGemma head", "S_F09_medsiglip": "Late fusion + MedSigLIP head",
       "S_F09_both": "Late fusion + MedGemma + MedSigLIP heads"}
f7 = os.path.join(FFR, "P4_7_metrics.csv")
if os.path.exists(f7):
    m = pd.read_csv(f7)
    for _, r in m[m.pipeline.str.endswith("|raw") & ~m.pipeline.str.startswith("B")].iterrows():
        parts = r.pipeline.split("|")
        st, rule = parts[0], parts[-2]
        probe = f" {parts[1]} probe" if len(parts) == 5 else ""
        nm = f"{MGN.get(st, st)}{probe}, full image" + ("" if rule == "1se" else " (best C)")
        fam = ("Phase 4 MedGemma 2 E4B (D51)" if st.startswith("mg_") else "Phase 4 fusion + MedGemma/MedSigLIP (sensitivity)")
        rows.append({"model": nm, "family": fam, "AUC": r.AUC, "AUC_lo": r.AUC_lo, "AUC_hi": r.AUC_hi,
                     "p_vs_B_single": np.nan, "AUC_within_AP": r.AUC_within_AP,
                     "view_leak": r.view_leak_AUC_AP_vs_PA, "NA_leak": r.NA_leak_AUC, "ECE": r.ECE, "Brier": r.Brier,
                     "E_O": r.E_O, "Sens": r.Sens, "Spec": r.Spec, "BalAcc": r.BalAcc})
# Age + image comparator (P4.6, D42 design): clinical input, NOT an image-only model
f6 = os.path.join(FFR, "P4_6_age_image_metrics.csv")
if os.path.exists(f6):
    m = pd.read_csv(f6)
    for _, r in m[m.pipeline.str.endswith("|raw")].iterrows():
        nm = r.pipeline.replace("|raw", "").replace("P4.6 ", "").replace("[probe:chexfound:direct:I0_full]",
                                                                         "(CheXFound direct, full image)")
        rows.append({"model": nm, "family": "Age + image comparator (clinical input)", "AUC": r.AUC,
                     "AUC_lo": r.AUC_lo, "AUC_hi": r.AUC_hi, "p_vs_B_single": np.nan,
                     "AUC_within_AP": r.AUC_within_AP, "view_leak": r.view_leak_AUC_AP_vs_PA, "NA_leak": r.NA_leak_AUC,
                     "ECE": r.ECE, "Brier": r.Brier, "E_O": r.E_O, "Sens": r.Sens, "Spec": r.Spec, "BalAcc": r.BalAcc})
S = pd.DataFrame(rows)
S.to_csv(os.path.join(ROOT, "results", "all_models", "summary_all_models.csv"), index=False)
with open(os.path.join(ROOT, "results", "all_models", "summary_all_models.md"), "w") as fh:  # same rows as the CSV
    fh.write("| Model | Family | AUC [95% CI] | Within-AP AUC | ECE | E/O | Sens / Spec | NA-leak |\n|---|---|---|---|---|---|---|---|\n")
    for _, r in S.iterrows():
        fh.write(f"| {r.model} | {r.family} | {r.AUC:.3f} [{r.AUC_lo:.3f}, {r.AUC_hi:.3f}] | {r.AUC_within_AP:.3f} | "
                 f"{r.ECE:.3f} | {r.E_O:.2f} | {r.Sens:.2f} / {r.Spec:.2f} | {r.NA_leak:.2f} |\n")

# ---------------------------------------------------------------- forest figure
order = ["Baselines (experts)", "WSP edits E1–E3 (experts)", "WSP Phase 3 (experts)", "Retrain, standardised input",
         "SAM bbox", "SAM mask", "Reference"] + list(P4.values()) + ["Phase 4 embedding probes (F04)",
                                                                      "Phase 4 embedding probes (F04), sensitivity A",
                                                                      "Phase 4 GLoRI pathology scores (sensitivity)",
                                                                      "Phase 4 MedSigLIP probes (D49)",
                                                                      "Phase 4 MedSigLIP probes (D49), best C",
                                                                      "Phase 4 feature fusion (F01/F03/F05–F07)",
                                                                      "Phase 4 late fusion (F09)", "Phase 4 fusion, GLoRI sensitivity",
                                                                      "Phase 4 MedGemma 2 E4B (D51)",
                                                                      "Phase 4 fusion + MedGemma/MedSigLIP (sensitivity)",
                                                                      "Age + image comparator (clinical input)"]
S["fo"] = S.family.map({f: i for i, f in enumerate(order)}).fillna(99)
S = S.sort_values(["fo", "AUC"], ascending=[True, True]).reset_index(drop=True)
# dark, well-separated colours (high contrast on white; extra entries reserved for later families)
DARK = ["#08306b", "#d35400", "#00441b", "#6a1b9a", "#806000", "#2f4f4f", "#000000", "#b8005c", "#1f5fa8",
        "#2e7d32", "#8b0000", "#00838f", "#5c4033", "#3f007d", "#d62728", "#bf00bf", "#e69f00", "#004d40", "#7f3b08", "#4a148c", "#9e0142", "#1b7837"]
cols = dict(zip(order, DARK))
fig, ax = plt.subplots(figsize=(12.5, 0.24 * len(S) + 1.6))
yy = np.arange(len(S))[::-1]
for i, r in S.iterrows():
    c = cols.get(r.family, "grey")
    ax.plot([r.AUC_lo, r.AUC_hi], [yy[i]] * 2, color=c, lw=1.4)
    ax.plot(r.AUC, yy[i], "o", color=c, ms=5)
    ax.plot(r.AUC_within_AP, yy[i], "D", mfc="none", mec=c, ms=4.5)
ax.axvline(0.5, color="k", lw=.6)
ref = S.loc[S.model == "B_single s42", "AUC"].iloc[0]
best = S.loc[S.model == "Retrain std-input ens30 (3 seeds)", "AUC"].iloc[0]
ax.axvline(ref, color="grey", ls="--", lw=.8); ax.axvline(best, color="tab:red", ls=":", lw=.9)
ax.set_yticks(yy, S.model, fontsize=7); ax.set_xlim(0.40, 0.87)
ax.set_xlabel("pooled out-of-fold AUC (1,112 images, 98 deaths). ● AUC with 95% CI; ◇ AUC within AP views only")
for f in order:
    if f in set(S.family):
        ax.plot([], [], "s", color=cols[f], label=f)
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
ax.set_title(f"All models. Dashed: original single model ({ref:.3f}); dotted: standardised-input "
             f"retrain ens30 ({best:.3f})", fontsize=9)
ax.grid(axis="x", lw=.3)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures", "summary_auc_forest.png"), dpi=150)
print(S.drop(columns="fo").round(3).to_string(index=False))
