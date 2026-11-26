"""
Experiments E1 (head surgery on the fine-tuned network) and E3 (data-free
programmed model) — all edits are written directly into weights, no gradients.

The fine-tuned network ends with   logit = w . f + b,   f = GAP(norm5(features(x)))
(1024 channels; dropout is identity at inference). Editing (w, b) changes 1025 of
6,954,881 parameters (0.015%) — the same order as the Qwen edit in the WSP post.

E1a  Shortcut-direction erasure (analogue of the WSP "subtract a direction" edit).
     For acquisition dummies z (view AP/PA/unknown; scanner UID root) we estimate
     c_z = Cov(f, z) on TRAIN images and set  w' = P w,  P = I - C (C^T C)^+ C^T.
     Then Cov(w'.f, z) = 0 on the train distribution: the logit can no longer
     linearly read acquisition information. b' keeps the mean train logit.
E1b  Sparse head ("rewrite the head as a short program"): keep the top-k channels
     by |w_j|*std(f_j) (Henry-Ford-style column-norm importance), zero the rest;
     k chosen on dev (smallest k within 0.01 dev AUC of the best).
E1c  Concept-prior blend: w' = w + lambda * s * w_prior with
     w_prior = sum_k a_k W_pathology_k (pretrained MIMIC-CXR heads) and a_k a
     clinical specification written BEFORE looking at fine-tuned results;
     s matches the train std of the two logits; lambda chosen on dev.
E1d  Analytic prior-shift correction of the bias: training used
     BCE(pos_weight = n_neg/n_pos) which inflates the logit by log(pos_weight);
     b' = b - log(pos_weight).  AUC/threshold metrics unchanged by design;
     targets calibration (Brier, ECE).
E3a  Data-free programmed classifier: pretrained MIMIC-CXR network (no mortality
     training) + hand-written mortality head score = sum_k a_k z_k(pathology logit).
E3b  Parallel-path fusion: z(fine-tuned logit) + gamma * z(E3a score);
     gamma chosen on dev.

Usage: python s05_head_edits.py <fold> [...]
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from common import DATA, RUNS, RESULTS, TRAIN_SEED, save_json, seg_data
from wsp_lib import txrv_pathology_head, sigmoid, Recorder, select_on_dev

from common import SEG
# Clinical specification of the mortality "program" in terms of named radiological
# concepts (fixed a priori; rationale in METHODS.md). Extent of parenchymal
# involvement (opacity / consolidation / pneumonia) is the core of CXR severity
# scores (e.g. Brixia, RALE); edema-like ARDS pattern next; effusion, atelectasis
# and cardiomegaly as markers of complications / comorbidity; others ~0.
PRIOR_SPEC = {"Lung Opacity": 1.0, "Consolidation": 1.0, "Pneumonia": 1.0, "Edema": 0.75,
              "Effusion": 0.5, "Atelectasis": 0.5, "Cardiomegaly": 0.5,
              "Enlarged Cardiomediastinum": 0.25, "Pneumothorax": 0.25,
              "Lung Lesion": 0.0, "Fracture": 0.0}


def acquisition_dummies(df, idx, which):
    d = df.iloc[idx]
    Z = {}
    if which in ("view", "both"):
        view = d["ViewPosition"].fillna("NA")
        for v in ("AP", "PA", "NA"):
            Z[f"view={v}"] = (view == v).astype(float).values
    if which in ("scanner", "both"):
        for r, n in d["uid_root"].value_counts().items():
            if n >= 50:
                Z[f"scanner={r}"] = (d["uid_root"] == r).astype(float).values
    return Z


def erase_directions(w, F_tr, Z, y_tr=None):
    """Unconditional: c_z = Cov(f, z).  Class-conditional (y_tr given):
    c_z = sum_y P(y) Cov(f, z | y) — keeps the part of the view/scanner signal that
    is mediated by the outcome (sicker patients imaged AP) and removes the rest."""
    if y_tr is None:
        Fc = F_tr - F_tr.mean(0)
        C = np.stack([(Fc * (z - z.mean())[:, None]).mean(0) for z in Z.values()], 1)  # 1024 x m
    else:
        C = 0
        for c in (0, 1):
            m = y_tr == c
            Fc = F_tr[m] - F_tr[m].mean(0)
            C = C + m.mean() * np.stack([(Fc * (z[m] - z[m].mean())[:, None]).mean(0) for z in Z.values()], 1)
    P = np.eye(len(w)) - C @ np.linalg.pinv(C)
    return P @ w, C


def shortcut_meta(df, idx, logit):
    view = df["ViewPosition"].fillna("NA").values[idx]
    y = df["label"].values[idx]
    m = np.isin(view, ["AP", "PA"])
    ap = view == "AP"
    out = {"test_view_leak_AUC(AP_vs_PA)": roc_auc_score(view[m] == "AP", logit[m]) if m.sum() > 5 else np.nan}
    out["test_AUC_within_AP"] = roc_auc_score(y[ap], logit[ap]) if len(np.unique(y[ap])) == 2 else np.nan
    # AUC within each scanner group, averaged (groups with both classes)
    g = df["uid_root"].values[idx]
    aucs = [roc_auc_score(y[g == r], logit[g == r]) for r in np.unique(g)
            if len(np.unique(y[g == r])) == 2 and (y[g == r] == 1).sum() >= 3]
    out["test_AUC_within_scanner_mean"] = float(np.mean(aucs)) if aucs else np.nan
    return out


def run_fold(fold, df):
    rd = os.path.join(RUNS, SEG, f"fold_{fold}", f"seed_{TRAIN_SEED}")
    z = np.load(os.path.join(rd, "best_features_all.npz"))
    ep = int(z["best_epoch"])
    sd = torch.load(os.path.join(rd, f"epoch_{ep:02d}.pt"), map_location="cpu")
    w = sd["classifier.weight"].numpy().ravel().astype(np.float64)
    b = float(sd["classifier.bias"])
    F = z["feats"].astype(np.float64)
    meta = json.load(open(os.path.join(rd, "train_meta.json")))
    y = df["label"].values
    role = df[f"role_f{fold}"].values
    tr, dv, te = (np.where(role == r)[0] for r in ("train", "dev", "test"))
    mu_tr = F[tr].mean(0)
    rec = Recorder("E1E3_head", fold, y)
    edits = {}

    def add(name, w_new, b_new, **m):
        lg = F @ w_new + b_new
        m.update(shortcut_meta(df, te, lg[te]))
        dw = w_new - w
        m.update({"n_params_changed": int((np.abs(dw) > 1e-12).sum() + (abs(b_new - b) > 1e-12)),
                  "rel_delta_w": float(np.linalg.norm(dw) / np.linalg.norm(w))})
        edits[name] = {"w": w_new, "b": b_new}
        return rec.add(name, dv, sigmoid(lg[dv]), te, sigmoid(lg[te]), **m)

    # Baselines
    add("B_single", w, b)
    rec.add("B_ensemble10", dv, z["dev_ens"], te, z["test_ens"], **shortcut_meta(df, te, np.log(z["test_ens"] / (1 - z["test_ens"]))))

    # Reference "trivial" predictors (not WSP edits; decision D17)
    st = np.load(seg_data("image_intensity_stats.npy"))
    contrast = -np.nan_to_num(st[:, 1], nan=np.nanmedian(st[:, 1]))     # lower lung-box contrast = higher risk
    zc = (contrast - contrast[tr].mean()) / contrast[tr].std()
    rec.add("REF_contrast_only", dv, sigmoid(zc[dv]), te, sigmoid(zc[te]), **shortcut_meta(df, te, zc[te]))
    from sklearn.linear_model import LogisticRegression
    sc = df["uid_root"].where(df["uid_root"].map(df["uid_root"].value_counts()) >= 50, "other")
    X = pd.get_dummies(pd.DataFrame({"v": df["ViewPosition"].fillna("NA"), "s": sc, "m": df["Modality"]})).astype(float).values
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr])
    pm = lr.predict_proba(X)[:, 1]
    rec.add("REF_metadata_only", dv, pm[dv], te, pm[te], **shortcut_meta(df, te, np.log(pm[te] / (1 - pm[te]))))

    # E1a shortcut erasure
    for which in ("view", "scanner", "both"):
        Z = acquisition_dummies(df, tr, which)
        w2, C = erase_directions(w, F[tr], Z)
        add(f"E1a_erase_{which}", w2, b + (w - w2) @ mu_tr, n_directions=int(np.linalg.matrix_rank(C)))
        # refinement added after E1a collapsed dev AUC in fold 0 (decision D15)
        w3, C3 = erase_directions(w, F[tr], Z, y_tr=y[tr])
        add(f"E1a_erase_{which}_classcond", w3, b + (w - w3) @ mu_tr, n_directions=int(np.linalg.matrix_rank(C3)))

    # E1e rank-1 rewrite along PC1 of train features (added after E0/R6, decision D16)
    Fc = F[tr] - mu_tr
    v1 = np.linalg.svd(Fc, full_matrices=False)[2][0]
    w_pc = (w @ v1) * v1
    add("E1e_rank1_keep_PC1", w_pc, b + (w - w_pc) @ mu_tr)
    add("E1e_remove_PC1", w - w_pc, b + w_pc @ mu_tr)

    # E1b sparse head
    imp = np.abs(w) * F[tr].std(0)
    order = np.argsort(imp)[::-1]
    ks = [8, 16, 32, 64, 128, 256, 512]
    for k in ks:
        w2 = np.zeros_like(w); w2[order[:k]] = w[order[:k]]
        add(f"E1b_sparse_k{k}", w2, b + (w - w2) @ mu_tr, k=k)
    rows = [r for r in rec.rows if r["variant"].startswith("E1b") or r["variant"] == "B_single"]
    best_dev = max(r["dev_AUC"] for r in rows)
    chosen_k = next((k for k in ks if next(r for r in rows if r["variant"] == f"E1b_sparse_k{k}")["dev_AUC"]
                     >= best_dev - 0.01), None)
    sel_E1b = f"E1b_sparse_k{chosen_k}" if chosen_k else "B_single"

    # E1c concept-prior blend
    Wp, bp, names = txrv_pathology_head()
    a = np.array([PRIOR_SPEC[n] for n in names])
    w_prior = (a[:, None] * Wp).sum(0)
    s = (F[tr] @ w).std() / (F[tr] @ w_prior).std()
    lams = [0.25, 0.5, 1.0, 2.0]
    for lam in lams:
        w2 = w + lam * s * w_prior
        add(f"E1c_prior_lambda{lam}", w2, b + (w - w2) @ mu_tr, lam=lam)
    sel_E1c = select_on_dev(rec.rows, "B_single", ["B_single"] + [f"E1c_prior_lambda{l}" for l in lams])

    # E1d calibration (bias prior-shift)
    add("E1d_bias_prior_shift", w, b - np.log(meta["pos_weight"]), delta_b=-np.log(meta["pos_weight"]))

    # E3a data-free programmed model
    zs = np.load(os.path.join(DATA, "pretrained_zero_shot.npz"))
    L = zs["logits"]
    zL = (L - L[tr].mean(0)) / L[tr].std(0)          # label-free standardisation
    score = zL @ a / a.sum()
    rec.add("E3a_programmed_zero_shot", dv, sigmoid(score[dv]), te, sigmoid(score[te]),
            **shortcut_meta(df, te, score[te]), n_params_changed=1025, labels_used=0)
    # E3b fusion (parallel path)
    lg = F @ w + b
    zf = (lg - lg[tr].mean()) / lg[tr].std()
    zp = (score - score[tr].mean()) / score[tr].std()
    gams = [0.25, 0.5, 1.0]
    for g in gams:
        f2 = zf + g * zp
        rec.add(f"E3b_fusion_gamma{g}", dv, sigmoid(f2[dv]), te, sigmoid(f2[te]), **shortcut_meta(df, te, f2[te]), gamma=g)
    sel_E3b = select_on_dev(rec.rows, "B_single", ["B_single"] + [f"E3b_fusion_gamma{g}" for g in gams])

    rec.save(RESULTS)
    sel = {"fold": fold, "E1b": sel_E1b, "E1c": sel_E1c, "E3b": sel_E3b}
    save_json(sel, os.path.join(RESULTS, f"E1E3_head_fold{fold}_selection.json"))
    np.savez_compressed(os.path.join(rd, "head_edits.npz"),
                        **{f"{k}__w": v["w"] for k, v in edits.items()},
                        **{f"{k}__b": np.array(v["b"]) for k, v in edits.items()})
    cols = ["variant", "dev_AUC", "test_AUC", "test_AUPRC", "test_BalAcc", "test_Brier",
            "test_AUC_within_AP", "test_view_leak_AUC(AP_vs_PA)"]
    print(pd.DataFrame(rec.rows)[cols].round(3).to_string(index=False))
    print(sel)


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    for f in sys.argv[1:]:
        run_fold(int(f), df)
