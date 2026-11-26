"""
Experiment E0 — READING the fine-tuned network (no edits).

Weight-space programming starts by reading weights to understand what the
network computes. For the selected checkpoint of each fold we measure:

  R1  Where did fine-tuning write?  Relative weight drift ||W_ft - W_pre|| / ||W_pre||
      per layer and per block (pretrained = MIMIC-CXR torchxrayvision weights).
  R2  Input interface.  norm0 running statistics vs pretrained (the pipeline feeds
      [-1,1] pixels while the backbone was trained on [-1024,1024]).
  R3  Head anatomy.  ||w||, bias, weight concentration (how many channels carry
      50/90% of the logit variance on train features), Henry-Ford-style
      "column-norm" importance |w_j| * std(f_j).
  R4  Concept alignment.  Cosine between the mortality head w and each of the 11
      named MIMIC-CXR pathology directions; fraction of ||w||^2 inside their span.
  R5  Shortcut alignment.  Covariance direction between pooled features and
      acquisition metadata (AP/PA/unknown view, scanner UID root) on TRAIN images;
      cosine with w; how well the logit predicts view (AUC) — a high value means
      the program uses acquisition information.

Usage: python s04_read_weights.py <fold> [...]
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from common import DATA, RUNS, RESULTS, FIGURES, TRAIN_SEED, save_json, CACHE
from wsp_lib import pretrained_state, txrv_pathology_head

from common import SEG


def block_of(name):
    p = name.split(".")
    if p[0] == "classifier":
        return "classifier"
    if p[1] in ("conv0", "norm0"):
        return "stem"
    return p[1]


def confounder_dirs(F, df, idx):
    """Covariance directions c = Cov(f, z) for each acquisition dummy z."""
    d = df.iloc[idx]
    Z = {}
    view = d["ViewPosition"].fillna("NA")
    for v in ("AP", "PA", "NA"):
        Z[f"view={v}"] = (view == v).astype(float).values
    for r, n in d["uid_root"].value_counts().items():
        if n >= 50:
            Z[f"scanner={r}"] = (d["uid_root"] == r).astype(float).values
    Fc = F[idx] - F[idx].mean(0)
    return {k: (Fc * (z - z.mean())[:, None]).mean(0) for k, z in Z.items()}


def read_fold(fold, df):
    rd = os.path.join(RUNS, SEG, f"fold_{fold}", f"seed_{TRAIN_SEED}")
    sel = np.load(os.path.join(rd, "best_features_all.npz"))
    ep = int(sel["best_epoch"])
    sd_ft = torch.load(os.path.join(rd, f"epoch_{ep:02d}.pt"), map_location="cpu")
    sd_pre = pretrained_state(interface_fix=False)   # raw pretrained values for drift
    F, logit = sel["feats"], sel["logits"]
    role = df[f"role_f{fold}"].values
    tr, dev = np.where(role == "train")[0], np.where(role == "dev")[0]
    y = df["label"].values
    out = {"fold": fold, "best_epoch": ep}

    # R1 drift
    rows = []
    for k, v in sd_ft.items():
        if k.startswith("classifier") or not torch.is_floating_point(v) or "running" in k:
            continue
        d = (v - sd_pre[k]).norm() / (sd_pre[k].norm() + 1e-12)
        rows.append({"tensor": k, "block": block_of(k), "numel": v.numel(), "rel_drift": float(d),
                     "kind": "bn" if ("norm" in k) else "conv"})
    drift = pd.DataFrame(rows)
    drift.to_csv(os.path.join(RESULTS, f"e0_drift_fold{fold}.csv"), index=False)
    agg = drift[drift.kind == "conv"].groupby("block").apply(
        lambda g: np.sqrt((g.rel_drift ** 2 * g.numel).sum() / g.numel.sum())).to_dict()
    out["R1_conv_rel_drift_by_block"] = agg
    out["R1_top10_drifted_tensors"] = drift.sort_values("rel_drift", ascending=False).head(10)[
        ["tensor", "rel_drift"]].to_dict("records")

    # R2 input interface
    out["R2_norm0_running_var_median"] = {"pretrained": float(sd_pre["features.norm0.running_var"].median()),
                                          "finetuned": float(sd_ft["features.norm0.running_var"].median())}
    out["R2_conv0_rel_drift"] = float((sd_ft["features.conv0.weight"] - sd_pre["features.conv0.weight"]).norm()
                                      / sd_pre["features.conv0.weight"].norm())

    # R3 head anatomy
    w = sd_ft["classifier.weight"].numpy().ravel()
    b = float(sd_ft["classifier.bias"])
    std = F[tr].std(0)
    imp = np.abs(w) * std
    contrib_var = np.sort(imp ** 2)[::-1]
    cum = np.cumsum(contrib_var) / contrib_var.sum()
    out["R3_head"] = {"w_l2": float(np.linalg.norm(w)), "bias": b, "n_pos_w": int((w > 0).sum()),
                      "channels_for_50pct": int(np.searchsorted(cum, 0.5) + 1),
                      "channels_for_90pct": int(np.searchsorted(cum, 0.9) + 1),
                      "feature_mean_abs": float(np.abs(F[tr]).mean()),
                      "top10_channels_by_|w|*std": np.argsort(imp)[::-1][:10].tolist()}

    # R4 concept alignment
    Wp, bp, names = txrv_pathology_head()
    cos = Wp @ w / (np.linalg.norm(Wp, axis=1) * np.linalg.norm(w))
    Q, _ = np.linalg.qr(Wp.T)
    out["R4_cosine_with_pathology_heads"] = dict(zip(names, cos.round(4).tolist()))
    out["R4_frac_norm2_in_pathology_span"] = float(np.linalg.norm(Q.T @ w) ** 2 / np.linalg.norm(w) ** 2)
    out["R4_expected_frac_if_random"] = len(names) / 1024
    # do the pathology detectors still respond on the fine-tuned features?
    zs = np.load(os.path.join(DATA, "pretrained_zero_shot.npz"))
    P_ft = F @ Wp.T + bp
    out["R4_corr_pathology_logits_pretrained_vs_finetuned_features"] = {
        n: float(np.corrcoef(zs["logits"][:, i], P_ft[:, i])[0, 1]) for i, n in enumerate(names)}

    # R5 shortcut alignment
    C = confounder_dirs(F, df, tr)
    out["R5_cos_w_with_confounder_dirs"] = {k: float(c @ w / (np.linalg.norm(c) * np.linalg.norm(w)))
                                            for k, c in C.items()}
    view = df["ViewPosition"].fillna("NA").values
    m = np.isin(view, ["AP", "PA"])
    idx_all = np.concatenate([tr, dev])
    mm = idx_all[m[idx_all]]
    out["R5_logit_predicts_AP_vs_PA_AUC(train+dev)"] = float(roc_auc_score(view[mm] == "AP", logit[mm]))
    ap = idx_all[view[idx_all] == "AP"]
    out["R5_dev_auc_overall"] = float(roc_auc_score(y[dev], logit[dev]))
    # R6 principal axes of the feature space (label-free, train images) and the head
    Fc = F[tr] - F[tr].mean(0)
    _, S, Vt = np.linalg.svd(Fc, full_matrices=False)
    ev = S ** 2 / np.sum(S ** 2)
    out["R6_explained_var_PC1_5"] = ev[:5].tolist()
    out["R6_corr_logit_with_PC1_5(train)"] = [float(np.corrcoef(F[tr] @ w, F[tr] @ Vt[i])[0, 1]) for i in range(5)]
    out["R6_cos_w_with_PC1_5"] = [float(Vt[i] @ w / np.linalg.norm(w)) for i in range(5)]
    out["R6_abs_cos_PC1_with_confounder_dirs"] = {k: float(abs(Vt[0] @ c) / np.linalg.norm(c)) for k, c in C.items()}
    pc1 = F @ Vt[0] * np.sign(np.corrcoef(F[tr] @ w, F[tr] @ Vt[0])[0, 1])   # oriented like the logit
    out["R6_PC1_mortality_AUC_dev"] = float(roc_auc_score(y[dev], pc1[dev]))
    out["R6_PC1_by_view_mean(train)"] = {v: float(pc1[tr][view[tr] == v].mean()) for v in ("AP", "PA", "NA")}
    save_json(out, os.path.join(RESULTS, f"e0_reading_fold{fold}.json"))
    # mean images at the two ends of the PC1 axis (train images only; averages, not individual patients)
    cache = np.load(CACHE, mmap_mode="r")
    o = tr[np.argsort(pc1[tr])]
    lo, hi = np.asarray(cache[np.sort(o[:60])], np.float32).mean(0), np.asarray(cache[np.sort(o[-60:])], np.float32).mean(0)
    fig, ax = plt.subplots(1, 3, figsize=(11, 4))
    ax[0].imshow(lo, cmap="gray"); ax[0].set_title("mean of 60 lowest-risk-axis images")
    ax[1].imshow(hi, cmap="gray"); ax[1].set_title("mean of 60 highest-risk-axis images")
    ax[2].imshow(hi - lo, cmap="RdBu_r", vmin=-60, vmax=60); ax[2].set_title("difference (high - low)")
    for a in ax: a.axis("off")
    plt.suptitle(f"Fold {fold}: PC1 of pooled features (corr with logit {out['R6_corr_logit_with_PC1_5(train)'][0]:+.2f}); "
                 f"PA share low/high: {(view[o[:60]]=='PA').mean():.0%}/{(view[o[-60:]]=='PA').mean():.0%}")
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES, f"e0_pc1_axis_fold{fold}.png"), dpi=110); plt.close()

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    order = ["stem", "denseblock1", "transition1", "denseblock2", "transition2", "denseblock3",
             "transition3", "denseblock4", "norm5"]
    ax[0].bar(range(len(order)), [agg.get(o, np.nan) for o in order], color="#3b6ea5")
    ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels(order, rotation=45, ha="right")
    ax[0].set_ylabel("relative drift ||ΔW||/||W_pre||"); ax[0].set_title(f"R1 where fine-tuning wrote (fold {fold})")
    ax[1].barh(names, cos, color=["#c0504d" if c > 0 else "#4f81bd" for c in cos])
    ax[1].axvline(0, color="k", lw=.5); ax[1].set_title("R4 cos(w_mortality, w_pathology)")
    ax[2].hist(w, bins=60, color="#777"); ax[2].set_title(f"R3 head weights (||w||={np.linalg.norm(w):.2f})")
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES, f"e0_reading_fold{fold}.png"), dpi=120); plt.close()
    print(fold, {k: v for k, v in out.items() if k.startswith(("R1_conv", "R3", "R4_frac", "R5"))})


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    for f in sys.argv[1:]:
        read_fold(int(f), df)
