"""
Exact class-activation maps of the frozen-MoCo mortality probe (P4.4, PCA probe, full image, locked 1-SE).

The probe is linear in the pooled DenseNet features g = GAP(relu(F)):
  logit = b + sum_j beta_j * ((W_j . ((g - mu1) / sd1 - m)) - mu2_j) / sd2_j
so CAM(x, y) = sum_c v_c relu(F_c)(x, y) with v = (sum_j beta_j / sd2_j * W_j) / sd1, and the map averages to the logit
minus a constant. Fold heads are refitted from the saved (k, C) choices and must reproduce the stored OOF predictions.
Figures: figures/attention_public_examples.png (public NIH images: XRV-18 and MoCo maps; replaces the earlier one) and
runs/attention/attention_cdsl_moco_RESTRICTED.png (2 CDSL patients, seed 2026; local only).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attention_maps as am  # noqa: E402  (XRV / B2 maps, overlay, manifest)
import extract_moco as em  # noqa: E402
import p4_4_embed as pe  # noqa: E402

FF = am.FF
MOCO, _ = em.load()
Z = np.load(os.path.join(FF, "cache", "moco_P0_I0_full.npz"))["emb"].astype(np.float64)
FITS = {p["pipeline"]: p for p in json.load(open(os.path.join(FF, "results", "P4_4_moco_fits.json")))["pipelines"]}
STORED = pd.read_csv(os.path.join(FF, "runs", "P4_4", "preds_test_moco.csv.gz"))["moco|pca|I0_full|1se|raw"].values


def heads():
    out, rec = {}, np.full(len(Z), np.nan)
    for f in range(4):
        k, c = FITS["moco|pca|I0_full|1se"]["folds"][f]["chosen"]
        tr = pe.ROLES[f] == "train"
        p = pe.make("pca", k, c, f).fit(Z[tr], pe.Y[tr])
        s1, pca, s2, lr = p.named_steps["s1"], p.named_steps["pca"], p.named_steps["s2"], p.named_steps["lr"]
        beta = lr.coef_.ravel() / s2.scale_
        v = (beta @ pca.components_) / s1.scale_
        const = lr.intercept_[0] - beta @ s2.mean_ - beta @ (pca.components_ @ pca.mean_) - v @ s1.mean_
        out[f] = (v, const)
        te = pe.ROLES[f] == "test"
        rec[te] = p.predict_proba(Z[te])[:, 1]
    assert np.abs(rec - STORED).max() < 1e-6, "refitted heads do not reproduce stored predictions"
    return out


H = heads()


@torch.no_grad()
def moco_cam(path, folds):
    x = torch.from_numpy(em.prep(path)[None])
    A = Fn.relu(MOCO.features(x))[0].numpy().astype(np.float64)       # (1024, 7, 7)
    cams, lg = [], []
    for f in folds:
        v, c = H[f]
        cams.append(np.tensordot(v, A, 1)); lg.append(c + v @ A.mean((1, 2)))
    img = x[0, 0].numpy()                                               # the 224 px equalised crop the model saw
    return np.mean(cams, 0), 1 / (1 + np.exp(-np.mean(lg))), img


def public_figure(out):
    srcs = [("00000001_000.png", "NIH ChestX-ray14 00000001_000"), ("00027426_000.png", "NIH ChestX-ray14 00027426_000")]
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.6))
    for r, (fn, lab) in enumerate(srcs):
        path = os.path.join(FF, "models", "public_examples", fn)
        g = np.asarray(Image.open(path).convert("L"))
        c1, p1 = am.xrv_cam(g, range(4))
        c2, p2, crop = moco_cam(path, range(4))
        axs[r, 0].imshow(g, cmap="gray"); axs[r, 0].set_title(lab, fontsize=8); axs[r, 0].axis("off")
        am.overlay(axs[r, 1], g, c1, f"frozen XRV-18 + ridge\np = {p1:.3f}")
        am.overlay(axs[r, 2], crop, c2, f"frozen MoCo + PCA probe (best model)\np = {p2:.3f}", crop_square=False)
    fig.suptitle("Where the 30-day mortality score comes from (exact class-activation maps, mean of the 4 fold heads; "
                 "relative to the image average: red raises, blue lowers risk).\nPublic example images, not CDSL.",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(out, dpi=140); plt.close(fig)


def local_figure(out, seed=2026):
    pick = np.random.RandomState(seed).choice(len(am.M), 2, replace=False)
    fig, axs = plt.subplots(2, 4, figsize=(14, 7.2))
    info = []
    for r, i in enumerate(pick):
        f = int(am.M.fold[i])
        g = np.asarray(Image.open(am.M.path_full[i]).convert("L"))
        c0, p0, crop = moco_cam(am.M.path_full[i], [f])
        c1, p1 = am.xrv_cam(g, [f])
        c2, p2, seg = am.b2_cam(i, f)
        axs[r, 0].imshow(g, cmap="gray"); axs[r, 0].axis("off")
        axs[r, 0].set_title(f"{am.M.cxr_id[i]} (fold {f} test; view {am.M.view[i]}; died 30 d: {am.M.label[i]})", fontsize=8)
        am.overlay(axs[r, 1], crop, c0, f"MoCo + PCA probe, full image\np = {p0:.3f}", crop_square=False)
        am.overlay(axs[r, 2], g, c1, f"XRV-18 + ridge, full image\np = {p1:.3f}")
        am.overlay(axs[r, 3], seg, c2, f"B2 retrain (expert input)\np raw = {p2:.3f}", crop_square=False)
        info.append({"cxr_id": am.M.cxr_id[i], "p_moco": round(p0, 4), "stored_oof": round(float(STORED[i]), 4)})
    fig.suptitle("RESTRICTED - CDSL patients, local only. Exact CAMs of the 30-day mortality score "
                 "(relative to the image average: red raises, blue lowers risk).", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(out, dpi=140); plt.close(fig)
    return info


if __name__ == "__main__":
    public_figure(os.path.join(FF, "figures", "attention_public_examples.png"))
    print(json.dumps(local_figure(os.path.join(FF, "runs", "attention", "attention_cdsl_moco_RESTRICTED.png")), indent=1))
