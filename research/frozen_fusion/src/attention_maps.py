"""
Class-activation maps (CAM) of the 30-day-mortality score for two models.

1. P4.2 frozen XRV + ridge (F01_xrv18, full image, locked 1-SE fit). The head is linear in the pooled XRV features
   g = GAP(relu(F)): logit = b + sum_k beta_k (W_k g + c_k - mu_k) / sigma_k, so the exact CAM is
   sum_c v_c relu(F_c)(x, y) with v = sum_k (beta_k / sigma_k) W_k (per fold; averaged over folds for external images).
2. B2 standardised-input retrain (expert input, 3 seeds x 10 epochs): logit = w . GAP(F) + b, CAM = sum_c w_c F_c,
   averaged over the 30 checkpoints of the fold in which the image is a test image (CDSL images only, local).

Public README figure: two public NIH ChestX-ray14 images from the torchxrayvision test set (model 1 only).
Local-only figure (restricted, never published): two randomly drawn CDSL test images (models 1 and 2).
Usage: python src/attention_maps.py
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
import torchxrayvision as xrv  # noqa: E402
from PIL import Image  # noqa: E402

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(FF)
sys.path.insert(0, os.path.join(ROOT, "src"))
from wsp_lib import load_finetuned, to_tensor  # noqa: E402

torch.set_num_threads(4)
M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
CROP, RESIZE = xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)
XRV = xrv.models.DenseNet(weights="densenet121-res224-all").eval()
NAMES = list(XRV.pathologies)
FITS = {p["pipeline"]: p for p in json.load(open(os.path.join(FF, "results", "P4_2_fits.json")))["pipelines"]}
Z = np.load(os.path.join(FF, "cache", "xrv_all_P0_I0_full.npz"))


def xrv_input(gray):
    x = RESIZE(CROP(xrv.datasets.normalize(gray, 255)[None]))
    return torch.from_numpy(x[None].astype(np.float32)), gray


def xrv_head(f):
    """Fold-f mortality head on raw XRV logits: v (1024,), constant."""
    tr = M[f"role_f{f}"].values == "train"
    Xtr = Z["logits"][tr].astype(np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    fit = FITS["F01_xrv18_I0_full"]["folds"][f]
    beta = np.array(fit["coef_std_units"]) / sd
    W = XRV.classifier.weight.detach().numpy().astype(np.float64)
    c = XRV.classifier.bias.detach().numpy().astype(np.float64)
    return beta @ W, fit["intercept"] + beta @ (c - mu)


@torch.no_grad()
def xrv_cam(gray, folds):
    x, _ = xrv_input(gray)
    A = Fn.relu(XRV.features(x))[0].numpy()               # (1024, 7, 7)
    cams, logits = [], []
    for f in folds:
        v, k = xrv_head(f)
        cams.append(np.tensordot(v, A, 1)); logits.append(k + v @ A.mean((1, 2)))
    return np.mean(cams, 0), 1 / (1 + np.exp(-np.mean(logits)))


@torch.no_grad()
def b2_cam(i, f):
    cache = np.load(os.path.join(ROOT, "data", "cache_experts_320.npy"), mmap_mode="r")
    cams, probs = [], []
    for s in [42, 123, 7]:
        d = os.path.join(ROOT, "runs", "experts", f"fold_{f}", f"seed_{s}_inputstd")
        mu_t, sd_t = json.load(open(os.path.join(d, "train_meta.json")))["input_std"]
        x = to_tensor(cache[i:i + 1])
        m = x > -1 + 1e-3
        if m.sum() > 100:
            v = x[m]; x = x.clone(); x[m] = (v - v.mean()) / v.std(unbiased=False).clamp_min(1e-3) * sd_t + mu_t
        for e in range(1, 11):
            net = load_finetuned(os.path.join(d, f"epoch_{e:02d}.pt"))
            A = net.features(x)[0]
            w = net.classifier.weight[0]
            cams.append(torch.tensordot(w, A, 1).numpy())
            probs.append(torch.sigmoid(net.classifier(A.mean((1, 2))) ).item())
    return np.mean(cams, 0), float(np.mean(probs)), np.asarray(cache[i])


def overlay(ax, img, cam, title, crop_square=True):
    if crop_square:
        h, w = img.shape
        s = min(h, w); y0, x0 = h // 2 - s // 2, w // 2 - s // 2
        img = img[y0:y0 + s, x0:x0 + s]
    cam = cam - cam.mean()  # contribution relative to the image average (the mean is the patient's baseline score)
    cam_up = np.asarray(Image.fromarray(cam.astype(np.float32)).resize(img.shape[::-1], Image.BICUBIC))
    lim = np.percentile(np.abs(cam_up), 99) + 1e-9
    ax.imshow(img, cmap="gray")
    ax.imshow(cam_up, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.45)
    ax.set_title(title, fontsize=8); ax.axis("off")


def public_figure(out):
    srcs = [("00000001_000.png", "NIH ChestX-ray14 00000001_000"), ("00027426_000.png", "NIH ChestX-ray14 00027426_000")]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.7))
    for k, (fn, lab) in enumerate(srcs):
        g = np.asarray(Image.open(os.path.join(FF, "models", "public_examples", fn)).convert("L"))
        cam, p = xrv_cam(g, range(4))
        axs[2 * k].imshow(g, cmap="gray"); axs[2 * k].set_title(lab, fontsize=8); axs[2 * k].axis("off")
        overlay(axs[2 * k + 1], g, cam, f"CAM of the mortality score\nfrozen XRV-18 + ridge (mean of 4 fold heads); p = {p:.3f}")
    fig.suptitle("Where the frozen-XRV mortality score comes from (relative to the image average: red raises, blue lowers the predicted risk). "
                 "Public example images, not CDSL.", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(out, dpi=140); plt.close(fig)


def local_figure(out, seed=2026):
    rng = np.random.RandomState(seed)
    pick = rng.choice(len(M), 2, replace=False)
    fig, axs = plt.subplots(2, 4, figsize=(13, 7))
    info = []
    for r, i in enumerate(pick):
        f = int(M.fold[i])
        g = np.asarray(Image.open(M.path_full[i]).convert("L"))
        cam1, p1 = xrv_cam(g, [f])
        cam2, p2, seg = b2_cam(i, f)
        axs[r, 0].imshow(g, cmap="gray"); axs[r, 0].axis("off")
        axs[r, 0].set_title(f"{M.cxr_id[i]} (fold {f} test; view {M.view[i]}; died 30 d: {M.label[i]})", fontsize=8)
        overlay(axs[r, 1], g, cam1, f"frozen XRV-18 + ridge, full image\np = {p1:.3f}")
        axs[r, 2].imshow(seg, cmap="gray"); axs[r, 2].set_title("expert-segmented input (320 px)", fontsize=8); axs[r, 2].axis("off")
        overlay(axs[r, 3], seg, cam2, f"B2 std-input retrain, mean of 30 checkpoints\np (raw, uncalibrated) = {p2:.3f}", crop_square=False)
        info.append({"cxr_id": M.cxr_id[i], "fold": f, "label": int(M.label[i]), "view": M.view[i],
                     "p_xrv18": round(p1, 4), "p_b2_raw": round(p2, 4)})
    fig.suptitle("RESTRICTED - CDSL patients, local only. CAM of the 30-day mortality score (relative to the image average: red raises, blue lowers risk).", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(out, dpi=140); plt.close(fig)
    return info


if __name__ == "__main__":
    os.makedirs(os.path.join(FF, "figures"), exist_ok=True)
    os.makedirs(os.path.join(FF, "runs", "attention"), exist_ok=True)
    public_figure(os.path.join(FF, "figures", "attention_public_examples.png"))
    info = local_figure(os.path.join(FF, "runs", "attention", "attention_cdsl_RESTRICTED.png"))
    print(json.dumps(info, indent=1))
