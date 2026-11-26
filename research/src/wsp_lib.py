"""
Weight-space programming (WSP) toolkit for the RASCAL-SAM DenseNet121.

WSP (Takehi et al., 2026) = reading a trained network's weights to understand
what it computes and then writing/editing weights directly (no gradients),
optionally checking edits with a small budget of forward passes.

This module provides:
  * model loading (fine-tuned checkpoints and the pretrained MIMIC-CXR prior,
    re-expressed for the [-1,1] input interface used by the original pipeline)
  * forward-pass utilities (pooled features, probabilities) with a counter of
    forward passes spent on dev data (the WSP "budget")
  * BN running-statistics recalibration (gradient-free; forward passes only)
  * edit accounting (which tensors / how many scalars changed, by how much)
  * metrics: AUC, AUPRC, threshold metrics, Brier, ECE, bootstrap CIs,
    paired bootstrap and DeLong tests
"""
import copy
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy import stats
from sklearn.metrics import (roc_auc_score, average_precision_score, recall_score,
                             precision_score, f1_score, fbeta_score, matthews_corrcoef)

from common import set_threads  # noqa: F401  (re-export)
from core_pipeline import DenseNetCXR, find_threshold_clinical

TXRV_SCALE = 1024.0   # torchxrayvision expects pixels in [-1024, 1024]


# ============================================================ models
def build_model():
    torch.manual_seed(0)
    return DenseNetCXR(layers_not_trainable=0, dropout=0.1).eval()


def load_finetuned(path):
    m = build_model()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def pretrained_state(interface_fix=True):
    """State dict of the MIMIC-CXR pretrained backbone inside DenseNetCXR.

    The pipeline feeds images normalised to [-1,1], while the torchxrayvision
    weights were trained on [-1024,1024]. Since x_txrv = 1024 * x_pipeline exactly
    (both are affine maps of p/255), multiplying conv0's weights by 1024 makes the
    pretrained network compute on pipeline inputs exactly what it computes on
    txrv inputs. This is itself a (data-free, exact) weight-space edit."""
    sd = copy.deepcopy(build_model().state_dict())
    if interface_fix:
        sd["features.conv0.weight"] = sd["features.conv0.weight"] * TXRV_SCALE
    return sd


def txrv_pathology_head():
    """Pretrained 18-way MIMIC-CXR classifier (weights, bias, names)."""
    import torchxrayvision as xrv
    base = xrv.models.DenseNet(weights="densenet121-res224-mimic_ch")
    W = base.classifier.weight.detach().numpy().copy()
    b = base.classifier.bias.detach().numpy().copy()
    names = list(base.pathologies)
    keep = [i for i, n in enumerate(names) if n]
    return W[keep], b[keep], [names[i] for i in keep]


# ============================================================ data
def to_tensor(arr_uint8):
    """Same as ToTensor + Normalize([0.5],[0.5]) on an 'L' image."""
    x = torch.from_numpy(arr_uint8.astype(np.float32) / 255.0)
    return ((x - 0.5) / 0.5).unsqueeze(1)


class Budget:
    """Counts forward passes (images) spent on each data role — WSP budget."""
    def __init__(self):
        self.images = {"train": 0, "dev": 0, "test": 0}
        self.calls = {"train": 0, "dev": 0, "test": 0}

    def add(self, role, n):
        if role in self.images:
            self.images[role] += int(n)
            self.calls[role] += 1


BUDGET = Budget()


@torch.no_grad()
def forward_pooled(model, cache, idx, bs=16, role=None):
    """Returns pooled 1024-d features (input to dropout/classifier) and probs."""
    model.eval()
    feats, logits = [], []
    for s in range(0, len(idx), bs):
        x = to_tensor(cache[idx[s:s + bs]])
        f = torch.flatten(model.pool(model.features(x)), 1)
        feats.append(f.numpy())
        logits.append(model.classifier(f).squeeze(1).numpy())
    if role:
        BUDGET.add(role, len(idx))
    feats = np.concatenate(feats)
    logits = np.concatenate(logits)
    return feats, logits


@torch.no_grad()
def bn_recalibrate(model, cache, idx, bs=16):
    """Re-estimate BatchNorm running statistics with forward passes only
    (cumulative average, momentum=None). No parameter is trained."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    for s in range(0, len(idx), bs):
        model.features(to_tensor(cache[idx[s:s + bs]]))
    for m, mo in zip(bns, saved):
        m.momentum = mo
    BUDGET.add("train", len(idx))
    return model.eval()


# ============================================================ edit accounting
def edit_summary(sd_ref, sd_new, tol=0.0):
    """Which parameters changed and by how much (buffers reported separately)."""
    rows, n_changed, n_total = [], 0, 0
    for k, v in sd_ref.items():
        if not torch.is_floating_point(v):
            continue
        d = (sd_new[k].float() - v.float())
        ch = int((d.abs() > tol).sum())
        n_total += v.numel() if "running" not in k else 0
        if ch:
            is_buf = "running" in k
            if not is_buf:
                n_changed += ch
            rows.append({"tensor": k, "buffer": is_buf, "numel": v.numel(), "changed": ch,
                         "delta_l2": float(d.norm()), "rel_delta": float(d.norm() / (v.float().norm() + 1e-12))})
    return {"n_params_changed": n_changed, "n_params_total": n_total,
            "frac_changed": n_changed / max(n_total, 1), "tensors": rows}


# ============================================================ metrics
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def threshold_metrics(y, p, t):
    yb = (p >= t).astype(int)
    sens = recall_score(y, yb, zero_division=0)
    spec = recall_score(1 - y, 1 - yb, zero_division=0)
    return {"Recall": sens, "Specificity": spec, "BalAcc": (sens + spec) / 2,
            "Precision": precision_score(y, yb, zero_division=0),
            "F1": f1_score(y, yb, zero_division=0),
            "F2": fbeta_score(y, yb, beta=2, zero_division=0),
            "MCC": matthews_corrcoef(y, yb) if len(np.unique(yb)) > 1 else 0.0}


def full_metrics(y, p, t):
    out = {"AUC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
           "Brier": float(np.mean((p - y) ** 2)), "ECE": ece(y, p), "Threshold": t}
    out.update(threshold_metrics(y, p, t))
    return out


def dev_threshold(y_dev, p_dev):
    """Original criterion (max balanced accuracy over 200 grid points) but
    applied to the dev split instead of the test fold."""
    return float(find_threshold_clinical(y_dev, p_dev))


def bootstrap_ci(y, p, yb=None, n=1000, seed=42, extra=None):
    """Bootstrap 95% CI for AUC/AUPRC/Brier (+ threshold metrics if yb given)."""
    rng = np.random.RandomState(seed)
    keys = ["AUC", "AUPRC", "Brier"] + (["Recall", "Specificity", "BalAcc", "Precision", "F1", "F2", "MCC"]
                                        if yb is not None else [])
    acc = {k: [] for k in keys}
    N = len(y)
    for _ in range(n):
        i = rng.randint(0, N, N)
        if len(np.unique(y[i])) < 2:
            continue
        acc["AUC"].append(roc_auc_score(y[i], p[i]))
        acc["AUPRC"].append(average_precision_score(y[i], p[i]))
        acc["Brier"].append(np.mean((p[i] - y[i]) ** 2))
        if yb is not None:
            yt, ypb = y[i], yb[i]
            se = recall_score(yt, ypb, zero_division=0)
            sp = recall_score(1 - yt, 1 - ypb, zero_division=0)
            acc["Recall"].append(se); acc["Specificity"].append(sp); acc["BalAcc"].append((se + sp) / 2)
            acc["Precision"].append(precision_score(yt, ypb, zero_division=0))
            acc["F1"].append(f1_score(yt, ypb, zero_division=0))
            acc["F2"].append(fbeta_score(yt, ypb, beta=2, zero_division=0))
            acc["MCC"].append(matthews_corrcoef(yt, ypb) if len(np.unique(ypb)) > 1 else 0.0)
    return {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in acc.items()}


def paired_bootstrap_delta(y, p_a, p_b, n=1000, seed=42, metric=roc_auc_score):
    """Delta = metric(b) - metric(a); returns mean, 95% CI, two-sided empirical p."""
    rng = np.random.RandomState(seed)
    N, d = len(y), []
    for _ in range(n):
        i = rng.randint(0, N, N)
        if len(np.unique(y[i])) < 2:
            continue
        d.append(metric(y[i], p_b[i]) - metric(y[i], p_a[i]))
    d = np.array(d)
    p_emp = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(metric(y, p_b) - metric(y, p_a)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(min(p_emp, 1.0))


def _structural_components(y, p):
    pos, neg = p[y == 1], p[y == 0]
    m, n = len(pos), len(neg)
    psi = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])
    return psi.mean(1), psi.mean(0), m, n, psi.mean()


def delong_test(y, p_a, p_b):
    """Paired DeLong test for two correlated ROC AUCs (DeLong et al., 1988)."""
    v10a, v01a, m, n, auc_a = _structural_components(y, p_a)
    v10b, v01b, _, _, auc_b = _structural_components(y, p_b)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    s = s10 / m + s01 / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (auc_b - auc_a) / np.sqrt(var) if var > 0 else 0.0
    return float(auc_b - auc_a), float(z), float(2 * stats.norm.sf(abs(z)))


# ============================================================ experiment recording
class Recorder:
    """Collects, for each edited variant, dev/test predictions and metrics.
    Threshold is always chosen on dev (never on test)."""
    def __init__(self, exp, fold, y):
        self.exp, self.fold, self.y = exp, fold, y
        self.rows, self.preds = [], []

    def add(self, variant, idx_dev, p_dev, idx_test, p_test, **meta):
        yd, yt = self.y[idx_dev], self.y[idx_test]
        t = dev_threshold(yd, p_dev)
        row = {"exp": self.exp, "fold": self.fold, "variant": variant,
               "dev_AUC": roc_auc_score(yd, p_dev), "dev_AUPRC": average_precision_score(yd, p_dev)}
        row.update({f"test_{k}": v for k, v in full_metrics(yt, p_test, t).items()})
        row.update(meta)
        self.rows.append(row)
        for r, ii, pp in (("dev", idx_dev, p_dev), ("test", idx_test, p_test)):
            self.preds.append(pd.DataFrame({"exp": self.exp, "fold": self.fold, "variant": variant,
                                            "role": r, "idx": ii, "prob": pp, "threshold": t}))
        return row

    def save(self, results_dir):
        import os
        pd.DataFrame(self.rows).to_csv(os.path.join(results_dir, f"{self.exp}_fold{self.fold}_summary.csv"), index=False)
        pd.concat(self.preds).to_csv(os.path.join(results_dir, "preds", f"{self.exp}_fold{self.fold}_preds.csv.gz"),
                                     index=False)


def select_on_dev(rows, baseline_variant, candidates, tol=0.0):
    """Pick the candidate with the highest dev AUC; ties (within tol) go to the
    candidate listed first (candidates are ordered from smallest to largest edit)."""
    best = None
    for c in candidates:
        r = next(r for r in rows if r["variant"] == c)
        if best is None or r["dev_AUC"] > best["dev_AUC"] + tol:
            best = r
    return best["variant"]
