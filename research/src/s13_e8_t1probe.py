"""
Experiment E8 — the pretrained transition1 signal (METHODS §4b; D26–D27). No iterative training.

D26 found that a ridge readout of the *pretrained* network's transition1 features predicted
mortality better than the fine-tuned network on fold 0 (test AUC 0.717 vs 0.606). E8 asks
whether that survives contrast standardisation and background fill, and whether it adds to
the contrast-invariant network.

Features per image: for each of the 128 transition1 channels (40×40 at 320 px), the mean,
SD and top-10% mean over lung-mask positions (384 features; "mean" = 128 only).
Readout: closed-form ridge on train (standardised features), λ chosen by 5-fold stratified CV
within train (D28: choosing λ on dev double-used dev and inflated the fusion choice); the
score is mapped to a probability with 2-parameter Platt scaling on dev. This *is* a label-fitted head,
written in closed form (no optimiser), on frozen weights: reported as such, not as a pure
weight edit.
  E8a_pre_t1_raw_mean   pretrained, raw input, means only (replicates the D26 diagnostic)
  E8a_pre_t1_raw        pretrained, raw input, 384 features
  E8a_pre_t1_std        pretrained, E6a input standardisation
  E8a_pre_t1_std_fill   pretrained, E6a + E7b background fill
  E8a_ft_t1_std         fine-tuned (selected checkpoint), E6a — comparator
  E8b_fusion_gamma{γ}   z(E6-selected logit) + γ·z(dev-selected E8a among the four non-replicate
                        variants), γ ∈ {0.25, 0.5, 1} on dev
  E8b_inv_fusion_...    same, restricted to the contrast-invariant readouts (pre_t1_std, _std_fill),
                        so the fusion cannot reintroduce the intensity shortcut (D28)
Interpretation: share of the readout weight on E4 channel categories (global-intensity,
box-geometry, localized, other) of the pretrained transition1 channels.

Outputs: results/phase3/E8_t1probe_fold{f}_{summary.csv,selection.json}, preds/...
Usage: NTHREADS=3 python s13_e8_t1probe.py <fold> [...]
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from common import DATA, IMG_SIZE, set_threads, save_json, CACHE
from wsp_lib import load_finetuned, sigmoid, Recorder, BUDGET, select_on_dev
from p3_lib import P3Net, input_population_stats, resize_mask, to_tensor_f
from s09_e6_contrast import load_context, shortcut_meta, OUT
from s10_e4_read import pretrained_net

LAMBDAS = [1e0, 1e1, 1e2, 1e3, 1e4]
GAMMAS = [0.25, 0.5, 1.0]


@torch.no_grad()
def t1_features(net, cache, n, bs=32):
    out = []
    for s in range(0, n, bs):
        t1, m, _ = net.features(to_tensor_f(np.asarray(cache[s:min(s + bs, n)])), stop="transition1")
        M = resize_mask(m, t1.shape[-2:])
        cnt = M.sum((2, 3))
        mu = (t1 * M).sum((2, 3)) / cnt.clamp_min(1)
        sd = (((t1 - mu[..., None, None]) ** 2 * M).sum((2, 3)) / cnt.clamp_min(1)).sqrt()
        a = t1.masked_fill(M == 0, float("-inf")).flatten(2)
        k = (cnt * 0.1).ceil().clamp_min(1).long()
        srt = a.sort(-1, descending=True).values.nan_to_num(neginf=0.0)
        sel = (torch.arange(srt.shape[-1]).view(1, 1, -1) < k.unsqueeze(-1)).float()
        top = (srt * sel).sum(-1) / k.float()
        f = torch.cat([mu, sd, top], 1)
        f[cnt[:, 0] < 5] = float("nan")
        out.append(f.numpy())
    return np.concatenate(out)


def ridge_fit(X, y, tr, lam):
    mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-6
    Z = np.nan_to_num((X - mu) / sd)                                        # failed segmentations -> 0 (mean)
    A = Z[tr]
    beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
    return Z @ beta, beta


def cv_lambda(X, y, tr, p, k=5, seed=0):
    """λ by stratified k-fold CV inside train (pooled out-of-fold AUC); dev is not used."""
    from sklearn.model_selection import StratifiedKFold
    best = None
    for lam in LAMBDAS:
        oof = np.zeros(len(tr))
        for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(tr, y[tr]):
            sc, _ = ridge_fit(X, y, tr[a], lam * p / 100)
            oof[b] = sc[tr[b]]
        auc = roc_auc_score(y[tr], oof)
        if best is None or auc > best[0]:
            best = (auc, lam)
    return best[1], best[0]


def platt(score, y, dv):
    lr = LogisticRegression(penalty=None).fit(score[dv, None], y[dv])
    return lr.decision_function(score[:, None])                            # calibrated logit for all images


def run_fold(fold, cache):
    t0 = time.time()
    ctx = load_context(fold)
    tr, dv, te, y = ctx["tr"], ctx["dv"], ctx["te"], ctx["y"]
    N = len(ctx["df"])
    pop_in = input_population_stats(cache, tr)
    pre, ft = pretrained_net(), load_finetuned(ctx["ckpt"])
    nets = {"E8a_pre_t1_raw": P3Net(pre), "E8a_pre_t1_std": P3Net(pre, input_std=pop_in),
            "E8a_pre_t1_std_fill": P3Net(pre, input_std=pop_in, bg_fill=True),
            "E8a_ft_t1_std": P3Net(ft, input_std=pop_in)}
    feats = {}
    for k, net in nets.items():
        feats[k] = t1_features(net, cache, N)
        for r_, ii in (("train", tr), ("dev", dv), ("test", te)):
            BUDGET.add(r_, len(ii))                                         # partial forwards (stem..transition1)
        print(f"  [{fold}] features {k} ({time.time() - t0:.0f}s)", flush=True)
    feats["E8a_pre_t1_raw_mean"] = feats["E8a_pre_t1_raw"][:, :128]
    rec = Recorder("E8_t1probe", fold, y)
    logits, betas = {}, {}

    def add(name, lg, **meta):
        meta.update(shortcut_meta(ctx, dv, lg[dv], "dev_")); meta.update(shortcut_meta(ctx, te, lg[te], "test_sc_"))
        r = rec.add(name, dv, sigmoid(lg[dv]), te, sigmoid(lg[te]), **meta)
        print(f"  [{fold}] {name:26s} dev {r['dev_AUC']:.3f} test {r['test_AUC']:.3f} | test AP "
              f"{meta['test_sc_AUC_within_AP']:.3f} NA-leak {meta['test_sc_NA_leak_AUC']:.3f} "
              f"overlap-leak {meta['test_sc_overlap_leak_AUC']:.3f}", flush=True)
        return r

    for name in ["E8a_pre_t1_raw_mean", "E8a_pre_t1_raw", "E8a_pre_t1_std", "E8a_pre_t1_std_fill", "E8a_ft_t1_std"]:
        X = feats[name]
        lam, cv_auc = cv_lambda(X, y, tr, X.shape[1])
        sc, beta = ridge_fit(X, y, tr, lam * X.shape[1] / 100)
        logits[name], betas[name] = platt(sc, y, dv), beta
        add(name, logits[name], lam=lam, train_cv_AUC=cv_auc, n_features=X.shape[1])

    cands = ["E8a_pre_t1_raw", "E8a_pre_t1_std", "E8a_pre_t1_std_fill", "E8a_ft_t1_std"]
    sel_a = max(cands, key=lambda v: next(r for r in rec.rows if r["variant"] == v)["dev_AUC"])

    # E8b — fusion with the dev-selected contrast-invariant network (E6)
    import json
    e6sel = json.load(open(os.path.join(OUT, f"E6_contrast_fold{fold}_selection.json")))["E6"]
    p6 = pd.read_csv(os.path.join(OUT, "preds", f"E6_contrast_fold{fold}_preds.csv.gz"))
    p6 = p6[p6.variant == e6sel]
    l6 = np.full(N, np.nan)
    pp = p6.prob.clip(1e-6, 1 - 1e-6).values
    l6[p6.idx.values] = np.log(pp / (1 - pp))
    add(f"REF_{e6sel}", l6)
    z = lambda v: (v - np.nanmean(v[dv])) / np.nanstd(v[dv])
    # E8b_inv (D28): fusion restricted to contrast-invariant readouts (E6a input), so the fusion
    # cannot reintroduce the intensity shortcut that E6 removed. E8b (any readout) kept as registered.
    inv = ["E8a_pre_t1_std", "E8a_pre_t1_std_fill"]
    sel_inv = max(inv, key=lambda v: next(r for r in rec.rows if r["variant"] == v)["dev_AUC"])
    sel_b = {}
    for tag, src in (("E8b", sel_a), ("E8b_inv", sel_inv)):
        for g in GAMMAS:
            s = z(l6) + g * z(logits[src])
            lg = np.full(N, np.nan)
            ok = ~np.isnan(s)
            lr = LogisticRegression(penalty=None).fit(s[dv, None], y[dv])
            lg[ok] = lr.decision_function(s[ok, None])
            add(f"{tag}_fusion_gamma{g}", lg, gamma=g, fused_with=src)
        sel_b[tag] = select_on_dev(rec.rows, f"REF_{e6sel}",
                                   [f"REF_{e6sel}"] + [f"{tag}_fusion_gamma{g}" for g in GAMMAS])

    # interpretation: readout weight share by E4 category (pretrained transition1 channels)
    shares = {}
    cat_file = os.path.join(OUT, f"E4_channels_fold{fold}_pre.csv")
    if os.path.exists(cat_file) and sel_a.startswith("E8a_pre"):
        ch = pd.read_csv(cat_file)
        cat = ch[ch.depth == "transition1"].sort_values("channel").category.values
        imp = np.abs(betas[sel_a]).reshape(3, 128).sum(0)
        shares = {c: float(imp[cat == c].sum() / imp.sum()) for c in np.unique(cat)}
    rec.save(OUT)
    save_json({"fold": fold, "E8a": sel_a, "E8a_invariant": sel_inv, "E8b": sel_b["E8b"], "E8b_inv": sel_b["E8b_inv"], "E6_selected": e6sel, "weight_share_by_category": shares,
               "forward_pass_budget_images(partial, to transition1)": BUDGET.images,
               "minutes": (time.time() - t0) / 60}, os.path.join(OUT, f"E8_t1probe_fold{fold}_selection.json"))
    print(f"  [{fold}] selected E8a={sel_a}, E8b={sel_b}; weight share {shares} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    set_threads(int(os.environ.get("NTHREADS", 3)))
    cache = np.load(CACHE)
    for f in sys.argv[1:]:
        run_fold(int(f), cache)
