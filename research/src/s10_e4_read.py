"""
Experiment E4 — reading below the pooled features (METHODS §4b; D24–D25). No edits.

At transition1/2/3 and norm5 of the selected seed-42 checkpoint (or of the pretrained
MIMIC-CXR network with --net pretrained), per channel:
  R7  global-intensity tracking: corr(masked-mean activation, lung-box mean / std / NA view)
  R8  spatial concentration: share of positive activation in the top 10% of lung positions;
      normalised spatial entropy
  R9  controlled stimuli on 48 train images: local Δ at a synthetic opacity blob (L) vs Δ
      under cohort-typical global changes (G: brightness −30, contrast ×0.7, gamma 1.4);
      selectivity SI = L / (L + G); sign = direction of the blob response
  R10 spatial co-localization with the pretrained opacity CAM (Lung Opacity, Consolidation,
      Pneumonia, Edema, Effusion heads; interface-fixed pretrained network)
  R11 box geometry: corr with box overlap / aspect ratio; edge-band and background response
  R12 closed-form ridge probes per depth (diagnostic): raw, confound-residualised, confounds only
Candidate set S (pre-registered, label-free): SI in the depth's top decile, |r(box mean)| and
|r(box std)| < 0.2, mean CAM co-localization > 0. One label test on dev: AUC of the signed
aggregate of S. Go for E5 if |S| ≥ 10 and dev AUC > 0.55 overall and within AP.

Outputs: results/phase3/E4_{channels,probes}_fold{f}[_pre].csv, E4_summary_fold{f}[_pre].json,
         figures/p3_e4_channels_fold{f}[_pre].png
Usage: NTHREADS=3 python s10_e4_read.py [--net pretrained] <fold> [...]
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from common import DATA, RESULTS, FIGURES, IMG_SIZE, set_threads, save_json, CACHE, seg_data
from wsp_lib import load_finetuned, build_model, pretrained_state, txrv_pathology_head, to_tensor, BUDGET
from p3_lib import P3Net, DEPTHS, resize_mask, to_tensor_f, global_transform, add_blob
from s09_e6_contrast import load_context, OUT

N_STIM, N_BLOBS, SIGMA, AMP = 48, 4, 16.0, 25.0
GLOBALS = [("brightness", -30), ("contrast", 0.7), ("gamma", 1.4)]
CONCEPTS = ["Lung Opacity", "Consolidation", "Pneumonia", "Edema", "Effusion"]
LAMBDAS = [1e0, 1e1, 1e2, 1e3, 1e4]


def pretrained_net():
    b = build_model()
    b.load_state_dict(pretrained_state(interface_fix=True))
    return b.eval()


@torch.no_grad()
def map_stats(Fm, m):
    B, C, H, W = Fm.shape
    Md = resize_mask(m, (H, W))
    n = Md.sum((2, 3))                                                     # B,1
    mm = (Fm * Md).sum((2, 3)) / n.clamp_min(1)
    dil = F.max_pool2d(Md, 3, 1, 1)
    ero = 1 - F.max_pool2d(1 - Md, 3, 1, 1)
    edge, bgm = dil - ero, 1 - dil
    edge_mean = (Fm * edge).sum((2, 3)) / edge.sum((2, 3)).clamp_min(1)
    bg_mean = (Fm * bgm).sum((2, 3)) / bgm.sum((2, 3)).clamp_min(1)
    a = (F.relu(Fm) * Md).flatten(2)                                      # B,C,P
    tot = a.sum(-1).clamp_min(1e-8)
    k = (n * 0.1).ceil().clamp_min(1)                                      # B,1
    srt = a.sort(-1, descending=True).values
    sel = (torch.arange(srt.shape[-1]).view(1, 1, -1) < k.unsqueeze(-1)).float()
    top = (srt * sel).sum(-1) / tot
    p = a / tot.unsqueeze(-1)
    ent = -(p * (p + 1e-12).log()).sum(-1) / n.clamp_min(2).log()
    bad = (n < 5).expand(-1, C)
    out = {"mm": mm, "edge": edge_mean, "bg": bg_mean, "top": top, "ent": ent}
    return {k_: v.masked_fill(bad, float("nan")).numpy() for k_, v in out.items()}


@torch.no_grad()
def cam_corr(Fm, cam, m):
    F10 = F.adaptive_avg_pool2d(Fm, (10, 10)).flatten(2)                    # B,C,100
    M = resize_mask(m, (10, 10)).flatten(2)                                 # B,1,100
    n = M.sum(-1).clamp_min(1)
    c = cam.flatten(1).unsqueeze(1)                                         # B,1,100
    xc = F10 - (F10 * M).sum(-1, keepdim=True) / n.unsqueeze(-1)
    cc = c - (c * M).sum(-1, keepdim=True) / n.unsqueeze(-1)
    r = (xc * cc * M).sum(-1) / ((xc ** 2 * M).sum(-1) * (cc ** 2 * M).sum(-1)).sqrt().clamp_min(1e-8)
    r = r.masked_fill((M.sum(-1) < 10).expand_as(r), float("nan"))
    return r.numpy()


def summary_pass(net, pre, w_op, cache, n_img, bs=16):
    acc = {d: {k: [] for k in ("mm", "edge", "bg", "top", "ent", "cam")} for d in DEPTHS}
    for s in range(0, n_img, bs):
        x = to_tensor(cache[s:min(s + bs, n_img)])
        with torch.no_grad():
            _, _, maps, m = net(x, capture=True)
            _, _, pmaps, _ = pre(x, capture=True)
            cam = torch.einsum("c,bchw->bhw", w_op, F.relu(pmaps["norm5"]))
        for d in DEPTHS:
            st = map_stats(maps[d], m)
            for k in st:
                acc[d][k].append(st[k])
            acc[d]["cam"].append(cam_corr(maps[d], cam, m))
    return {d: {k: np.concatenate(v) for k, v in acc[d].items()} for d in DEPTHS}


@torch.no_grad()
def stimulus_pass(net, cache, idx, rng):
    L = {d: 0 for d in DEPTHS}; Ls = {d: 0 for d in DEPTHS}; G = {d: 0 for d in DEPTHS}
    nL = nG = 0
    for i in idx:
        a = np.asarray(cache[i])
        m = a > 0
        mg = int(SIGMA)
        ys, xs = np.where(m[mg:-mg, mg:-mg])
        centres = [(ys[j] + mg, xs[j] + mg) for j in rng.choice(len(ys), N_BLOBS, replace=False)]
        batch = [a.astype(np.float32)] + [add_blob(a, cy, cx, SIGMA, AMP) for cy, cx in centres] + \
                [global_transform(k, v)(a[None])[0] for k, v in GLOBALS]
        _, _, maps, mk = net(to_tensor_f(np.stack(batch)), capture=True)
        for d in DEPTHS:
            Fm = maps[d]
            H = Fm.shape[-1]
            Md = resize_mask(mk[:1], (H, H))[0, 0]
            base = Fm[0]
            yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
            for b, (cy, cx) in enumerate(centres, start=1):
                rad = max(1.0, 1.5 * SIGMA * H / IMG_SIZE)
                reg = (((yy - cy * H / IMG_SIZE) ** 2 + (xx - cx * H / IMG_SIZE) ** 2) <= rad ** 2) & (Md > 0)
                if reg.sum() == 0:
                    continue
                dlt = (Fm[b] - base)[:, reg]
                L[d] = L[d] + dlt.abs().mean(1).numpy(); Ls[d] = Ls[d] + dlt.mean(1).numpy()
            for g in range(1 + N_BLOBS, 1 + N_BLOBS + len(GLOBALS)):
                G[d] = G[d] + (Fm[g] - base)[:, Md > 0].abs().mean(1).numpy()
        nL += N_BLOBS; nG += len(GLOBALS)
    BUDGET.add("train", len(idx) * (1 + N_BLOBS + len(GLOBALS)))
    return {d: {"L": L[d] / nL, "G": G[d] / nG, "sign": np.sign(Ls[d])} for d in DEPTHS}


def corr_cols(X, z):
    ok = ~np.isnan(X).any(1) & ~np.isnan(z)
    Xc, zc = X[ok] - X[ok].mean(0), z[ok] - z[ok].mean()
    return (Xc * zc[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (zc ** 2).sum() + 1e-12)


def ridge_scores(Xtr, ytr, Xev, lam):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-6
    A, Bm = np.nan_to_num((Xtr - mu) / sd), np.nan_to_num((Xev - mu) / sd)
    beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return Bm @ beta


def residualise(X, Z, tr):
    Zt = np.c_[np.ones(len(Z)), Z]
    coef, *_ = np.linalg.lstsq(Zt[tr], np.nan_to_num(X[tr]), rcond=None)
    return np.nan_to_num(X) - Zt @ coef


def run_fold(fold, cache, which="finetuned"):
    t0 = time.time()
    tag = "" if which == "finetuned" else "_pre"
    ctx = load_context(fold)
    y, tr, dv, te = ctx["y"], ctx["tr"], ctx["dv"], ctx["te"]
    view, failed = ctx["view"], ctx["failed"]
    geo = pd.read_csv(seg_data("segmentation_geometry.csv"))
    base = load_finetuned(ctx["ckpt"]) if which == "finetuned" else pretrained_net()
    net, pre = P3Net(base), P3Net(pretrained_net())
    W, _, names = txrv_pathology_head()
    rows = [W[names.index(c)] / np.linalg.norm(W[names.index(c)]) for c in CONCEPTS if c in names]
    w_op = torch.tensor(np.mean(rows, 0), dtype=torch.float32)
    print(f"[{fold}{tag}] CAM concepts: {[c for c in CONCEPTS if c in names]}", flush=True)

    S_ = summary_pass(net, pre, w_op, cache, len(ctx["df"]))
    for r_, ii in (("train", tr), ("dev", dv), ("test", te)):
        BUDGET.add(r_, 2 * len(ii))                                        # fine-tuned + pretrained (CAM) passes
    print(f"[{fold}{tag}] summary pass done ({time.time() - t0:.0f}s)", flush=True)
    rng = np.random.RandomState(100 + fold)
    stim_idx = rng.choice(tr[~failed[tr]], N_STIM, replace=False)
    R9 = stimulus_pass(net, cache, stim_idx, rng)
    print(f"[{fold}{tag}] stimulus pass done ({time.time() - t0:.0f}s)", flush=True)

    trn = tr[~failed[tr]]
    na = (view == "NA").astype(float)
    sd_ft = base.state_dict()
    sd_pre = pretrained_state(interface_fix=True)
    ch_rows, S_set = [], []
    for d in DEPTHS:
        st = S_[d]
        X = st["mm"]
        C = X.shape[1]
        si = R9[d]["L"] / (R9[d]["L"] + R9[d]["G"] + 1e-12)
        r_mean, r_std = corr_cols(X[trn], ctx["box_mean"][trn]), corr_cols(X[trn], ctx["box_std"][trn])
        r_na, r_ov = corr_cols(X[trn], na[trn]), corr_cols(X[trn], ctx["overlap"][trn].astype(float))
        r_asp = corr_cols(X[trn], geo.aspect_w_over_h.values[trn])
        r_bg_ov = corr_cols(st["bg"][trn], ctx["overlap"][trn].astype(float))
        edge_gap = np.nanmean(np.abs(st["edge"][trn] - X[trn]), 0) / (np.nanstd(X[trn], 0) + 1e-6)
        if d == "norm5":
            drift = np.abs(sd_ft["features.norm5.weight"] - sd_pre["features.norm5.weight"]).numpy() / \
                    (np.abs(sd_pre["features.norm5.weight"].numpy()) + 1e-8)
        else:
            k = f"features.{d}.conv.weight"
            drift = ((sd_ft[k] - sd_pre[k]).flatten(1).norm(dim=1) / sd_pre[k].flatten(1).norm(dim=1)).numpy()
        tab = pd.DataFrame({"depth": d, "channel": np.arange(C), "SI": si, "L": R9[d]["L"], "G": R9[d]["G"],
                            "blob_sign": R9[d]["sign"], "r_box_mean": r_mean, "r_box_std": r_std, "r_NA": r_na,
                            "r_overlap": r_ov, "r_aspect": r_asp, "r_bg_overlap": r_bg_ov, "edge_gap": edge_gap,
                            "top10_share": np.nanmean(st["top"][trn], 0), "entropy": np.nanmean(st["ent"][trn], 0),
                            "cam_coloc": np.nanmean(st["cam"][trn], 0), "drift_rel": drift})
        inten = np.maximum.reduce([tab.r_box_mean.abs(), tab.r_box_std.abs(), tab.r_NA.abs()])
        geom = np.maximum.reduce([tab.r_overlap.abs(), tab.r_aspect.abs(), tab.r_bg_overlap.abs()])
        si_hi = tab.SI >= tab.SI.quantile(0.9)
        tab["in_S"] = si_hi & (tab.r_box_mean.abs() < 0.2) & (tab.r_box_std.abs() < 0.2) & (tab.cam_coloc > 0)
        tab["category"] = np.select(
            [inten >= 0.4, (geom >= 0.3) | (tab.edge_gap >= tab.edge_gap.quantile(0.95)), tab.in_S],
            ["global-intensity", "box-geometry", "localized"], "other")
        ch_rows.append(tab)
        S_set += [(d, int(c), float(s)) for c, s in zip(tab.channel[tab.in_S], tab.blob_sign[tab.in_S])]
    CH = pd.concat(ch_rows, ignore_index=True)
    CH.to_csv(os.path.join(OUT, f"E4_channels_fold{fold}{tag}.csv"), index=False)

    # ---------------------------------------------------------------- the single label-based test (dev)
    def aggregate(members):
        if not members:
            return None
        zs = []
        for d, c, sg in members:
            v = S_[d]["mm"][:, c]
            mu, sd = np.nanmean(v[trn]), np.nanstd(v[trn]) + 1e-8
            zs.append(sg * np.nan_to_num((v - mu) / sd))
        return np.sum(zs, 0) / np.sqrt(len(zs))

    def aucs(score, idx):
        ap = idx[view[idx] == "AP"]
        return roc_auc_score(y[idx], score[idx]), roc_auc_score(y[ap], score[ap])

    agg = aggregate(S_set)
    res = {"fold": fold, "net": which, "n_S": len(S_set),
           "n_S_by_depth": {d: sum(1 for m in S_set if m[0] == d) for d in DEPTHS},
           "n_S_flagged_geometry": int(CH[CH.in_S & (CH.category == "box-geometry")].shape[0]),
           "category_counts": CH.groupby(["depth", "category"]).size().unstack(fill_value=0).to_dict("index")}
    if agg is not None:
        res["dev_AUC_S"], res["dev_AUC_S_within_AP"] = aucs(agg, dv)
        res["test_AUC_S(descriptive)"], res["test_AUC_S_within_AP(descriptive)"] = aucs(agg, te)
        for d in DEPTHS:
            a_d = aggregate([m for m in S_set if m[0] == d])
            if a_d is not None:
                res[f"dev_AUC_S_{d}"] = aucs(a_d, dv)[0]
    res["GO_E5"] = bool(len(S_set) >= 10 and agg is not None and res["dev_AUC_S"] > 0.55
                        and res["dev_AUC_S_within_AP"] > 0.55)
    res["S"] = S_set

    # ---------------------------------------------------------------- R12 depth probes (diagnostic)
    scan = pd.get_dummies(pd.Series(ctx["scanner"]).where(lambda s: s.map(s.value_counts()) >= 50, "other")).values
    Z = np.c_[ctx["box_mean"], ctx["box_std"], na, (view == "AP").astype(float), ctx["overlap"].astype(float),
              geo.aspect_w_over_h.fillna(0).values, scan.astype(float)]
    Z = np.nan_to_num(Z)
    pr = []
    for d in DEPTHS + ("confounds_only",):
        X = Z if d == "confounds_only" else S_[d]["mm"]
        for kind in (("raw",) if d == "confounds_only" else ("raw", "residualised")):
            Xk = X if kind == "raw" else residualise(X, Z, trn)
            best = None
            for lam in LAMBDAS:
                sc = ridge_scores(Xk[trn], y[trn], Xk, lam * (1 if d == "confounds_only" else Xk.shape[1] / 100))
                dauc = roc_auc_score(y[dv], sc[dv])
                if best is None or dauc > best[0]:
                    best = (dauc, lam, sc)
            dauc, lam, sc = best
            pr.append({"depth": d, "features": kind, "lambda": lam, "dev_AUC": dauc,
                       "dev_AUC_within_AP": aucs(sc, dv)[1], "test_AUC(descriptive)": aucs(sc, te)[0],
                       "test_AUC_within_AP(descriptive)": aucs(sc, te)[1]})
    PR = pd.DataFrame(pr)
    PR.to_csv(os.path.join(OUT, f"E4_probes_fold{fold}{tag}.csv"), index=False)
    res["minutes"] = (time.time() - t0) / 60
    res["forward_pass_budget_images"] = BUDGET.images
    save_json(res, os.path.join(OUT, f"E4_summary_fold{fold}{tag}.json"))

    # ---------------------------------------------------------------- figure
    cols = {"global-intensity": "#c2410c", "box-geometry": "#7c3aed", "localized": "#0f766e", "other": "#9ca3af"}
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, d in zip(axs, DEPTHS):
        t = CH[CH.depth == d]
        inten = np.maximum(t.r_box_mean.abs(), t.r_box_std.abs())
        for cat, c in cols.items():
            s = t.category == cat
            ax.scatter(inten[s], t.SI[s], s=8 if cat == "other" else 14, c=c, alpha=.7, label=f"{cat} ({s.sum()})",
                       edgecolors="none")
        ax.axvline(0.2, color="#6e7781", lw=.7, ls="--")
        ax.set_title(f"{d}", fontsize=10); ax.set_xlabel("max |r| with lung-box mean / std")
        ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("stimulus selectivity SI (local / (local + global))")
    fig.suptitle(f"E4 channel reading, fold {fold} ({which}); |S| = {len(S_set)}, GO_E5 = {res['GO_E5']}")
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES, f"p3_e4_channels_fold{fold}{tag}.png"), dpi=120); plt.close()
    print(f"[{fold}{tag}] |S|={len(S_set)} {res['n_S_by_depth']} dev AUC S={res.get('dev_AUC_S', float('nan')):.3f} "
          f"(AP {res.get('dev_AUC_S_within_AP', float('nan')):.3f}) GO={res['GO_E5']} ({res['minutes']:.1f} min)",
          flush=True)
    print(PR.round(3).to_string(), flush=True)


if __name__ == "__main__":
    set_threads(int(os.environ.get("NTHREADS", 3)))
    args = sys.argv[1:]
    which = "finetuned"
    if args and args[0] == "--net":
        which, args = args[1], args[2:]
    cache = np.load(CACHE)
    for f in args:
        run_fold(int(f), cache, which)
