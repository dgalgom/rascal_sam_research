"""
Experiment E7 — neutralising the box-geometry shortcut (METHODS §4b; D26–D27). No gradients.

The expert lung boxes sit on a black background; box overlap/shape predicts mortality
(D24c) and every network reads it (overlap-leak AUC ≈ 0.88, D26). Edits:
  E7a  mask-only pooling: norm5 average over lung-mask positions only, mapped per channel
       to the GAP scale with train statistics (label-free); head unchanged
  E7b  background fill: the black background (and a 2-px box border strip) is replaced by a
       smooth extrapolation of the box (normalised convolution), so edges/background no
       longer encode the box shape; ± label-free BN recalibration
  E7ab both (with BN recalibration)
Each standalone on B_single and on top of contrast invariance (E6): E7a on the fold's
dev-selected E6 variant; E7b/E7ab on E6a (input standardisation then fill stays exactly
contrast-invariant; E6b's exact decomposition assumes a black background).
Label-free gate (pre-registered, D27): overlap-leak AUC on 300 train images must be at least
0.05 below B_single's. Selection: highest dev AUC among passing variants; none -> no E7. E7_inv (D29, post-pilot):
the same rule restricted to variants stacked on E6 (contrast-invariant).
Descriptive: geometry sensitivity (median |Δlogit|/SD when 8 / 16 px are eroded from the box
borders, 48 dev images); leakage on box area and aspect ratio.

Outputs: results/phase3/E7_geometry_fold{f}_{summary.csv,selection.json}, preds/...
Usage: NTHREADS=3 python s12_e7_geometry.py <fold> [...]
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from common import DATA, IMG_SIZE, set_threads, save_json, CACHE, seg_data
from wsp_lib import load_finetuned, sigmoid, Recorder, BUDGET
from p3_lib import (P3Net, predict, bn_recalibrate, input_population_stats, norm0_population_stats,
                    zero_dc_conv0, resize_mask, to_tensor_f, erode_box)
from s09_e6_contrast import load_context, shortcut_meta, OUT

N_SUB, N_GEO, GATE = 300, 48, 0.05


@torch.no_grad()
def mask_pool_stats_net(net, cache, idx, bs=16):
    G, Mk = [], []
    for s in range(0, len(idx), bs):
        f5, m, _ = net.features(to_tensor_f(np.asarray(cache[idx[s:s + bs]])))
        m5 = resize_mask(m, f5.shape[-2:])
        n = m5.sum((2, 3))
        keep = n[:, 0] > 0
        G.append(net.base.pool(f5).flatten(1)[keep]); Mk.append(((f5 * m5).sum((2, 3)) / n.clamp_min(1))[keep])
    G, Mk = torch.cat(G), torch.cat(Mk)
    return Mk.mean(0), Mk.std(0).clamp_min(1e-6), G.mean(0), G.std(0)


def run_fold(fold, cache):
    t0 = time.time()
    ctx = load_context(fold)
    tr, dv, te, y = ctx["tr"], ctx["dv"], ctx["te"], ctx["y"]
    st = np.load(seg_data("image_intensity_stats.npy"))
    geo = pd.read_csv(seg_data("segmentation_geometry.csv"))
    rng = np.random.RandomState(200 + fold)
    sub = np.sort(rng.choice(tr, N_SUB, replace=False))
    geo_idx = rng.choice(dv[~ctx["failed"][dv]], N_GEO, replace=False)
    dvte = np.concatenate([dv, te])
    e6sel = json.load(open(os.path.join(OUT, f"E6_contrast_fold{fold}_selection.json")))["E6"]
    pop_in = input_population_stats(cache, tr)
    base0 = load_finetuned(ctx["ckpt"])
    pop_n0 = norm0_population_stats(base0, cache, tr)
    rec = Recorder("E7_geometry", fold, y)
    leak, info = {}, {}

    def e6_kwargs(name):
        if name.startswith("E6a"):
            return {"input_std": pop_in}
        if name.startswith("E6b"):
            return {"norm0_inst": pop_n0}
        return {}

    def make(kw, recal, maskpool, zero_dc=False):
        base = load_finetuned(ctx["ckpt"])
        if zero_dc:
            base = zero_dc_conv0(base, cache, tr)
        net = P3Net(base, **kw)
        if recal:
            bn_recalibrate(net, cache, tr)
        if maskpool:
            net.mask_pool = mask_pool_stats_net(net, cache, sub)
            BUDGET.add("train", len(sub))
        return net

    ref_mean = None

    def evaluate(name, net, **meta):
        nonlocal ref_mean
        lsub = predict(net, cache, sub, role="train")
        lg = predict(net, cache, dvte)
        BUDGET.add("dev", len(dv)); BUDGET.add("test", len(te))
        if ref_mean is None:
            ref_mean = lsub.mean()
        shift = ref_mean - lsub.mean()                                      # keep the mean train logit
        lsub, lg = lsub + shift, lg + shift
        ld, lt = lg[:len(dv)], lg[len(dv):]
        leak[name] = roc_auc_score(ctx["overlap"][sub], lsub)
        g0 = predict(net, cache, geo_idx, role="dev")
        geo_sens = {f"geo_sens_erode{px}": float(np.median(np.abs(
            predict(net, cache, geo_idx, role="dev", transform=lambda a, p=px: erode_box(a, p)) - g0)) / ld.std())
            for px in (8, 16)}
        ok = ~ctx["failed"][te]
        extra = {"train_sub_overlap_leak_AUC": leak[name],
                 "test_sc_corr_box_area": float(np.corrcoef(lt[ok], st[te][ok, 2])[0, 1]),
                 "test_sc_corr_aspect": float(np.corrcoef(lt[ok], geo.aspect_w_over_h.values[te][ok])[0, 1]),
                 **geo_sens, **meta}
        extra.update(shortcut_meta(ctx, dv, ld, "dev_")); extra.update(shortcut_meta(ctx, te, lt, "test_sc_"))
        r = rec.add(name, dv, sigmoid(ld), te, sigmoid(lt), **extra)
        info[name] = r
        print(f"  [{fold}] {name:34s} dev {r['dev_AUC']:.3f} test {r['test_AUC']:.3f} | train-leak {leak[name]:.3f} "
              f"test overlap-leak {extra['test_sc_overlap_leak_AUC']:.3f} AP {extra['test_sc_AUC_within_AP']:.3f} "
              f"geo8 {geo_sens['geo_sens_erode8']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    evaluate("B_single", make({}, False, False))
    e6_recal = e6sel.endswith("_bnrecal")
    evaluate(f"REF_{e6sel}", make(e6_kwargs(e6sel), e6_recal, False, zero_dc=e6sel.startswith("E6c")))
    evaluate("E7a_mask_pool", make({}, False, True))
    evaluate("E7b_bg_fill", make({"bg_fill": True}, False, False))
    evaluate("E7b_bg_fill_bnrecal", make({"bg_fill": True}, True, False))
    evaluate("E7ab_bnrecal", make({"bg_fill": True}, True, True))
    evaluate(f"E7a_mask_pool+{e6sel}", make(e6_kwargs(e6sel), e6_recal, True, zero_dc=e6sel.startswith("E6c")))
    evaluate("E7b_bg_fill_bnrecal+E6a", make({"input_std": pop_in, "bg_fill": True}, True, False))
    evaluate("E7ab_bnrecal+E6a", make({"input_std": pop_in, "bg_fill": True}, True, True))

    cands = [v for v in info if v.startswith("E7")]
    passing = [v for v in cands if leak[v] <= leak["B_single"] - GATE]
    sel = max(passing, key=lambda v: info[v]["dev_AUC"]) if passing else None
    # E7_inv (D29, post-pilot, disclosed): only variants stacked on contrast invariance (E6), so the
    # geometry fix cannot reintroduce the intensity shortcut. E7 (registered) kept alongside.
    pass_inv = [v for v in passing if "+E6" in v]
    sel_inv = max(pass_inv, key=lambda v: info[v]["dev_AUC"]) if pass_inv else None
    rec.save(OUT)
    save_json({"fold": fold, "E7": sel, "E7_inv": sel_inv, "passing_gate": passing, "gate": GATE, "train_sub_overlap_leak": leak,
               "E6_selected": e6sel, "forward_pass_budget_images": BUDGET.images,
               "minutes": (time.time() - t0) / 60}, os.path.join(OUT, f"E7_geometry_fold{fold}_selection.json"))
    print(f"  [{fold}] selected E7={sel}, E7_inv={sel_inv}; passing {passing} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    set_threads(int(os.environ.get("NTHREADS", 3)))
    cache = np.load(CACHE)
    for f in sys.argv[1:]:
        run_fold(int(f), cache)
