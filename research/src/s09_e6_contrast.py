"""
Experiment E6 — contrast-invariant input interface (METHODS §4b; D24–D25). No gradients.

Variants of the selected seed-42 checkpoint (each with and without label-free BN
recalibration on train):
  E6a  masked per-image input standardisation (parameter-free layer before conv0)
  E6b  exact per-channel standardisation at norm0's input (BatchNorm route)
  E6c  zero-DC conv0 filters (brightness only; analytic norm0 mean correction)
Invariance check on dev images (label-free): median |Δlogit| / SD(dev logits) under
synthetic global changes inside the lung box. Shortcut metrics on dev and test.
Selection (pre-registered, D25): among variants whose median normalised |Δlogit| over
the affine + missing-window changes is ≤ 0.10, the highest dev AUC; if none pass,
the most invariant one.

Outputs: results/phase3/E6_contrast_fold{f}_{summary.csv,selection.json,invariance.csv},
         results/phase3/preds/E6_contrast_fold{f}_preds.csv.gz
Usage: NTHREADS=3 python s09_e6_contrast.py <fold> [...]
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from common import DATA, RUNS, RESULTS, IMG_SIZE, TRAIN_SEED, set_threads, save_json, CACHE, seg_data
from wsp_lib import load_finetuned, sigmoid, Recorder, BUDGET
from p3_lib import (P3Net, predict, bn_recalibrate, input_population_stats, norm0_population_stats,
                    zero_dc_conv0, global_transform)

from common import SEG
OUT = os.path.join(RESULTS, "phase3")
os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
N_INV = 48
INV_PASS = 0.10
TRANSFORMS = [("contrast", 0.5), ("contrast", 0.75), ("contrast", 1.25), ("contrast", 1.5),
              ("brightness", -30), ("brightness", 30), ("missing_window", None),
              ("gamma", 0.7), ("gamma", 1.4)]                       # gamma is non-affine: reported, not gated
AFFINE = [t for t in TRANSFORMS if t[0] != "gamma"]


def load_context(fold):
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    st = np.load(seg_data("image_intensity_stats.npy"))
    geo = pd.read_csv(seg_data("segmentation_geometry.csv"))
    rd = os.path.join(RUNS, SEG, f"fold_{fold}", f"seed_{TRAIN_SEED}")
    ep = json.load(open(os.path.join(rd, "selection.json")))["best_epoch"]
    role = df[f"role_f{fold}"].values
    tr, dv, te = (np.where(role == r)[0] for r in ("train", "dev", "test"))
    ctx = {"df": df, "y": df["label"].values, "view": df["ViewPosition"].fillna("NA").values,
           "scanner": df["uid_root"].fillna("NA").values, "box_mean": st[:, 0], "box_std": st[:, 1],
           "failed": st[:, 2] < 0.05, "overlap": ((geo.n_regions == 1) & (geo.aspect_w_over_h >= 0.6)).values,
           "tr": tr, "dv": dv, "te": te, "ckpt": os.path.join(rd, f"epoch_{ep:02d}.pt"), "epoch": ep}
    return ctx


def shortcut_meta(ctx, idx, logit, prefix):
    """Within-stratum AUCs and leakage of the score (higher leak = more shortcut)."""
    y, v, sc = ctx["y"][idx], ctx["view"][idx], ctx["scanner"][idx]
    out = {}
    ap = v == "AP"
    out[f"{prefix}AUC_within_AP"] = roc_auc_score(y[ap], logit[ap]) if 0 < y[ap].sum() < ap.sum() else np.nan
    aucs = [roc_auc_score(y[sc == s], logit[sc == s]) for s in np.unique(sc)
            if (sc == s).sum() >= 30 and 3 <= y[sc == s].sum() < (sc == s).sum()]
    out[f"{prefix}AUC_within_scanner_mean"] = float(np.mean(aucs)) if aucs else np.nan
    m = np.isin(v, ["AP", "PA"])
    out[f"{prefix}view_leak_AUC"] = roc_auc_score(v[m] == "AP", logit[m])
    out[f"{prefix}NA_leak_AUC"] = roc_auc_score(v == "NA", logit)
    ok = ~ctx["failed"][idx]
    out[f"{prefix}corr_box_mean"] = float(np.corrcoef(logit[ok], ctx["box_mean"][idx][ok])[0, 1])
    out[f"{prefix}corr_box_std"] = float(np.corrcoef(logit[ok], ctx["box_std"][idx][ok])[0, 1])
    ov = ctx["overlap"][idx]                                            # SAM conditions have ~no overlapping regions (D30)
    out[f"{prefix}overlap_leak_AUC"] = roc_auc_score(ov, logit) if 0 < ov.sum() < len(ov) else np.nan
    return out


def invariance(net, cache, idx, sd_logit):
    base = predict(net, cache, idx, role="dev")
    rows = {}
    for kind, val in TRANSFORMS:
        lg = predict(net, cache, idx, role="dev", transform=global_transform(kind, val, ref=(78.0, 19.75)))
        rows[f"{kind}_{val}"] = float(np.median(np.abs(lg - base)) / sd_logit)
    aff = [rows[f"{k}_{v}"] for k, v in AFFINE]
    return rows, float(np.median(aff))


def run_fold(fold, cache):
    t0 = time.time()
    ctx = load_context(fold)
    tr, dv, te, y = ctx["tr"], ctx["dv"], ctx["te"], ctx["y"]
    dvte = np.concatenate([dv, te])
    rng = np.random.RandomState(fold)
    inv_idx = rng.choice(dv[~ctx["failed"][dv]], N_INV, replace=False)
    rec = Recorder("E6_contrast", fold, y)
    base = load_finetuned(ctx["ckpt"])
    pops = {"input": input_population_stats(cache, tr), "norm0": norm0_population_stats(base, cache, tr)}
    variants = {
        "B_single": lambda: P3Net(load_finetuned(ctx["ckpt"])),
        "E6a_input_std": lambda: P3Net(load_finetuned(ctx["ckpt"]), input_std=pops["input"]),
        "E6b_norm0_instance": lambda: P3Net(load_finetuned(ctx["ckpt"]), norm0_inst=pops["norm0"]),
        "E6c_zero_dc_conv0": lambda: P3Net(zero_dc_conv0(load_finetuned(ctx["ckpt"]), cache, tr)),
    }
    inv_rows, summary = [], {}
    for name, make in variants.items():
        for recal in (False, True):
            if name == "B_single" and recal:
                continue
            vname = name + ("_bnrecal" if recal else "")
            net = make()
            if recal:
                bn_recalibrate(net, cache, tr)
            lg = predict(net, cache, dvte, role=None)
            BUDGET.add("dev", len(dv)); BUDGET.add("test", len(te))
            ld, lt = lg[:len(dv)], lg[len(dv):]
            inv, inv_med = invariance(net, cache, inv_idx, ld.std())
            meta = {"recal": recal, "invariance_median_affine": inv_med,
                    "invariance_gamma": float(np.median([inv["gamma_0.7"], inv["gamma_1.4"]]))}
            meta.update(shortcut_meta(ctx, dv, ld, "dev_"))
            meta.update(shortcut_meta(ctx, te, lt, "test_sc_"))
            r = rec.add(vname, dv, sigmoid(ld), te, sigmoid(lt), **meta)
            inv_rows.append({"variant": vname, **inv, "median_affine": inv_med})
            summary[vname] = r
            print(f"  [{fold}] {vname:28s} dev {r['dev_AUC']:.3f} test {r['test_AUC']:.3f} | inv {inv_med:.3f} "
                  f"| test AP {meta['test_sc_AUC_within_AP']:.3f} NA-leak {meta['test_sc_NA_leak_AUC']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    # ---------------------------------------------------------------- dev-only selection (D25)
    cands = [v for v in summary if v.startswith("E6")]
    passing = [v for v in cands if summary[v]["invariance_median_affine"] <= INV_PASS]
    sel = (max(passing, key=lambda v: summary[v]["dev_AUC"]) if passing
           else min(cands, key=lambda v: summary[v]["invariance_median_affine"]))
    rec.save(OUT)
    pd.DataFrame(inv_rows).to_csv(os.path.join(OUT, f"E6_contrast_fold{fold}_invariance.csv"), index=False)
    save_json({"fold": fold, "E6": sel, "passing_invariance": passing, "inv_threshold": INV_PASS,
               "pop_input_mean_sd": pops["input"], "epoch": ctx["epoch"],
               "forward_pass_budget_images": BUDGET.images, "minutes": (time.time() - t0) / 60},
              os.path.join(OUT, f"E6_contrast_fold{fold}_selection.json"))
    print(f"  [{fold}] selected {sel}; passing {passing}; {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    set_threads(int(os.environ.get("NTHREADS", 3)))
    cache = np.load(CACHE)
    for f in sys.argv[1:]:
        run_fold(int(f), cache)
