"""
Experiment E2 — backbone weight-space edits (task-vector arithmetic), no gradients.

Task vector  tau = theta_ft - theta_pre  (theta_pre = MIMIC-CXR torchxrayvision
DenseNet121). The fine-tuned head is always kept. The stem (conv0 + norm0) is
always taken from theta_ft: the pretrained stem expects [-1024,1024] pixels and
the fine-tuned one has adapted its BatchNorm statistics to the pipeline's [-1,1]
input, so interpolating the two would mix incompatible scales (decision log D7).

E2a  WiSE-FT interpolation / extrapolation:  theta(alpha) = theta_pre + alpha*tau,
     alpha in {0.5, 0.75, 1.25, 1.5}, with and without BN recalibration
     (BN running statistics re-estimated on TRAIN images with forward passes only).
E2b  Block-wise reversion ("lesion" study of where the useful mortality program
     lives): reset one block group to pretrained weights; then compose by reverting
     every group whose single reversion did not lower dev AUC.
E2c  Weight soups of the 10 epoch checkpoints of the run: uniform soup (epochs
     2-10) and greedy soup (add epochs in decreasing dev-AUC order if dev AUC does
     not drop). Single network with ensemble-like averaging in weight space.
All choices are made on dev; test predictions of every variant are stored.

Usage: python s06_backbone_edits.py <fold> [...]
"""
import os
import sys
import copy
import time
import numpy as np
import pandas as pd
import torch

from common import DATA, RUNS, RESULTS, IMG_SIZE, TRAIN_SEED, set_threads, save_json, CACHE
from wsp_lib import (build_model, pretrained_state, forward_pooled, bn_recalibrate, edit_summary,
                     sigmoid, Recorder, select_on_dev, BUDGET)

from common import SEG
GROUPS = {"G1_db1+tr1": ("features.denseblock1", "features.transition1"),
          "G2_db2+tr2": ("features.denseblock2", "features.transition2"),
          "G3_db3+tr3": ("features.denseblock3", "features.transition3"),
          "G4_db4+norm5": ("features.denseblock4", "features.norm5")}


def keep_ft(k):
    return (k.startswith("classifier") or k.startswith("features.conv0") or k.startswith("features.norm0")
            or k.endswith("num_batches_tracked"))


def interp(sd_pre, sd_ft, alpha, revert_groups=()):
    out = {}
    for k, v in sd_ft.items():
        if keep_ft(k):
            out[k] = v.clone()
            continue
        a = 0.0 if any(k.startswith(p) for g in revert_groups for p in GROUPS[g]) else alpha
        out[k] = sd_pre[k] + a * (v - sd_pre[k])
        if k.endswith("running_var"):
            out[k] = out[k].clamp_min(1e-5)
    return out


def average(sds):
    return {k: (sum(sd[k].float() for sd in sds) / len(sds)).to(sds[0][k].dtype)
            if torch.is_floating_point(sds[0][k]) else sds[0][k].clone() for k in sds[0]}


def run_fold(fold, df, cache):
    t0 = time.time()
    rd = os.path.join(RUNS, SEG, f"fold_{fold}", f"seed_{TRAIN_SEED}")
    z = np.load(os.path.join(rd, "best_features_all.npz"))
    ep = int(z["best_epoch"])
    sd_ft = torch.load(os.path.join(rd, f"epoch_{ep:02d}.pt"), map_location="cpu")
    sd_pre = pretrained_state(interface_fix=False)
    y = df["label"].values
    role = df[f"role_f{fold}"].values
    tr, dv, te = (np.where(role == r)[0] for r in ("train", "dev", "test"))
    dvte = np.concatenate([dv, te])
    rec = Recorder("E2_backbone", fold, y)
    model = build_model()
    states = {}

    def evaluate(name, sd, recal, dev_only=False, **meta):
        model.load_state_dict(sd)
        if recal:
            bn_recalibrate(model, cache, tr)
        sd_eval = copy.deepcopy(model.state_dict())
        idx = dv if dev_only else dvte
        _, lg = forward_pooled(model, cache, idx, role=None)
        BUDGET.add("dev", len(dv))
        if dev_only:
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(y[dv], lg)
        BUDGET.add("test", len(te))
        es = edit_summary(sd_ft, sd_eval)
        states[name] = sd_eval
        p = sigmoid(lg)
        r = rec.add(name, dv, p[:len(dv)], te, p[len(dv):], recal=recal,
                    n_params_changed=es["n_params_changed"], frac_params_changed=es["frac_changed"], **meta)
        print(f"  [{fold}] {name:34s} dev {r['dev_AUC']:.3f} test {r['test_AUC']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        return r

    evaluate("B_single", sd_ft, recal=False, alpha=1.0)
    evaluate("B_single_bnrecal", sd_ft, recal=True, alpha=1.0)

    # E2a WiSE-FT
    alphas = [0.5, 0.75, 1.25, 1.5]
    for a in alphas:
        for recal in (False, True):
            evaluate(f"E2a_alpha{a}" + ("_bnrecal" if recal else ""), interp(sd_pre, sd_ft, a), recal, alpha=a)
    cands = ["B_single", "B_single_bnrecal"] + [f"E2a_alpha{a}{s}" for a in alphas for s in ("", "_bnrecal")]
    sel_E2a = select_on_dev(rec.rows, "B_single", cands)

    # E2b block reversion (always with BN recalibration: downstream stats change)
    ref = next(r for r in rec.rows if r["variant"] == "B_single_bnrecal")["dev_AUC"]
    keep = []
    for g in GROUPS:
        r = evaluate(f"E2b_revert_{g}", interp(sd_pre, sd_ft, 1.0, (g,)), True, reverted=g)
        if r["dev_AUC"] >= ref:
            keep.append(g)
    if keep:
        evaluate("E2b_revert_composed", interp(sd_pre, sd_ft, 1.0, tuple(keep)), True, reverted="+".join(keep))
    sel_E2b = "E2b_revert_composed" if keep else "B_single_bnrecal"

    # E2c soups
    h = pd.read_csv(os.path.join(rd, "history.csv"))
    ck = {int(e): torch.load(os.path.join(rd, f"epoch_{int(e):02d}.pt"), map_location="cpu") for e in h["epoch"]}
    evaluate("E2c_uniform_soup_e2-10", average([ck[e] for e in range(2, 11)]), True, epochs="2-10")
    order = h.sort_values("dev_auc", ascending=False)["epoch"].astype(int).tolist()
    soup = [order[0]]
    cur = evaluate("tmp", ck[order[0]], False, dev_only=True)
    for e in order[1:]:
        a = evaluate("tmp", average([ck[i] for i in soup + [e]]), False, dev_only=True)
        if a >= cur:
            soup.append(e); cur = a
    evaluate("E2c_greedy_soup", average([ck[i] for i in soup]), True, epochs="+".join(map(str, sorted(soup))))
    sel_E2c = "E2c_greedy_soup"

    # E2d data-free repair of the epoch-1 checkpoint (stale norm0 statistics, D14).
    # BN running stats follow r_N = 0.9^N r_pre + (1 - 0.9^N) r_true after N steps,
    # so r_true = (r_N - 0.9^N r_pre) / (1 - 0.9^N) is recoverable from weights alone.
    sd1 = ck[1]
    n_steps = int(np.ceil(len(tr) / 8))
    fdec = 0.9 ** n_steps
    rep = {k: v.clone() for k, v in sd1.items()}
    for s in ("running_mean", "running_var"):
        k = f"features.norm0.{s}"
        rep[k] = (sd1[k] - fdec * sd_pre[k]) / (1 - fdec)
    model.load_state_dict(rep)
    _, lg_rep = forward_pooled(model, cache, dvte)
    model.load_state_dict(sd1)
    bn_recalibrate(model, cache, tr)
    data_rv = model.state_dict()["features.norm0.running_var"]
    rv_err = float(((rep["features.norm0.running_var"] - data_rv).abs() / data_rv).median())
    rv_err_before = float(((sd1["features.norm0.running_var"] - data_rv).abs() / data_rv).median())
    p_rep = sigmoid(lg_rep)
    dev_e = {e: np.load(os.path.join(rd, f"dev_probs_e{e:02d}.npy")) for e in range(1, 11)}
    test_e = {e: np.load(os.path.join(rd, f"test_probs_e{e:02d}.npy")) for e in range(1, 11)}
    rec.add("E2d_epoch1_alone_before_repair", dv, dev_e[1], te, test_e[1])
    rec.add("E2d_epoch1_alone_after_repair", dv, p_rep[:len(dv)], te, p_rep[len(dv):],
            n_params_changed=0, n_buffers_changed=128, norm0_var_rel_err_vs_data=rv_err,
            norm0_var_rel_err_before=rv_err_before)
    dev_e[1], test_e[1] = p_rep[:len(dv)], p_rep[len(dv):]
    rec.add("E2d_ens10_epoch1_repaired", dv, np.mean(list(dev_e.values()), 0), te, np.mean(list(test_e.values()), 0))
    rec.add("E2d_ens9_drop_epoch1", dv, np.mean([dev_e[e] for e in range(2, 11)], 0), te,
            np.mean([test_e[e] for e in range(2, 11)], 0))
    print(f"  [{fold}] E2d norm0 var rel. error vs data-recalibrated: before {rv_err_before:.2f} after {rv_err:.4f}")

    rec.save(RESULTS)
    sel = {"fold": fold, "E2a": sel_E2a, "E2b": sel_E2b, "E2c": sel_E2c, "greedy_soup_epochs": sorted(soup),
           "E2b_reverted_groups": keep, "forward_pass_budget_images": BUDGET.images, "minutes": (time.time() - t0) / 60}
    save_json(sel, os.path.join(RESULTS, f"E2_backbone_fold{fold}_selection.json"))
    for fam in ("E2a", "E2b", "E2c"):
        if sel[fam] in states:
            torch.save(states[sel[fam]], os.path.join(rd, f"edited_{fam}_{sel[fam]}.pt"))
    print(sel)


if __name__ == "__main__":
    set_threads(int(os.environ.get("NTHREADS", 8)))
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    cache = np.load(CACHE)
    for f in sys.argv[1:]:
        run_fold(int(f), df, cache)
