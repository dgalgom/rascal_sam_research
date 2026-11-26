"""
Experiment E5 — amplifying localized channels (METHODS §4b; D24–D25). No gradients.
Runs only if E4 returned GO_E5 for the fold (override: --force, reported as such).

  E5a  head re-weighting toward the norm5 members of S:
       w' = (1-λ)·w + λ·s·u_S, u_S signed by the stimulus response (not by labels),
       s matches the train logit SD; bias keeps the mean train logit. λ ∈ {0.25, 0.5, 1}
  E5b  in-backbone amplification: rows of transition{1,2,3}.conv.weight producing the
       transition members of S multiplied by α ∈ {1.5, 2, 3}; downstream BN not recalibrated
  E5c  localized pooling for norm5 members of S (mean of top 10% lung positions), feature
       rescaled to the GAP SD on train; bias keeps the mean train logit
  E5d  best E5 variant on dev, applied on top of the fold's dev-selected E6 variant
Selection on dev: highest dev AUC among E5 variants and B_single (as for E1–E3 families).

Outputs: results/phase3/E5_amplify_fold{f}_{summary.csv,selection.json}, preds/...
Usage: NTHREADS=3 python s11_e5_amplify.py [--force] <fold> [...]
"""
import os
import sys
import json
import time
import copy
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import DATA, RUNS, IMG_SIZE, TRAIN_SEED, set_threads, save_json, CACHE, SEG
from wsp_lib import load_finetuned, sigmoid, Recorder, BUDGET, select_on_dev
from p3_lib import (P3Net, predict, bn_recalibrate, input_population_stats, norm0_population_stats,
                    zero_dc_conv0, resize_mask, to_tensor_f)
from s09_e6_contrast import load_context, shortcut_meta, OUT

LAMS, ALPHAS = (0.25, 0.5, 1.0), (1.5, 2.0, 3.0)


@torch.no_grad()
def norm5_pooled(net, cache, idx, ch, bs=16):
    """GAP and top-10%-masked pooled values of norm5 channels ch (for E5c scaling)."""
    gap, top = [], []
    for s in range(0, len(idx), bs):
        x = to_tensor_f(np.asarray(cache[idx[s:s + bs]]))
        f5, m, _ = net.features(x)
        gap.append(net.base.pool(f5).flatten(1)[:, ch].numpy())
        lp = P3Net(net.base, local_pool=(ch, torch.ones(len(ch))))
        top.append(lp.pool(f5, m)[:, ch].numpy())
    return np.concatenate(gap), np.concatenate(top)


def e6_network(fold, ctx, cache):
    sel = json.load(open(os.path.join(OUT, f"E6_contrast_fold{fold}_selection.json")))["E6"]
    base = load_finetuned(ctx["ckpt"])
    if sel.startswith("E6a"):
        net = P3Net(base, input_std=input_population_stats(cache, ctx["tr"]))
    elif sel.startswith("E6b"):
        net = P3Net(base, norm0_inst=norm0_population_stats(base, cache, ctx["tr"]))
    else:
        net = P3Net(zero_dc_conv0(base, cache, ctx["tr"]))
    if sel.endswith("_bnrecal"):
        bn_recalibrate(net, cache, ctx["tr"])
    return sel, net


def run_fold(fold, cache, force=False):
    t0 = time.time()
    ctx = load_context(fold)
    tr, dv, te, y = ctx["tr"], ctx["dv"], ctx["te"], ctx["y"]
    summ = json.load(open(os.path.join(OUT, f"E4_summary_fold{fold}.json")))
    if not summ["GO_E5"] and not force:
        save_json({"fold": fold, "E5": None, "reason": "E4 no-go", "E4": {k: summ.get(k) for k in
                   ("n_S", "dev_AUC_S", "dev_AUC_S_within_AP")}},
                  os.path.join(OUT, f"E5_amplify_fold{fold}_selection.json"))
        print(f"[{fold}] E4 no-go: E5 not run", flush=True)
        return
    S = summ["S"]
    S5 = [(c, s) for d, c, s in S if d == "norm5"]
    St = {d: [c for dd, c, _ in S if dd == d] for d in ("transition1", "transition2", "transition3")}
    rec = Recorder("E5_amplify", fold, y)
    dvte = np.concatenate([dv, te])
    rd = os.path.join(RUNS, SEG, f"fold_{fold}", f"seed_{TRAIN_SEED}")
    z = np.load(os.path.join(rd, "best_features_all.npz"))
    feats = z["feats"]
    base = load_finetuned(ctx["ckpt"])
    w = base.classifier.weight.detach().numpy()[0].astype(np.float64)
    b = float(base.classifier.bias.detach().numpy()[0])
    edits = {}

    def add(name, ld, lt, **meta):
        meta.update(shortcut_meta(ctx, dv, ld, "dev_")); meta.update(shortcut_meta(ctx, te, lt, "test_sc_"))
        r = rec.add(name, dv, sigmoid(ld), te, sigmoid(lt), forced=force, **meta)
        print(f"  [{fold}] {name:28s} dev {r['dev_AUC']:.3f} test {r['test_AUC']:.3f} "
              f"| test AP {meta['test_sc_AUC_within_AP']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    add("B_single", feats[dv] @ w + b, feats[te] @ w + b)

    # E5a — head re-weighting (no forward passes: pooled features already stored)
    if S5:
        u = np.zeros(1024)
        for c, sg in S5:
            u[c] = sg / np.sqrt(len(S5))
        s = (feats[tr] @ w).std() / ((feats[tr] @ u).std() + 1e-12)
        for lam in LAMS:
            w2 = (1 - lam) * w + lam * s * u
            b2 = b + (feats[tr] @ w).mean() - (feats[tr] @ w2).mean()
            add(f"E5a_head_lambda{lam}", feats[dv] @ w2 + b2, feats[te] @ w2 + b2, lam=lam, n_S5=len(S5))
            edits[f"E5a_head_lambda{lam}"] = ("head", w2, b2)

    # E5b — in-backbone amplification of transition channels
    if any(St.values()):
        for a in ALPHAS:
            bb = copy.deepcopy(base)
            n_changed = 0
            for d, chs in St.items():
                if chs:
                    Wt = getattr(bb.features, d).conv.weight.data
                    Wt[chs] *= a
                    n_changed += Wt[chs].numel()
            lg = predict(P3Net(bb), cache, dvte)
            BUDGET.add("dev", len(dv)); BUDGET.add("test", len(te))
            add(f"E5b_amplify_alpha{a}", lg[:len(dv)], lg[len(dv):], alpha=a, n_params_changed=n_changed)
            edits[f"E5b_amplify_alpha{a}"] = ("amplify", a, St)

    # E5c — localized pooling of norm5 members
    if S5:
        ch = torch.tensor([c for c, _ in S5])
        sub = np.random.RandomState(fold).choice(tr, min(200, len(tr)), replace=False)
        gap, top = norm5_pooled(P3Net(base), cache, sub, ch)
        BUDGET.add("train", len(sub))
        scale = torch.tensor(gap.std(0) / (top.std(0) + 1e-8), dtype=torch.float32)
        net = P3Net(base, local_pool=(ch, scale))
        shift = (feats[sub] @ w + b).mean() - predict(net, cache, sub).mean()
        lg = predict(net, cache, dvte) + shift
        BUDGET.add("dev", len(dv)); BUDGET.add("test", len(te))
        add("E5c_local_pool", lg[:len(dv)], lg[len(dv):], n_S5=len(S5))
        edits["E5c_local_pool"] = ("pool", ch, scale, shift)

    cands = ["B_single"] + list(edits)
    sel = select_on_dev(rec.rows, "B_single", cands)

    # E5d — best E5 edit on top of the dev-selected E6 network
    e6sel = None
    if sel != "B_single" and os.path.exists(os.path.join(OUT, f"E6_contrast_fold{fold}_selection.json")):
        e6sel, net6 = e6_network(fold, ctx, cache)
        kind = edits[sel][0]
        if kind == "head":
            _, w2, b2 = edits[sel]
            net6.base.classifier.weight.data = torch.tensor(w2[None], dtype=torch.float32)
            net6.base.classifier.bias.data = torch.tensor([b2], dtype=torch.float32)
            lg = predict(net6, cache, dvte)
        elif kind == "amplify":
            _, a, chs = edits[sel]
            for d, cc in chs.items():
                if cc:
                    getattr(net6.base.features, d).conv.weight.data[cc] *= a
            lg = predict(net6, cache, dvte)
        else:
            _, ch, scale, shift = edits[sel]
            net6.local_pool = (ch, scale)
            lg = predict(net6, cache, dvte) + shift
        BUDGET.add("dev", len(dv)); BUDGET.add("test", len(te))
        add(f"E5d_{sel}+{e6sel}", lg[:len(dv)], lg[len(dv):])
    rec.save(OUT)
    save_json({"fold": fold, "E5": sel, "E5d_on": e6sel, "forced": force, "n_S": len(S), "n_S5": len(S5),
               "n_St": {d: len(c) for d, c in St.items()}, "forward_pass_budget_images": BUDGET.images,
               "minutes": (time.time() - t0) / 60}, os.path.join(OUT, f"E5_amplify_fold{fold}_selection.json"))
    print(f"  [{fold}] selected {sel} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    set_threads(int(os.environ.get("NTHREADS", 3)))
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    cache = np.load(CACHE)
    for f in args:
        run_fold(int(f), cache, force)
