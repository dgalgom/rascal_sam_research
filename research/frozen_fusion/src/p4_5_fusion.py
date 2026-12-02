"""
P4.5 — Fusion of frozen-model features (plan §7.1 F01/F03/F05–F07/F09; protocol configs/experiment.json).

Blocks (per condition I0–I3, P0 native preprocessing):
  semantic (StandardScaler only):  xrv6 = locked F02 fallback (6 named XRV logits), xrv18 (all 18 XRV logits),
                                   cxr3 = logit of COVIDNet-CXR-3 P(COVID positive)
  embedding (StandardScaler -> PCA(k) -> StandardScaler, fitted on training rows only):
                                   moco (1,024-d), chexfound (CLS, 1,024-d), glori (40 GLoRI logits; sensitivity only, D39/D45)
Feature sets:
  F01_cxr3 [cxr3]; F03 [xrv18, cxr3] (GEO/OPC unavailable, D37);
  F05 [moco, chexfound]; F06 [xrv6, moco, chexfound] (combined fusion);
  F07 = F06 minus one family: F07_minus_xrv6 (= F05), F07_minus_moco, F07_minus_chexfound;
  F05w / F06w: same with each standardised block scaled by 1/sqrt(width) (plan §7.2 block-weighting comparison);
  S_F06_glori [xrv6, moco, chexfound, glori] (GLoRI sensitivity, user-approved 2026-12-01).
Head: unweighted L2 logistic. (k, C) tuned jointly by inner stratified 4-fold CV on outer-train (neg log loss);
  k per embedding block in {4, 8, 16} with total latent dimension <= 32 (so {4, 8} for 3 embedding blocks);
  C in {0.001 … 10}; rule "1se" (locked: smallest k, then smallest C within 1 SE) and "best" (sensitivity A).
F09 (secondary late fusion): base mortality heads [xrv6 ridge, moco probe, chexfound probe] are cross-fitted inside
  outer-train (inner 4-fold, each base head tuned inside its own training part); a ridge-logistic stacker on the
  base logits is tuned (1-SE) and fitted on those cross-fitted predictions; base heads are then refitted on the whole
  outer-train and the stacker scores dev/test. Variants: F09 (PCA probes, the registered F04), F09_direct (direct
  ridge probes, plan §7.2 secondary probe), S_F09_glori (+ GLoRI head; sensitivity).
Dev is used only for the threshold and the secondary calibration maps; outer-test never for fitting or selection.
Complete-case per pipeline (rows with any non-finite block are excluded; comparators on the same rows).
Outputs: results/P4_5_{metrics,contrasts,key_secondary_holm,ablation,fits,diversity}.*; runs/P4_5/preds_test.csv.gz
(restricted). Usage: ../.venv/bin/python src/p4_5_fusion.py
"""
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import evalkit as ek

FF = ek.FF
CONDS = ["I0_full", "I1_experts", "I2_sam_bbox", "I3_sam_mask"]
KS, CS, CS_DIRECT = [4, 8, 16], [0.001, 0.01, 0.1, 1, 10], [0.0001, 0.001, 0.01, 0.1, 1]
if os.environ.get("P45_DRY"):  # engineering dry run only (one-point grids); outputs are overwritten by the real run
    KS, CS, CS_DIRECT = [4], [0.01], [0.001]
MAX_LATENT = 32
XRV6 = ["Pneumonia", "Edema", "Infiltration", "Consolidation", "Lung Opacity", "Effusion"]
EMB = {"moco", "chexfound", "glori"}
M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
CTX = ek.context(M)
Y, N = CTX["y"], len(M)
ROLES = {f: M[f"role_f{f}"].values for f in range(4)}

SETS = {  # name: (blocks, weighted, sensitivity-only)
    "F01_cxr3": (["cxr3"], False, False),
    "F03": (["xrv18", "cxr3"], False, False),
    "F05": (["moco", "chexfound"], False, False),
    "F05w": (["moco", "chexfound"], True, False),
    "F06": (["xrv6", "moco", "chexfound"], False, False),
    "F06w": (["xrv6", "moco", "chexfound"], True, False),
    "F07_minus_moco": (["xrv6", "chexfound"], False, False),
    "F07_minus_chexfound": (["xrv6", "moco"], False, False),
    "S_F06_glori": (["xrv6", "moco", "chexfound", "glori"], False, True),
}
STACKS = {"F09": (["xrv6", "moco", "chexfound"], "pca", False),
          "F09_direct": (["xrv6", "moco", "chexfound"], "direct", False),
          "S_F09_glori": (["xrv6", "moco", "chexfound", "glori"], "pca", True)}


# ------------------------------------------------------------------ features
def load_blocks(cond):
    z = np.load(os.path.join(FF, "cache", f"xrv_all_P0_{cond}.npz"))
    names = list(z["pathologies"])
    B = {"xrv6": z["logits"][:, [names.index(c) for c in XRV6]], "xrv18": z["logits"]}
    p = np.load(os.path.join(FF, "cache", f"covidnet_CXR-3_P0_{cond}.npz"))["softmax"][:, 1].astype(np.float64)
    lg = np.full(N, np.nan)
    fin = np.isfinite(p)
    lg[fin] = ek.logit(np.clip(p[fin], 1e-6, 1 - 1e-6))  # non-finite (black exports) stay NaN -> complete-case
    B["cxr3"] = lg[:, None]
    B["moco"] = np.load(os.path.join(FF, "cache", f"moco_P0_{cond}.npz"))["emb"]
    B["chexfound"] = np.load(os.path.join(FF, "cache", f"chexfound_P0_{cond}.npz"))["cls"]
    B["glori"] = np.load(os.path.join(FF, "cache", f"glori_P0_{cond}.npz"))["logits"]
    for k in B:
        B[k] = B[k].astype(np.float64)
        assert len(B[k]) == N
    return B


def assemble(B, blocks):
    X = np.concatenate([B[b] for b in blocks], 1)
    ok = np.isfinite(X).all(1)
    X = np.where(ok[:, None], X, 0.0)  # placeholder rows are never used (excluded from fit and evaluation)
    sl, s = {}, 0
    for b in blocks:
        sl[b] = list(range(s, s + B[b].shape[1])); s += B[b].shape[1]
    return X, ok, sl


# ------------------------------------------------------------------ pipelines
def _scale(w):
    return FunctionTransformer(lambda a, w=w: a * w)


def make(sl, k, c, f, weighted):
    steps = []
    for b, cols in sl.items():
        if b in EMB:
            st = [("s1", StandardScaler()), ("pca", PCA(n_components=k, random_state=f)), ("s2", StandardScaler())]
            width = k
        else:
            st = [("s1", StandardScaler())]
            width = len(cols)
        if weighted:
            st.append(("w", _scale(1 / np.sqrt(width))))
        steps.append((b, Pipeline(st), cols))
    return Pipeline([("blocks", ColumnTransformer(steps)), ("lr", LogisticRegression(C=c, max_iter=5000))])


def grid_for(sl, probe="pca"):
    n_emb = sum(b in EMB for b in sl)
    if probe == "direct":
        return [(None, c) for c in CS_DIRECT]
    if n_emb == 0:
        return [(None, c) for c in CS]
    return [(k, c) for k in KS if k * n_emb <= MAX_LATENT for c in CS]


def make_direct(c):
    return Pipeline([("s1", StandardScaler()), ("lr", LogisticRegression(C=c, max_iter=5000))])


def tune(X, y, sl, f, rule, weighted=False, probe="pca", seed_offset=0):
    """Inner stratified 4-fold CV on the given (training) rows only; returns the fitted pipeline and the choice."""
    grid = grid_for(sl, probe)
    build = (lambda g: make_direct(g[1])) if probe == "direct" else (lambda g: make(sl, g[0], g[1], f, weighted))
    L = {g: [] for g in grid}
    for a, b in StratifiedKFold(4, shuffle=True, random_state=42 + f + seed_offset).split(X, y):
        for g in grid:
            p = build(g).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
            L[g].append(log_loss(y[b], p, labels=[0, 1]))
    mean = {g: np.mean(v) for g, v in L.items()}
    se = {g: np.std(v, ddof=1) / 2 for g, v in L.items()}
    best = min(mean, key=mean.get)
    chosen = best if rule == "best" else min((g for g in grid if mean[g] <= mean[best] + se[best]),
                                             key=lambda g: ((g[0] or 0), g[1]))
    return build(chosen).fit(X, y), {"best": list(best), "chosen": list(chosen)}


def finish(name, group, pdv_by_f, pt_by_f, ok, extra):
    """Shared: raw / ishift / platt outputs with per-fold dev thresholds."""
    probs = {v: np.full(N, np.nan) for v in ["raw", "ishift", "platt"]}
    thr = {v: {} for v in probs}
    for f in range(4):
        dv, te = (ROLES[f] == "dev") & ok, (ROLES[f] == "test") & ok
        pdv, pt = pdv_by_f[f], pt_by_f[f]
        maps = {"raw": (0.0, 1.0), "ishift": ek.intercept_shift_fit(pdv, Y[dv]), "platt": ek.platt_fit(pdv, Y[dv])}
        for v, ab in maps.items():
            a, b = (pdv, pt) if v == "raw" else (ek.apply_map(pdv, ab), ek.apply_map(pt, ab))
            probs[v][te] = b
            thr[v][f] = ek.dev_threshold(Y[dv], a)
    return [{"name": f"{name}|{v}", "group": group, "prob": probs[v], "thr_by_fold": thr[v], "ok": ok, **extra}
            for v in probs]


def fit_set(B, setname, cond, rule):
    blocks, weighted, sens = SETS[setname]
    X, ok, sl = assemble(B, blocks)
    t0, reg, pdv, pt = time.time(), [], {}, {}
    for f in range(4):
        tr, dv, te = (ROLES[f] == "train") & ok, (ROLES[f] == "dev") & ok, (ROLES[f] == "test") & ok
        pipe, info = tune(X[tr], Y[tr], sl, f, rule, weighted)
        pdv[f], pt[f] = pipe.predict_proba(X[dv])[:, 1], pipe.predict_proba(X[te])[:, 1]
        coefs = {}
        if all(b not in EMB for b in blocks):  # scalar blocks: standardised coefficients (stability across folds)
            names = sum([[f"{b}:{i}" for i in range(len(c))] for b, c in sl.items()], [])
            coefs = dict(zip(names, np.round(pipe.named_steps["lr"].coef_.ravel(), 4).tolist()))
        elif "xrv6" in blocks and not weighted:
            coefs = {f"xrv6:{XRV6[i]}": round(float(c), 4)
                     for i, c in enumerate(pipe.named_steps["lr"].coef_.ravel()[:6])}
        reg.append({"fold": f, **info, "dev_AUC": round(roc_auc_score(Y[dv], pdv[f]), 4), "std_coefs": coefs})
    nm = f"{setname}|{cond}|{rule}"
    out = finish(nm, "P4.5 " + ("sensitivity (GLoRI)" if sens else setname.split("_")[0]), pdv, pt, ok,
                 {"set": setname, "cond": cond, "rule": rule})
    return out, {"pipeline": nm, "blocks": blocks, "weighted": weighted, "n_excluded_nonfinite": int((~ok).sum()),
                 "seconds_total": round(time.time() - t0, 1), "folds": reg}


# ------------------------------------------------------------------ F09 late fusion
def base_head(B, b, probe):
    X = B[b]
    sl = {b: list(range(X.shape[1]))}
    pr = "pca" if b not in EMB else probe
    return X, sl, pr


def fit_stack(B, stackname, cond):
    members, probe, sens = STACKS[stackname]
    _, ok, _ = assemble(B, members)
    t0, reg, pdv, pt = time.time(), [], {}, {}
    for f in range(4):
        tr, dv, te = (ROLES[f] == "train") & ok, (ROLES[f] == "dev") & ok, (ROLES[f] == "test") & ok
        itr = np.where(tr)[0]
        Z = np.zeros((len(itr), len(members)))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=1000 + f).split(itr, Y[itr]):
            for j, m in enumerate(members):  # each base head tuned and fitted inside the cross-fit training part
                X, sl, pr = base_head(B, m, probe)
                h, _ = tune(X[itr[a]], Y[itr[a]], sl, f, "1se", probe=pr, seed_offset=100)
                Z[b, j] = ek.logit(np.clip(h.predict_proba(X[itr[b]])[:, 1], 1e-6, 1 - 1e-6))
        stk, sinfo = tune(Z, Y[itr], {"z": list(range(len(members)))}, f, "1se", seed_offset=200)
        Zd, Zt, binfo = [], [], {}
        for m in members:  # refit base heads on the whole outer-train
            X, sl, pr = base_head(B, m, probe)
            h, info = tune(X[tr], Y[tr], sl, f, "1se", probe=pr)
            binfo[m] = info["chosen"]
            Zd.append(ek.logit(np.clip(h.predict_proba(X[dv])[:, 1], 1e-6, 1 - 1e-6)))
            Zt.append(ek.logit(np.clip(h.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)))
        pdv[f] = stk.predict_proba(np.column_stack(Zd))[:, 1]
        pt[f] = stk.predict_proba(np.column_stack(Zt))[:, 1]
        w = stk.named_steps["lr"].coef_.ravel() / stk.named_steps["blocks"].transformers_[0][1].named_steps["s1"].scale_
        reg.append({"fold": f, "stacker_C": sinfo["chosen"][1], "base_choices": binfo,
                    "stacker_weight_per_logit": dict(zip(members, np.round(w, 4).tolist())),
                    "crossfit_base_AUC": {m: round(roc_auc_score(Y[itr], Z[:, j]), 4) for j, m in enumerate(members)},
                    "dev_AUC": round(roc_auc_score(Y[dv], pdv[f]), 4)})
    nm = f"{stackname}|{cond}|1se"
    out = finish(nm, "P4.5 " + ("sensitivity (GLoRI)" if sens else "F09"), pdv, pt, ok,
                 {"set": stackname, "cond": cond, "rule": "1se"})
    return out, {"pipeline": nm, "members": members, "probe": probe, "n_excluded_nonfinite": int((~ok).sum()),
                 "seconds_total": round(time.time() - t0, 1), "folds": reg}


# ------------------------------------------------------------------ contrasts
def paired_ext(y, p_ref, p_new, n=2000, seed=42):
    """ΔAUC (DeLong p + bootstrap CI) plus paired-bootstrap ΔAP and ΔBrier (new − ref)."""
    out = ek.paired_delta(y, p_ref, p_new, n=n, seed=seed)
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    dap, dbr = [], []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        dap.append(average_precision_score(y[i], p_new[i]) - average_precision_score(y[i], p_ref[i]))
        dbr.append(brier_score_loss(y[i], p_new[i]) - brier_score_loss(y[i], p_ref[i]))
    out.update({"dAP": average_precision_score(y, p_new) - average_precision_score(y, p_ref),
                "dAP_lo": float(np.percentile(dap, 2.5)), "dAP_hi": float(np.percentile(dap, 97.5)),
                "dBrier": brier_score_loss(y, p_new) - brier_score_loss(y, p_ref),
                "dBrier_lo": float(np.percentile(dbr, 2.5)), "dBrier_hi": float(np.percentile(dbr, 97.5))})
    return out


def _ev(a):
    return ek.evaluate(a[0], CTX, subset=a[1])


def _pe(a):
    return paired_ext(*a)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def run_cond(cond):
    B = load_blocks(cond)
    pipes, regs = [], []
    for s in SETS:
        for rule in ["1se", "best"]:
            p, r = fit_set(B, s, cond, rule)
            pipes += p; regs.append(r)
            print(r["pipeline"], r["seconds_total"], "s", [x["chosen"] for x in r["folds"]], flush=True)
    for s in STACKS:
        p, r = fit_stack(B, s, cond)
        pipes += p; regs.append(r)
        print(r["pipeline"], r["seconds_total"], "s", [x["stacker_weight_per_logit"] for x in r["folds"]], flush=True)
    return pipes, regs


def main(eval_only=False):
    t0 = time.time()
    import p4_2_xrv
    comps = {p["name"]: p for p in p4_2_xrv.comparators()}
    P2 = pd.read_csv(os.path.join(FF, "runs", "P4_2", "preds_test.csv.gz"))
    P4 = pd.read_csv(os.path.join(FF, "runs", "P4_4", "preds_test_chexfound_chexfound_patch.csv.gz"))
    assert (P2.idx.values == M.idx.values).all() and (P4.idx.values == M.idx.values).all()
    f02 = {c: P2[f"F02fb_xrv6_{c}_raw"].values for c in CONDS}
    cf_pca = {c: P4[f"chexfound|pca|{c}|1se|raw"].values for c in CONDS}
    cf_dir = {c: P4[f"chexfound|direct|{c}|1se|raw"].values for c in CONDS}

    pk = os.path.join(FF, "runs", "P4_5", "fitted.pkl")  # restricted (patient-level predictions)
    os.makedirs(os.path.dirname(pk), exist_ok=True)
    if eval_only:
        pipes, regs, t_fit = pickle.load(open(pk, "rb"))
    else:
        pipes, regs = [], []
        with mp.get_context("spawn").Pool(len(CONDS)) as pool:  # one process per condition (independent fits)
            for p, r in pool.map(run_cond, CONDS):
                pipes += p; regs += r
        t_fit = time.time() - t0
        pickle.dump((pipes, regs, t_fit), open(pk, "wb"))  # persist before any evaluation
        pr = pd.DataFrame({"idx": M.idx, "label": Y, "fold": M.fold})
        for p in pipes:
            pr[p["name"]] = p["prob"]
        pr.to_csv(os.path.join(FF, "runs", "P4_5", "preds_test.csv.gz"), index=False)
    t_ev = time.time()

    with mp.get_context("spawn").Pool(14) as pool:  # metrics (bootstrap CIs) in parallel
        met = pd.DataFrame(pool.map(_ev, [(p, None) for p in comps.values()] + [(p, p["ok"]) for p in pipes],
                                    chunksize=4))
    met.to_csv(os.path.join(FF, "results", "P4_5_metrics.csv"), index=False)
    keep = ~ek.conflict_mask(N)
    raw = [p for p in pipes if p["name"].endswith("|raw")]
    pd.DataFrame([ek.evaluate(p, CTX, subset=keep & p["ok"]) for p in raw] +
                 [ek.evaluate(comps["B2 std-input ens30 dev-platt"], CTX, subset=keep)]).to_csv(
        os.path.join(FF, "results", "P4_5_metrics_excl_conflicts.csv"), index=False)

    # contrasts: every raw pipeline vs B2 dev-Platt, F02 (same condition), CheXFound PCA (locked F04) and direct probe
    byname = {p["name"]: p for p in raw}
    con, tasks = [], []
    for p in raw:
        c = p["cond"]
        refs = {"B2 std-input ens30 dev-platt": comps["B2 std-input ens30 dev-platt"]["prob"],
                f"F02 XRV-6 {c}": f02[c], f"F04 CheXFound PCA {c}": cf_pca[c], f"F04 CheXFound direct {c}": cf_dir[c]}
        for rn, rp in refs.items():
            ok = p["ok"] & np.isfinite(rp)  # paired on rows where both arms have a prediction
            con.append({"pipeline": p["name"], "reference": rn, "n": int(ok.sum()), "events": int(Y[ok].sum())})
            tasks.append((Y[ok], rp[ok], p["prob"][ok]))
    with mp.get_context("spawn").Pool(14) as pool:
        res = pool.map(_pe, tasks, chunksize=4)
    pd.DataFrame([{**a, **b} for a, b in zip(con, res)]).to_csv(
        os.path.join(FF, "results", "P4_5_contrasts.csv"), index=False)

    # key-secondary family (experiment.json): Holm-adjusted
    fam = [("F02 I1 vs F02 I0", f02["I0_full"], f02["I1_experts"], None)]
    for c in CONDS:
        fam.append((f"F06 vs F02 ({c})", f02[c], byname[f"F06|{c}|1se|raw"]["prob"], byname[f"F06|{c}|1se|raw"]["ok"]))
    for a in ["I0_full", "I1_experts"]:
        for b in ["I2_sam_bbox", "I3_sam_mask"]:
            fam.append((f"F02 {b} vs F02 {a}", f02[a], f02[b], None))
    rows = []
    for nm, ref, new, ok in fam:
        ok = (np.ones(N, bool) if ok is None else ok) & np.isfinite(ref) & np.isfinite(new)
        rows.append({"contrast": nm, "n": int(ok.sum()), "events": int(Y[ok].sum()),
                     **paired_ext(Y[ok], ref[ok], new[ok])})
    H = pd.DataFrame(rows)
    H["p_Holm"] = holm(H.p_DeLong.values)
    H.to_csv(os.path.join(FF, "results", "P4_5_key_secondary_holm.csv"), index=False)

    # ablation table (F07 vs F06, same condition and rows)
    ab = []
    for c in CONDS:
        full = byname[f"F06|{c}|1se|raw"]
        for v in ["F05", "F07_minus_moco", "F07_minus_chexfound"]:
            q = byname[f"{v}|{c}|1se|raw"]
            ok = full["ok"] & q["ok"] & np.isfinite(full["prob"]) & np.isfinite(q["prob"])
            ab.append({"cond": c, "removed": {"F05": "xrv6", "F07_minus_moco": "moco",
                                              "F07_minus_chexfound": "chexfound"}[v], "n": int(ok.sum()),
                       **paired_ext(Y[ok], full["prob"][ok], q["prob"][ok])})
    pd.DataFrame(ab).to_csv(os.path.join(FF, "results", "P4_5_ablation.csv"), index=False)

    # model diversity: Spearman correlation of OOF predictions (I0, I1)
    div = {}
    P4m = pd.read_csv(os.path.join(FF, "runs", "P4_4", "preds_test_moco.csv.gz"))
    P4g = pd.read_csv(os.path.join(FF, "runs", "P4_4", "preds_test_glori.csv.gz"))
    for c in ["I0_full", "I1_experts"]:
        S = {"B2": comps["B2 std-input ens30 dev-platt"]["prob"], "F02 XRV-6": f02[c],
             "F01 CXR-3": byname[f"F01_cxr3|{c}|1se|raw"]["prob"], "F04 MoCo PCA": P4m[f"moco|pca|{c}|1se|raw"].values,
             "F04 CheXFound PCA": cf_pca[c], "F04 CheXFound direct": cf_dir[c],
             "GLoRI PCA": P4g[f"glori|pca|{c}|1se|raw"].values, "F06": byname[f"F06|{c}|1se|raw"]["prob"],
             "F09": byname[f"F09|{c}|1se|raw"]["prob"]}
        D = pd.DataFrame(S)
        D = D[np.isfinite(D).all(1)]
        div[c] = D.corr(method="spearman").round(3).to_dict()
    json.dump(div, open(os.path.join(FF, "results", "P4_5_diversity.json"), "w"), indent=1)

    json.dump({"fit_seconds": round(t_fit, 1), "eval_seconds": round(time.time() - t_ev, 1), "pipelines": regs},
              open(os.path.join(FF, "results", "P4_5_fits.json"), "w"), indent=1)
    show = ["pipeline", "AUC", "AUC_lo", "AUC_hi", "AUC_within_AP", "ECE", "cal_slope", "E_O", "NA_leak_AUC",
            "view_leak_AUC_AP_vs_PA"]
    print(f"fit {t_fit:.0f}s, total {time.time() - t0:.0f}s")
    print(met[met.pipeline.str.contains(r"\|1se\|raw") | met.pipeline.str.startswith("B2")][show].round(3).to_string(index=False))
    print(H.round(4).to_string(index=False))


if __name__ == "__main__":
    if "--smoke" in sys.argv:  # engineering check: one set, one condition, no labels inspected beyond fitting
        B = load_blocks("I1_experts")
        for s in ["F06", "F06w"]:
            p, r = fit_set(B, s, "I1_experts", "1se")
            print(r["pipeline"], r["seconds_total"], r["n_excluded_nonfinite"], [x["chosen"] for x in r["folds"]])
        p, r = fit_stack(B, "F09", "I1_experts")
        print(r["pipeline"], r["seconds_total"], [x["stacker_weight_per_logit"] for x in r["folds"]])
        sys.exit()
    main(eval_only="--eval-only" in sys.argv)
