"""
P4.7 M3 analysis: MedGemma 2 E4B (+ MedSigLIP) on the full image (D49; heads locked in configs/experiment.json ->
medgemma2.analysis.fusion_heads_locked_2026_12_09). Reuses p4_4_embed.fit (F04 probes) and p4_5_fusion (fit_set,
fit_stack, paired_ext) unchanged, so folds, tuning rules and statistics match P4.4/P4.5.
Run with the project venv: ../.venv/bin/python src/p4_7_medgemma.py
Outputs: results/P4_7_{metrics,metrics_excl_conflicts,contrasts,zero_shot,questions,fits}.*, runs/P4_7/preds_test.csv.gz
"""
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402
import p4_4_embed as pe  # noqa: E402
import p4_5_fusion as pf  # noqa: E402

FF = ek.FF
COND = "I0_full"
M, CTX = pf.M, pf.CTX
Y, N = pf.Y, pf.N
EMBS = ["img_mean_mid", "img_mean_last", "final_mid", "final_last"]
MG_HEAD = "img_mean_mid"  # locked 2026-12-09
DRY = os.environ.get("P47_DRY")  # engineering test on random features: separate output names, nothing reported
NP = 2 if DRY else 6
TAG = "P4_7_DRY" if DRY else "P4_7"
if DRY:  # one-point grids, also inside spawned workers (module level)
    pe.KS[:], pe.CS[:], pe.CS_DIRECT[:] = [4], [0.01], [0.01]
sig = lambda a: 1 / (1 + np.exp(-a))


def load_mg():
    if DRY:
        r = np.random.RandomState(0)
        z = {"idx": M.idx.values, "questions": np.array(["brixia_UR", "brixia_MR", "brixia_LR", "brixia_UL", "brixia_ML",
             "brixia_LL", "consolidation", "ggo", "effusion", "edema", "cardiomegaly", "devices", "severe", "zs_death30"]),
             "scores": r.randn(N, 14), **{e: r.randn(N, 64) for e in EMBS}}
        return z, list(z["questions"])
    z = np.load(os.path.join(FF, "cache", f"medgemma2_P0_{COND}.npz"))
    assert (z["idx"] == M.idx.values).all()
    return z, list(z["questions"])


def probe_job(a):
    X, name, rule = a
    ok = np.isfinite(X).all(1)
    p, r = pe.fit(np.where(ok[:, None], X, 0.0), name, rule, ok)
    return list(p.values()), r


def main():
    t0 = time.time()
    z, Q = load_mg()
    S = z["scores"].astype(np.float64)
    brixia_sum = sig(S[:, [Q.index(q) for q in Q if q.startswith("brixia_")]]).sum(1)
    severe_p = sig(S[:, Q.index("severe")])

    # --- zero-shot / single-question AUCs (no fitting; descriptive)
    zs = []
    for nm, s in [("zs_death30 (zero-shot)", S[:, Q.index("zs_death30")]), ("severe", S[:, Q.index("severe")]),
                  ("brixia_sum", brixia_sum)] + [(q, S[:, Q.index(q)]) for q in Q if q not in ("zs_death30", "severe")]:
        a, lo, hi = roc_auc_score(Y, s), *ek.auc_ci(Y, s)
        zs.append({"score": nm, "AUC": a, "AUC_lo": lo, "AUC_hi": hi, "rho_age": np.nan})
    pd.DataFrame(zs).to_csv(os.path.join(FF, "results", f"{TAG}_zero_shot.csv"), index=False)

    # --- probes: 4 embeddings x (pca, direct) x (1se, best); questions: direct x (1se, best)
    jobs = [(z[e].astype(np.float64), f"mg_{e}|{pr}|{COND}", rule) for e in (EMBS[:1] if DRY else EMBS) for pr in ["pca", "direct"]
            for rule in ["1se", "best"]]
    jobs += [(S, f"mg_questions|direct|{COND}", rule) for rule in ["1se", "best"]]
    with get_context("spawn").Pool(NP) as pool:
        res = pool.map(probe_job, jobs)
    pipes = [p for r in res for p in r[0]]
    regs = [r[1] for r in res]
    print("probes done", round(time.time() - t0), "s", flush=True)

    # --- fusion sensitivities (p4_5_fusion machinery)
    B = pf.load_blocks(COND)
    B["brixia2"] = np.column_stack([brixia_sum, severe_p])
    B["mg"] = z[MG_HEAD].astype(np.float64)
    B["medsiglip"] = np.load(os.path.join(FF, "cache", f"medsiglip_P0_{COND}.npz"))["emb"].astype(np.float64)
    pf.EMB.update({"mg", "medsiglip"})
    pf.SETS["S_F02_brixia"] = (["xrv6", "brixia2"], False, True)
    base = ["xrv6", "moco", "chexfound"]
    pf.STACKS.update({"S_F09_medgemma": (base + ["mg"], "direct", True),
                      "S_F09_medsiglip": (base + ["medsiglip"], "direct", True),
                      "S_F09_both": (base + ["mg", "medsiglip"], "direct", True)})
    for rule in ["1se", "best"]:
        p, r = pf.fit_set(B, "S_F02_brixia", COND, rule)
        pipes += p; regs.append(r)
    for s in ["S_F09_medgemma", "S_F09_medsiglip", "S_F09_both"]:
        p, r = pf.fit_stack(B, s, COND)
        pipes += p; regs.append(r)
        print(s, r["seconds_total"], "s", [x["stacker_weight_per_logit"] for x in r["folds"]], flush=True)
    for p in pipes:
        if "group" in p and "GLoRI" in str(p["group"]):
            p["group"] = "P4.7 sensitivity (MedGemma/MedSigLIP)"
    os.makedirs(os.path.join(FF, "runs", TAG), exist_ok=True)
    pr = pd.DataFrame({"idx": M.idx, "label": Y, "fold": M.fold})
    for p in pipes:
        pr[p["name"]] = p["prob"]
    pr.to_csv(os.path.join(FF, "runs", TAG, "preds_test.csv.gz"), index=False)  # restricted (patient-level)
    json.dump({"pipelines": regs}, open(os.path.join(FF, "results", f"{TAG}_fits.json"), "w"), indent=1, default=str)
    print("fits done", round(time.time() - t0), "s", flush=True)

    # --- evaluation
    import p4_2_xrv
    comps = {p["name"]: p for p in p4_2_xrv.comparators()}
    b2 = comps["B2 std-input ens30 dev-platt"]
    keep = ~ek.conflict_mask(N)
    with get_context("spawn").Pool(2 if DRY else 12) as pool:
        met = pool.map(pf._ev, [(b2, None)] + [(p, p["ok"]) for p in pipes])
        raw = [p for p in pipes if p["name"].endswith("|raw")]
        exc = pool.map(pf._ev, [(b2, keep)] + [(p, keep & p["ok"]) for p in raw])
        P4 = pd.read_csv(os.path.join(FF, "runs", "P4_4", "preds_test_chexfound_chexfound_patch.csv.gz"))
        P5 = pd.read_csv(os.path.join(FF, "runs", "P4_5", "preds_test.csv.gz"))
        P2 = pd.read_csv(os.path.join(FF, "runs", "P4_2", "preds_test.csv.gz"))
        f09 = [c for c in P5.columns if c.startswith("F09_direct|I0_full|1se") and c.endswith("|raw")][0]
        refs = {"B2 std-input ens30 dev-platt": b2["prob"],
                "CheXFound direct I0": P4["chexfound|direct|I0_full|1se|raw"].values,
                "F09_direct I0": P5[f09].values}
        jobs, meta = [], []
        for p in raw:
            for rn, rp in refs.items():
                ok = p["ok"] & np.isfinite(rp) & np.isfinite(p["prob"])
                jobs.append((Y[ok], rp[ok], p["prob"][ok])); meta.append({"pipeline": p["name"], "reference": rn,
                                                                          "n": int(ok.sum())})
            if p["name"].startswith("S_F02_brixia"):
                rp = P2[f"F02fb_xrv6_{COND}_raw"].values
                ok = p["ok"] & np.isfinite(rp)
                jobs.append((Y[ok], rp[ok], p["prob"][ok])); meta.append({"pipeline": p["name"],
                                                                          "reference": "F02 (XRV-6)", "n": int(ok.sum())})
        con = pool.map(pf._pe, jobs)
    pd.DataFrame(met).to_csv(os.path.join(FF, "results", f"{TAG}_metrics.csv"), index=False)
    pd.DataFrame(exc).to_csv(os.path.join(FF, "results", f"{TAG}_metrics_excl_conflicts.csv"), index=False)
    pd.DataFrame([{**m, **c} for m, c in zip(meta, con)]).to_csv(os.path.join(FF, "results", f"{TAG}_contrasts.csv"),
                                                               index=False)
    # proxy check: correlation of raw OOF scores with age (aggregate only)
    from p4_4_proxy_audit import covariates
    _, cv = covariates()
    age = cv.age.values
    rho = []
    for p in raw:
        ok = p["ok"] & np.isfinite(age)
        rho.append({"pipeline": p["name"], "rho_age": float(spearmanr(p["prob"][ok], age[ok])[0])})
    pd.DataFrame(rho).to_csv(os.path.join(FF, "results", f"{TAG}_age_rho.csv"), index=False)
    show = ["pipeline", "AUC", "AUC_lo", "AUC_hi", "AUC_within_AP", "ECE", "cal_slope", "NA_leak_AUC",
            "view_leak_AUC_AP_vs_PA"]
    m = pd.DataFrame(met)
    print(m[m.pipeline.str.endswith("|raw") | m.pipeline.str.startswith("B2")][show].round(3).to_string(index=False))
    print(pd.DataFrame(zs)[["score", "AUC", "AUC_lo", "AUC_hi"]].round(3).to_string(index=False))
    print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
