"""
Age + image comparator (D42 design, approved 2026-12-02). A SEPARATE clinical comparator, not an image-only model:
age is a clinical input. Same folds, roles and dev split as every Phase 4 pipeline.

Per outer fold f:
  1. Image score on outer-train is cross-fitted (inner stratified 4-fold): the image model is tuned and fitted inside
     each cross-fit training part and scores the held-out part, so the head never sees in-sample image scores.
  2. The image model is refitted (tuned) on the whole outer-train and scores dev and test.
  3. Head: unweighted L2 logistic on [age, image logit] (standardised on outer-train), C by inner-CV log loss, 1-SE.
  4. Age-only reference: the same head with age alone (fold-wise, so its probabilities are calibrated OOF).
Image model spec (chosen after P4.5):  set:<P4.5 set>:<cond>   or   probe:<encoder>:<pca|direct>:<cond>
Outputs: results/P4_6_age_image_{metrics,contrasts,fits}.*, runs/P4_6/preds_test.csv.gz (restricted).
Usage: ../.venv/bin/python src/p4_6_age_image.py --image probe:chexfound:direct:I0_full
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

import evalkit as ek
import p4_5_fusion as fu
from p4_4_proxy_audit import covariates

FF, Y, N, ROLES, CTX = fu.FF, fu.Y, fu.N, fu.ROLES, fu.CTX


def image_spec(spec):
    kind, *rest = spec.split(":")
    if kind == "set":
        name, cond = rest
        blocks, weighted, _ = fu.SETS[name]
        probe = "pca"
    else:
        enc, probe, cond = rest
        blocks, weighted = [enc], False
    B = fu.load_blocks(cond)
    X, ok, sl = fu.assemble(B, blocks)
    return X, ok, sl, weighted, probe, cond


def fit_image(X, y, sl, weighted, probe, f, seed_offset=0):
    if probe == "direct":
        return fu.tune(X, y, sl, f, "1se", probe="direct", seed_offset=seed_offset)
    return fu.tune(X, y, sl, f, "1se", weighted, seed_offset=seed_offset)


def lg(p):
    return ek.logit(np.clip(p, 1e-6, 1 - 1e-6))


def main(spec):
    t0 = time.time()
    _, cv = covariates()
    age = cv.age.values.astype(np.float64)
    X, ok, sl, weighted, probe, cond = image_spec(spec)
    ok = ok & np.isfinite(age)
    out = {k: {"dv": {}, "te": {}} for k in ["image", "age", "age_image"]}
    reg = []
    for f in range(4):
        tf = time.time()
        tr, dv, te = (ROLES[f] == "train") & ok, (ROLES[f] == "dev") & ok, (ROLES[f] == "test") & ok
        itr = np.where(tr)[0]
        z = np.zeros(len(itr))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=2000 + f).split(itr, Y[itr]):
            h, _ = fit_image(X[itr[a]], Y[itr[a]], sl, weighted, probe, f, seed_offset=300)
            z[b] = lg(h.predict_proba(X[itr[b]])[:, 1])
        img, info = fit_image(X[tr], Y[tr], sl, weighted, probe, f)
        zd, zt = lg(img.predict_proba(X[dv])[:, 1]), lg(img.predict_proba(X[te])[:, 1])
        out["image"]["dv"][f], out["image"]["te"][f] = 1 / (1 + np.exp(-zd)), 1 / (1 + np.exp(-zt))
        A2 = {"z": [0, 1]}
        head, hinfo = fu.tune(np.column_stack([age[itr], z]), Y[itr], A2, f, "1se", seed_offset=400)
        ah, ainfo = fu.tune(age[itr][:, None], Y[itr], {"z": [0]}, f, "1se", seed_offset=400)
        out["age_image"]["dv"][f] = head.predict_proba(np.column_stack([age[dv], zd]))[:, 1]
        out["age_image"]["te"][f] = head.predict_proba(np.column_stack([age[te], zt]))[:, 1]
        out["age"]["dv"][f] = ah.predict_proba(age[dv][:, None])[:, 1]
        out["age"]["te"][f] = ah.predict_proba(age[te][:, None])[:, 1]
        s1 = head.named_steps["blocks"].transformers_[0][1].named_steps["s1"]
        coef = head.named_steps["lr"].coef_.ravel()
        reg.append({"fold": f, "image_choice": info["chosen"], "head_C": hinfo["chosen"][1],
                    "age_only_C": ainfo["chosen"][1],
                    "OR_per_SD_age": round(float(np.exp(coef[0])), 3),
                    "OR_per_SD_image_logit": round(float(np.exp(coef[1])), 3),
                    "age_SD_years": round(float(s1.scale_[0]), 2),
                    "crossfit_image_AUC_train": round(roc_auc_score(Y[itr], z), 4),
                    "seconds": round(time.time() - tf, 1)})
        print(reg[-1], flush=True)
    pipes = []
    for k, lab in [("image", f"image only [{spec}]"), ("age", "age only"), ("age_image", f"age + image [{spec}]")]:
        pipes += fu.finish(f"P4.6 {lab}", "P4.6 age+image comparator", out[k]["dv"], out[k]["te"], ok,
                           {"set": k, "cond": cond, "rule": "1se"})
    import p4_2_xrv
    comps = {p["name"]: p for p in p4_2_xrv.comparators()}
    b2 = comps["B2 std-input ens30 dev-platt"]
    met = pd.DataFrame([ek.evaluate(b2, CTX, subset=ok)] + [ek.evaluate(p, CTX, subset=ok) for p in pipes])
    met.to_csv(os.path.join(FF, "results", "P4_6_age_image_metrics.csv"), index=False)
    keep = ~ek.conflict_mask(N) & ok
    pd.DataFrame([ek.evaluate(p, CTX, subset=keep) for p in pipes if p["name"].endswith("|raw")] +
                 [ek.evaluate(b2, CTX, subset=keep)]).to_csv(
        os.path.join(FF, "results", "P4_6_age_image_metrics_excl_conflicts.csv"), index=False)
    raw = {p["set"]: p["prob"] for p in pipes if p["name"].endswith("|raw")}
    con = []
    for new, ref in [("age_image", "age"), ("age_image", "image"), ("age_image", "B2"), ("image", "B2"),
                     ("image", "age")]:
        rp = b2["prob"] if ref == "B2" else raw[ref]
        con.append({"new": new, "reference": ref, "n": int(ok.sum()), "events": int(Y[ok].sum()),
                    **fu.paired_ext(Y[ok], rp[ok], raw[new][ok])})
    pd.DataFrame(con).to_csv(os.path.join(FF, "results", "P4_6_age_image_contrasts.csv"), index=False)
    # age-stratified AUC (event-weighted across age bands), the audit's measure of value beyond age
    bands = pd.cut(cv.age, [0, 60, 70, 80, 200], right=False).values
    strat = {}
    for k, p in list(raw.items()) + [("B2", b2["prob"])]:
        num = den = 0.0
        for b in pd.unique(bands):
            m = (bands == b) & ok
            if 0 < Y[m].sum() < m.sum():
                num += roc_auc_score(Y[m], p[m]) * Y[m].sum(); den += Y[m].sum()
        strat[k] = round(num / den, 3)
    json.dump({"image_spec": spec, "n": int(ok.sum()), "events": int(Y[ok].sum()),
               "age_stratified_AUC_event_weighted": strat, "seconds_total": round(time.time() - t0, 1),
               "folds": reg}, open(os.path.join(FF, "results", "P4_6_age_image_fits.json"), "w"), indent=1)
    os.makedirs(os.path.join(FF, "runs", "P4_6"), exist_ok=True)
    pr = pd.DataFrame({"idx": fu.M.idx, "label": Y, "fold": fu.M.fold})
    for p in pipes:
        pr[p["name"]] = p["prob"]
    pr.to_csv(os.path.join(FF, "runs", "P4_6", "preds_test.csv.gz"), index=False)
    show = ["pipeline", "AUC", "AUC_lo", "AUC_hi", "AUC_within_AP", "ECE", "cal_slope", "E_O", "Brier"]
    print(met[met.pipeline.str.endswith("|raw") | met.pipeline.str.startswith("B2")][show].round(3).to_string(index=False))
    print(pd.DataFrame(con)[["new", "reference", "dAUC", "dAUC_lo", "dAUC_hi", "p_DeLong", "dBrier"]].round(4).to_string(index=False))
    print("age-stratified AUC:", strat, f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    a = sys.argv
    main(a[a.index("--image") + 1])
