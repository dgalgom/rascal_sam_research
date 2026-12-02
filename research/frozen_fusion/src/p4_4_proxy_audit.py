"""
P4.4 — Proxy audit of the image scores (approved 2026-11-30, D41). AUDIT ONLY: the clinical variables below are never
model inputs. Question: does the frozen-MoCo mortality score (full image) mainly encode age, sex or "already in ICU"
(visible devices), rather than lung findings?

Covariates come from the discharge files with the dataset builder's own matching rule (s00: same patient, closest
admission date, source priority COVID_DSL > CDSL > 01, match <= 7 days):
  age (EDAD), sex, ICU admission on or before the CXR date (icu_at_cxr), any ICU stay, mechanical ventilation,
  first emergency-room SpO2.
Scores (pooled OOF test predictions): MoCo PCA / direct probes on the full image, B2 (retrain ens30 dev-Platt),
P4.2 XRV-18 full image, B1 B_single s42, B4 metadata only.
Analyses: (1) association of each score with age (Spearman), sex and icu_at_cxr (AUC); (2) mortality AUC within age
bands and age-stratified (event-weighted) AUC; (3) logistic regression of mortality on age + sex + standardised
logit(score): adjusted OR per SD (Wald 95% CI); (4) AUC excluding patients in ICU at the CXR; (5) reference: AUC of
age alone. Outputs: results/P4_4_proxy_audit.json (aggregate; public copy suppresses cells with < 5 events).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(FF)
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import DISCHARGE_DIR, DATA  # noqa: E402


def parse_fecha(s):
    s = s.astype(str).str.strip()
    r = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    m = r.isna()
    r[m] = pd.to_datetime(s[m], format="%d/%m/%Y", errors="coerce")
    m = r.isna()
    r[m] = pd.to_datetime(s[m], errors="coerce", dayfirst=True)
    return r


def clinical():
    cov = pd.read_csv(os.path.join(DISCHARGE_DIR, "19_04_2021/COVID_DSL_01.CSV"), sep="|", low_memory=False)
    cds = pd.read_csv(os.path.join(DISCHARGE_DIR, "20_07_2020/CDSL_01.csv"), sep=";", low_memory=False)
    d01 = pd.read_csv(os.path.join(DISCHARGE_DIR, "24_04_2020/01.csv"), encoding="latin1", sep=";", low_memory=False)
    for d in (cov, cds, d01):
        d.columns = d.columns.str.strip().str.replace("﻿", "")
    cov = cov.rename(columns={"IDCDSL": "PATIENT_ID", "F_INGRESO_ING": "FI", "EDAD": "age", "SEX": "sex",
                              "F_UCI_IN": "icu_in", "UCI_DAYS": "icu_days", "RESPIRADOR": "mv",
                              "SAT_02_PRIMERA_URG": "spo2"})
    ren = {"PATIENT ID": "PATIENT_ID", "F_INGRESO/ADMISSION_D_ING/INPAT": "FI", "EDAD/AGE": "age", "SEXO/SEX": "sex",
           "F_ENTRADA_UC/ICU_DATE_IN": "icu_in", "UCI_DIAS/ICU_DAYS": "icu_days", "RESPIRADOR/MECH.VENT.": "mv",
           "SAT_02_PRIMERA/FIRST_URG/EMERG": "spo2"}
    cds, d01 = cds.rename(columns=ren), d01.rename(columns=ren)
    if "mv" not in d01:
        d01["mv"] = np.nan
    out = []
    for d, pr in ((cov, 0), (cds, 1), (d01, 2)):
        d = d[["PATIENT_ID", "FI", "age", "sex", "icu_in", "icu_days", "mv", "spo2"]].copy()
        d["FI"], d["icu_in"], d["_prio"] = parse_fecha(d["FI"]), parse_fecha(d["icu_in"]), pr
        out.append(d)
    return pd.concat(out, ignore_index=True).dropna(subset=["FI"])


def logit_fit(X, y, iters=100):
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ w)))
        H = (X * (mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(H, X.T @ (y - mu))
        w += step
        if np.abs(step).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return w, se


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def covariates():
    """Audit covariates in dataset_experts.csv row order (idx); same matching rule as the dataset builder (s00)."""
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    df["idx"] = np.arange(len(df))
    cl = clinical()
    df["FI0"] = pd.to_datetime(df.FECHA_INGRESO)
    mg = df[["idx", "PATIENT_ID", "FI0", "StudyDate"]].merge(cl, on="PATIENT_ID", how="left")
    mg["dd"] = (mg.FI0 - mg.FI).dt.days.abs()
    mg = mg[mg.dd <= 7].sort_values(["idx", "dd", "_prio"]).drop_duplicates("idx")
    cv = df[["idx"]].merge(mg, on="idx", how="left").set_index("idx").sort_index()
    cv["age"] = pd.to_numeric(cv.age, errors="coerce")
    sx = cv.sex.astype(str).str.strip().str.upper().str[0]
    cv["male"] = np.where(sx.isin(["M", "H", "1"]), 1.0, np.where(sx.isin(["F", "W", "0", "2"]), 0.0, np.nan))
    cv["icu_at_cxr"] = np.where(cv.icu_in.notna() & (cv.icu_in <= pd.to_datetime(cv.StudyDate)), 1.0,
                                np.where(cv.FI.notna(), 0.0, np.nan))
    cv["icu_any"] = np.where(cv.icu_in.notna() | (pd.to_numeric(cv.icu_days, errors="coerce") > 0), 1.0,
                             np.where(cv.FI.notna(), 0.0, np.nan))
    cv["spo2"] = pd.to_numeric(cv.spo2.astype(str).str.replace(",", "."), errors="coerce")
    cv.loc[(cv.spo2 < 40) | (cv.spo2 > 100), "spo2"] = np.nan
    return df, cv


def main():
    df, cv = covariates()
    y = df.label.values.astype(int)

    P2 = pd.read_csv(os.path.join(FF, "runs", "P4_2", "preds_test.csv.gz")).sort_values("idx")
    P4 = pd.read_csv(os.path.join(FF, "runs", "P4_4", "preds_test_moco.csv.gz")).sort_values("idx")
    S = {"MoCo PCA probe, full image": P4["moco|pca|I0_full|1se|raw"].values,
         "MoCo direct probe, full image": P4["moco|direct|I0_full|1se|raw"].values,
         "B2 retrain ens30 dev-Platt": P2["B2 std-input ens30 dev-platt"].values,
         "XRV-18 full image (P4.2)": P2["F01_xrv18_I0_full_raw"].values,
         "B1 B_single s42": P2["B1 B_single s42"].values,
         "B4 metadata only": P2["B4 metadata only"].values}
    A = {"coverage": {k: int(cv[k].notna().sum()) for k in ["age", "male", "icu_at_cxr", "icu_any", "spo2"]},
         "covariates": {"age_median_iqr": [float(x) for x in cv.age.quantile([.25, .5, .75])],
                        "male_frac": round(float(cv.male.mean()), 3), "icu_at_cxr_n": int(np.nansum(cv.icu_at_cxr)),
                        "icu_any_n": int(np.nansum(cv.icu_any))},
         "mortality_AUC_of_covariates": {}, "scores": {}}
    for k, sgn in [("age", 1), ("male", 1), ("icu_at_cxr", 1), ("icu_any", 1), ("spo2", -1)]:
        ok = cv[k].notna().values
        A["mortality_AUC_of_covariates"][k] = {"AUC": round(auc(y[ok], sgn * cv[k].values[ok]), 3), "n": int(ok.sum()),
                                               "events": int(y[ok].sum())}
    bands = pd.cut(cv.age, [0, 60, 70, 80, 200], right=False, labels=["<60", "60-69", "70-79", ">=80"])
    okc = cv[["age", "male"]].notna().all(1).values
    for name, s in S.items():
        z = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
        r = {"AUC_all": round(auc(y, s), 3)}
        ok = cv.age.notna().values
        r["spearman_age"] = round(float(stats.spearmanr(s[ok], cv.age.values[ok]).correlation), 3)
        for k in ["male", "icu_at_cxr", "spo2"]:
            o = cv[k].notna().values
            if k == "spo2":
                r["spearman_spo2"] = round(float(stats.spearmanr(s[o], cv.spo2.values[o]).correlation), 3)
            else:
                r[f"AUC_score_to_{k}"] = round(auc(cv[k].values[o].astype(int), s[o]), 3)
        bd = {}
        num = den = 0.0
        for b in bands.cat.categories:
            mk = (bands == b).values
            a = auc(y[mk], s[mk])
            bd[b] = {"AUC": round(a, 3) if not np.isnan(a) else None, "n": int(mk.sum()), "events": int(y[mk].sum())}
            if not np.isnan(a):
                num += a * y[mk].sum(); den += y[mk].sum()
        r["AUC_within_age_bands"] = bd
        r["AUC_age_stratified_event_weighted"] = round(num / den, 3)
        zs = (z - z[okc].mean()) / z[okc].std()
        agez = (cv.age.values - np.nanmean(cv.age.values)) / np.nanstd(cv.age.values)
        w, se = logit_fit(np.column_stack([agez[okc], cv.male.values[okc], zs[okc]]), y[okc])
        r["adjusted_OR_per_SD_score"] = [round(float(np.exp(w[3])), 3), round(float(np.exp(w[3] - 1.96 * se[3])), 3),
                                         round(float(np.exp(w[3] + 1.96 * se[3])), 3)]
        r["adjusted_OR_per_SD_age"] = round(float(np.exp(w[1])), 3)
        r["p_score_adjusted"] = float(2 * stats.norm.sf(abs(w[3] / se[3])))
        # incremental discrimination of the score over age + sex (in-sample linear predictor; descriptive)
        w0, _ = logit_fit(np.column_stack([agez[okc], cv.male.values[okc]]), y[okc])
        lp0 = np.column_stack([np.ones(okc.sum()), agez[okc], cv.male.values[okc]]) @ w0
        lp1 = np.column_stack([np.ones(okc.sum()), agez[okc], cv.male.values[okc], zs[okc]]) @ w
        r["AUC_age_sex"] = round(auc(y[okc], lp0), 3)
        r["AUC_age_sex_plus_score"] = round(auc(y[okc], lp1), 3)
        no_icu = (cv.icu_at_cxr == 0).values
        r["AUC_not_in_ICU_at_CXR"] = round(auc(y[no_icu], s[no_icu]), 3)
        r["n_not_in_ICU_at_CXR"] = int(no_icu.sum())
        A["scores"][name] = r
    json.dump(A, open(os.path.join(FF, "results", "P4_4_proxy_audit_RESTRICTED.json"), "w"), indent=1, default=str)
    print(json.dumps(A, indent=1, default=str))


if __name__ == "__main__":
    main()
