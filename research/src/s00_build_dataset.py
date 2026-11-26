"""
Step 00 — Rebuild the labelled dataset exactly as notebooks 00 + 01 of the
original repository do, then attach acquisition metadata (ViewPosition,
Modality, UID root) for confounder analysis, and create the outer/dev splits.

Outputs
  data/dataset_mortalidad.csv   (identical logic to notebook 00)
  data/dataset_experts.csv      (one row per image used: path, label, metadata,
                                 outer fold, dev flag)
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import DISCHARGE_DIR, SEG_DIR, SEG_FOLDERS, DATA, OUTER_SEED, DEV_FRAC

# ---------------------------------------------------------------- notebook 00
covid_path = os.path.join(DISCHARGE_DIR, "19_04_2021/COVID_DSL_01.CSV")
cdsl_path = os.path.join(DISCHARGE_DIR, "20_07_2020/CDSL_01.csv")
csv01_path = os.path.join(DISCHARGE_DIR, "24_04_2020/01.csv")

df_covid = pd.read_csv(covid_path, sep="|")
df_cdsl = pd.read_csv(cdsl_path, sep=";")
df_01 = pd.read_csv(csv01_path, encoding="latin1", sep=";")
for df in [df_covid, df_cdsl, df_01]:
    df.columns = df.columns.str.strip()

df_covid = df_covid.rename(columns={"IDCDSL": "PATIENT_ID", "F_INGRESO_ING": "FECHA_INGRESO",
                                    "F_ALTA_ING": "FECHA_ALTA", "MOTIVO_ALTA_ING": "MOTIVO_ALTA"})
ren = {"PATIENT ID": "PATIENT_ID", "F_INGRESO/ADMISSION_D_ING/INPAT": "FECHA_INGRESO",
       "F_ALTA/DISCHARGE_DATE_ING": "FECHA_ALTA", "MOTIVO_ALTA/DESTINY_DISCHARGE_ING": "MOTIVO_ALTA"}
df_cdsl = df_cdsl.rename(columns=ren)
df_01 = df_01.rename(columns=ren)


def parse_fecha(series):
    series = series.astype(str).str.strip()
    result = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    mask = result.isna()
    result[mask] = pd.to_datetime(series[mask], format="%d/%m/%Y", errors="coerce")
    return result


for df in [df_covid, df_cdsl, df_01]:
    df["FECHA_INGRESO"] = parse_fecha(df["FECHA_INGRESO"])
    df["FECHA_ALTA"] = parse_fecha(df["FECHA_ALTA"])
    df["dias_estancia"] = (df["FECHA_ALTA"] - df["FECHA_INGRESO"]).dt.days

df_covid["_prio"], df_cdsl["_prio"], df_01["_prio"] = 0, 1, 2
cols_keep = ["PATIENT_ID", "FECHA_INGRESO", "FECHA_ALTA", "dias_estancia", "MOTIVO_ALTA", "_prio"]
df_clinico = pd.concat([df_covid[cols_keep], df_cdsl[cols_keep], df_01[cols_keep]], ignore_index=True)
df_clinico = df_clinico.dropna(subset=["FECHA_INGRESO", "FECHA_ALTA"])

df_cxr = pd.read_csv(os.path.join(DISCHARGE_DIR, "cxr_discharge_info.csv"))
df_cxr.columns = df_cxr.columns.str.strip()
df_cxr["AdmissionDate"] = pd.to_datetime(df_cxr["AdmissionDate"], format="%Y-%m-%d", errors="coerce")
df_cxr = df_cxr.rename(columns={"PatientID": "PATIENT_ID", "AdmissionDate": "FECHA_INGRESO"})

merged = df_cxr[["PATIENT_ID", "FECHA_INGRESO", "Filename", "SOPInstanceUID", "StudyDate",
                 "DaysDifference", "DischargeReason", "Outcome"]].merge(
    df_clinico[["PATIENT_ID", "FECHA_INGRESO", "FECHA_ALTA", "dias_estancia", "MOTIVO_ALTA", "_prio"]],
    on="PATIENT_ID", how="left", suffixes=("_cxr", "_cli"))
merged["diff_dias"] = abs((merged["FECHA_INGRESO_cxr"] - merged["FECHA_INGRESO_cli"]).dt.days)
merged = merged.dropna(subset=["diff_dias"])
merged = merged.sort_values(["PATIENT_ID", "diff_dias", "_prio"])
df_final = merged.drop_duplicates(subset=["PATIENT_ID"], keep="first").copy()
n_before = len(df_final)
df_final = df_final[df_final["diff_dias"] <= 7].reset_index(drop=True)
print(f"Patients excluded (best match > 7 days): {n_before - len(df_final)}")
df_final = df_final.rename(columns={"FECHA_INGRESO_cxr": "FECHA_INGRESO"})
df_final = df_final.drop(columns=["FECHA_INGRESO_cli", "_prio"])
df_final["mortalidad_30d"] = 0
df_final.loc[(df_final["Outcome"] == 1) & (df_final["dias_estancia"] <= 30), "mortalidad_30d"] = 1
print(f"Images: {len(df_final)} | 30-day deaths: {df_final['mortalidad_30d'].sum()}")
df_final.to_csv(os.path.join(DATA, "dataset_mortalidad.csv"), index=False)

# ---------------------------------------------------------------- notebook 01
imgs = {k: {f for f in os.listdir(os.path.join(SEG_DIR, v)) if f.endswith(".jpg")}
        for k, v in SEG_FOLDERS.items()}
common_imgs = imgs["experts"] & imgs["sam_bbox"] & imgs["sam_mask"]
label = dict(zip(df_final["Filename"], df_final["mortalidad_30d"]))
final_imgs = [f for f in common_imgs if f in label]
print(f"Valid images (in all 3 segmentations and in CSV): {len(final_imgs)}")

# The original notebook 01 builds df_all from os.listdir() over class folders,
# i.e. class 0 files first then class 1, each in directory-listing order.
# StratifiedKFold(shuffle=True, random_state=42) assignment depends on row order,
# so the exact fold membership of the original run cannot be guaranteed to be
# reproduced (os.listdir order is filesystem dependent). We use a deterministic
# order (class, then filename) and document this in the decision log.
df = df_final[df_final["Filename"].isin(final_imgs)].copy()
df = df.sort_values(["mortalidad_30d", "Filename"]).reset_index(drop=True)
df["label"] = df["mortalidad_30d"].astype(int)
for k, v in SEG_FOLDERS.items():
    df[f"path_{k}"] = df["Filename"].map(lambda f, v=v: os.path.join(SEG_DIR, v, f))

# ---------------------------------------------------------------- metadata
idx = pd.read_csv(os.path.join(DISCHARGE_DIR, "dicom_cxr_index.csv"), skipinitialspace=True)
idx.columns = idx.columns.str.strip()
for c in idx.columns:
    if idx[c].dtype == object:
        idx[c] = idx[c].str.strip()
idx = idx.drop_duplicates("SOPInstanceUID")
df["SOPInstanceUID"] = df["SOPInstanceUID"].astype(str).str.strip()
df = df.merge(idx[["SOPInstanceUID", "ViewPosition", "Modality"]], on="SOPInstanceUID", how="left")
df["uid_root"] = df["SOPInstanceUID"].str.split(".").str[:4].str.join(".")

# ---------------------------------------------------------------- splits
skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=OUTER_SEED)
df["fold"] = -1
df["is_dev"] = False
for fold, (tr, te) in enumerate(skf.split(df, df["label"])):
    df.loc[te, "fold"] = fold
    # dev split carved out of the outer-train part (never touches the test fold)
    tr_idx, dev_idx = train_test_split(tr, test_size=DEV_FRAC, stratify=df.loc[tr, "label"],
                                       random_state=OUTER_SEED + fold)
    df[f"role_f{fold}"] = "test"
    df.loc[tr_idx, f"role_f{fold}"] = "train"
    df.loc[dev_idx, f"role_f{fold}"] = "dev"

df.to_csv(os.path.join(DATA, "dataset_experts.csv"), index=False)
print(df["label"].value_counts().to_dict())
print(pd.crosstab(df["ViewPosition"].fillna("NA"), df["label"]))
print(pd.crosstab(df["Modality"].fillna("NA"), df["label"]))
print(pd.crosstab(df["uid_root"], df["label"]))
for f in range(4):
    print(f"fold {f}:", df.groupby(f"role_f{f}")["label"].agg(["count", "sum"]).to_dict())
