"""
P4.0 — Phase 4 manifest and data/protocol audit (label-blind except for the endpoint audit and event counts).

Builds frozen_fusion/data/manifest.csv.gz (restricted, local only) from the historical
data/dataset_experts.csv without changing rows, folds or roles, adds the unsegmented image
(I0_full = all_cxr_rgb/<Filename>), and audits:
  1. identity: one row per patient and per image; opaque cxr_id / patient_key
  2. folds: each image is test exactly once; roles match the saved run splits (runs/*/fold_*/*/..._idx.npy)
  3. inputs: all four conditions exist; SHA-256 per file; geometry; how each export relates to the full image
     (pixel agreement inside the exported region), near-duplicate images (64-bit dHash)
  4. endpoint: coding, dates, transfers, deaths after day 30, image-based vs admission-based label
Aggregate results: frozen_fusion/results/P4_0_audit.json. Nothing here is published at patient level.
Usage: python src/manifest.py [--workers 8]
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(FF)
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import SRC_DATA, DATA, RUNS  # noqa: E402

FULL_DIR = os.path.join(SRC_DATA, "all_cxr_rgb")
COND = {"I0_full": "path_full", "I1_experts": "path_experts", "I2_sam_bbox": "path_sam_bbox",
        "I3_sam_mask": "path_sam_mask"}
EXPORTS = ["I1_experts", "I2_sam_bbox", "I3_sam_mask"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(gray, size=8):
    small = np.asarray(Image.fromarray(gray).resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def audit_row(args):
    """Per-image audit. Returns only numbers (no pixels)."""
    i, paths = args
    out = {"idx": i}
    full_img = Image.open(paths["I0_full"])
    out["full_mode"] = full_img.mode
    full_rgb = np.asarray(full_img.convert("RGB"))
    out["full_rgb_max_channel_diff"] = int(np.abs(full_rgb.astype(np.int16) - full_rgb[..., :1]).max())
    full = np.asarray(full_img.convert("L"))
    out["full_h"], out["full_w"] = full.shape
    out["full_mean"], out["full_std"] = float(full.mean()), float(full.std())
    out["full_zero_frac"] = float((full == 0).mean())
    out["full_dhash"] = f"{dhash(full):016x}"
    for c in EXPORTS:
        e = np.asarray(Image.open(paths[c]).convert("L"))
        out[f"{c}_same_size"] = e.shape == full.shape
        if e.shape != full.shape:
            out[f"{c}_h"], out[f"{c}_w"] = e.shape
            continue
        nz = e > 0
        out[f"{c}_nz_frac"] = float(nz.mean())
        if nz.any():
            d = np.abs(e[nz].astype(np.int16) - full[nz].astype(np.int16))
            out[f"{c}_mad_inside"] = float(d.mean())
            out[f"{c}_frac_diff_gt20"] = float((d > 20).mean())
            r, cc = np.where(nz.any(1))[0], np.where(nz.any(0))[0]
            out[f"{c}_bbox_frac"] = float((np.ptp(r) + 1) * (np.ptp(cc) + 1) / nz.size)
            # zero pixels of the export that are non-zero in the full image (removed background)
            out[f"{c}_removed_frac"] = float(((~nz) & (full > 0)).mean())
    return out


def main(workers=8):
    t0 = time.time()
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    src_sha = sha256(os.path.join(DATA, "dataset_experts.csv"))
    n = len(df)
    A = {"protocol_version": "P4.0-2026-11-27", "source_csv_sha256": src_sha, "n_rows": n,
         "n_events": int(df.label.sum())}

    # 1. identity ----------------------------------------------------------------
    A["unique_patients"] = int(df.PATIENT_ID.nunique())
    A["unique_sop_uids"] = int(df.SOPInstanceUID.nunique())
    A["unique_filenames"] = int(df.Filename.nunique())
    salt = "rascal-p4"  # fixed: patient_key is an opaque join key inside the restricted manifest
    m = pd.DataFrame({
        "cxr_id": [f"cxr_{i:04d}" for i in range(n)], "idx": np.arange(n),
        "patient_key": [hashlib.sha256((salt + str(p)).encode()).hexdigest()[:16] for p in df.PATIENT_ID],
        "label": df.label.astype(int), "fold": df.fold.astype(int),
        **{f"role_f{f}": df[f"role_f{f}"] for f in range(4)},
        "path_full": [os.path.join(FULL_DIR, f) for f in df.Filename],
        "path_experts": df.path_experts, "path_sam_bbox": df.path_sam_bbox, "path_sam_mask": df.path_sam_mask,
        "view": df.ViewPosition.fillna("NA"), "scanner": df.uid_root, "modality": df.Modality})
    st = np.nan_to_num(np.load(os.path.join(DATA, "image_intensity_stats.npy"))[:, 2])
    m["failed_seg_expert"] = st < 0.05

    # 2. folds ---------------------------------------------------------------------
    roles = np.stack([m[f"role_f{f}"].values for f in range(4)], 1)
    A["test_exactly_once"] = bool(((roles == "test").sum(1) == 1).all())
    A["test_role_matches_fold"] = bool(all((m[f"role_f{f}"] == "test").eq(m.fold == f).all() for f in range(4)))
    A["roles"] = {f"fold{f}": {r: {"n": int((m[f'role_f{f}'] == r).sum()),
                                   "events": int(m.label[m[f'role_f{f}'] == r].sum())}
                               for r in ["train", "dev", "test"]} for f in range(4)}
    split_checks = {}
    for seg in ["experts", "sam_bbox", "sam_mask"]:
        for f in range(4):
            base = os.path.join(RUNS, seg, f"fold_{f}")
            if not os.path.isdir(base):
                continue
            for run in sorted(os.listdir(base)):
                ok = True
                for r in ["train", "dev", "test"]:
                    p = os.path.join(base, run, f"{r}_idx.npy")
                    if os.path.exists(p):
                        ok &= set(np.load(p).tolist()) == set(np.where(m[f"role_f{f}"] == r)[0].tolist())
                split_checks[f"{seg}/fold_{f}/{run}"] = bool(ok)
    A["saved_run_splits_match"] = {"n_checked": len(split_checks), "all_match": all(split_checks.values()),
                                   "mismatches": [k for k, v in split_checks.items() if not v]}

    # 3. inputs --------------------------------------------------------------------
    for c, col in COND.items():
        A[f"exists_{c}"] = int(sum(os.path.exists(p) for p in m[col]))
    t1 = time.time()
    with Pool(workers) as pool:
        sha = pool.map(sha256, [p for col in COND.values() for p in m[col]], chunksize=16)
    for k, col in enumerate(COND.values()):
        m[f"sha256_{col[5:]}"] = sha[k * n:(k + 1) * n]
    A["sha256_seconds"] = round(time.time() - t1, 1)
    A["duplicate_file_hashes"] = {col[5:]: int(n - m[f"sha256_{col[5:]}"].nunique()) for col in COND.values()}

    t1 = time.time()
    jobs = [(i, {c: m.loc[i, col] for c, col in COND.items()}) for i in range(n)]
    with Pool(workers) as pool:
        rows = pool.map(audit_row, jobs, chunksize=8)
    A["image_audit_seconds"] = round(time.time() - t1, 1)
    au = pd.DataFrame(rows).set_index("idx").sort_index()
    m = m.join(au, on="idx")

    def q(s):
        s = pd.Series(s).dropna()
        return {k: round(float(v), 4) for k, v in zip(["min", "p01", "median", "p99", "max"],
                                                       s.quantile([0, .01, .5, .99, 1]).values)}
    A["full_image"] = {"modes": m.full_mode.value_counts().to_dict(),
                       "rgb_channels_identical": int((m.full_rgb_max_channel_diff == 0).sum()),
                       "rgb_max_channel_diff": q(m.full_rgb_max_channel_diff),
                       "size_hw_top": {f"{h}x{w}": int(k) for (h, w), k in
                                       m.groupby(["full_h", "full_w"]).size().nlargest(5).items()},
                       "n_distinct_sizes": int(m.groupby(["full_h", "full_w"]).ngroups),
                       "mean": q(m.full_mean), "zero_frac": q(m.full_zero_frac)}
    for c in EXPORTS:
        same = m[f"{c}_same_size"].astype(bool)
        A[c] = {"same_canvas_as_full": int(same.sum()), "nz_frac": q(m.loc[same, f"{c}_nz_frac"]),
                "mad_inside_vs_full": q(m.loc[same, f"{c}_mad_inside"]),
                "frac_pixels_diff_gt20": q(m.loc[same, f"{c}_frac_diff_gt20"]),
                "n_mad_gt5": int((m.loc[same, f"{c}_mad_inside"] > 5).sum()),
                "bbox_frac_of_canvas": q(m.loc[same, f"{c}_bbox_frac"]),
                "removed_frac": q(m.loc[same, f"{c}_removed_frac"])}
    # near duplicates among full images (Hamming distance of 64-bit dHash)
    hv = np.array([int(h, 16) for h in m.full_dhash], dtype=np.uint64)
    x = hv[:, None] ^ hv[None, :]
    ham = np.zeros(x.shape, dtype=np.int64)
    for b in range(64):
        ham += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    iu = np.triu_indices(n, 1)
    d = ham[iu]
    pairs = [(int(a), int(b), int(h)) for a, b, h in zip(iu[0], iu[1], d) if h <= 4]
    A["near_duplicates_dhash_le4"] = {"pairs": len(pairs),
                                      "cross_patient": sum(m.patient_key[a] != m.patient_key[b] for a, b, _ in pairs),
                                      "same_test_fold": sum(m.fold[a] == m.fold[b] for a, b, _ in pairs),
                                      "different_test_fold": sum(m.fold[a] != m.fold[b] for a, b, _ in pairs),
                                      "exact_dhash": int((d == 0).sum())}
    pd.DataFrame(pairs, columns=["idx_a", "idx_b", "hamming"]).to_csv(
        os.path.join(FF, "data", "near_duplicates.csv"), index=False)

    # 4. endpoint ------------------------------------------------------------------
    adm, alta, study = (pd.to_datetime(df[c]) for c in ["FECHA_INGRESO", "FECHA_ALTA", "StudyDate"])
    stay = (alta - adm).dt.days
    cxr_day = (study - adm).dt.days            # day of the index CXR relative to admission
    to_outcome = (alta - study).dt.days        # CXR -> discharge / death
    died = df.Outcome == 1
    img_label = (died & (to_outcome <= 30)).astype(int)
    A["endpoint"] = {
        "definition": "label = Outcome == 1 and dias_estancia <= 30 (admission-based)",
        "outcome_x_label": {f"outcome{o}_label{l}": int(((df.Outcome == o) & (df.label == l)).sum())
                            for o in (0, 1) for l in (0, 1)},
        "dias_estancia_equals_alta_minus_ingreso": int((stay == df.dias_estancia).sum()),
        "negative_stay": int((df.dias_estancia < 0).sum()), "stay_missing": int(df.dias_estancia.isna().sum()),
        "stay_days": q(df.dias_estancia),
        "cxr_day_from_admission": q(cxr_day), "cxr_before_admission": int((cxr_day < 0).sum()),
        "cxr_after_outcome_date": int((to_outcome < 0).sum()),
        "cxr_after_outcome_date_in_deaths": int(((to_outcome < 0) & died).sum()),
        "days_cxr_to_outcome_in_deaths": q(to_outcome[died]),
        "deaths_after_day30_labelled_0": int((died & (df.label == 0)).sum()),
        "image_based_label_events": int(img_label.sum()),
        "image_vs_admission_label_disagree": int((img_label != df.label).sum()),
        "discharge_reason_x_motivo": {f"{a} | {b}": int(k) for (a, b), k in
                                      df.groupby([df.DischargeReason.fillna("NA"),
                                                  df.MOTIVO_ALTA.fillna("NA")]).size().items()},
        "transfers_labelled_survivor": int((df.MOTIVO_ALTA.fillna("").str.startswith("Traslado") &
                                           (df.label == 0)).sum()),
        "admission_match_diff_days": q(df.diff_dias),
        "study_date_range": [str(study.min().date()), str(study.max().date())]}
    A["acquisition"] = {"view": m.view.value_counts().to_dict(),
                        "view_NA_events": int(m.label[m.view == "NA"].sum()),
                        "failed_expert_segmentations": int(m.failed_seg_expert.sum()),
                        "scanner_roots": int(m.scanner.nunique()), "modality": m.modality.value_counts().to_dict()}

    m.to_csv(os.path.join(FF, "data", "manifest.csv.gz"), index=False)
    A["manifest_sha256"] = sha256(os.path.join(FF, "data", "manifest.csv.gz"))
    A["total_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(FF, "results", "P4_0_audit.json"), "w") as f:
        json.dump(A, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(A, indent=1, default=str))


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8)
