# research/: weight-space programming of the RASCAL-SAM mortality model

This folder documents a study built on the RASCAL-SAM pipeline in the repository root (`core_pipeline.py`, notebooks 00–05). The study:
* reads the weights of the fine-tuned DenseNet121 that predicts 30-day mortality from a frontal chest X-ray;
* edits those weights directly in closed form ("weight-space programming"), without retraining;
* compares the edits with the original baselines, with SAM-based segmentations, and with a retrain that standardises the input.

The original pipeline in the repository root is unchanged. Everything here was added on top.

**Start with [`CONCLUSIONS.md`](CONCLUSIONS.md).** In short: the original model mostly reads acquisition artefacts (view, scanner, export windowing), and post-hoc weight edits do not fix that. Retraining with per-image standardisation of the lung box raises pooled AUC from 0.62 to 0.72–0.73 (3 seeds), and to 0.74 for a 30-checkpoint ensemble. The gain holds within a single view.

## Contents

| Path | What it holds |
|---|---|
| [`CONCLUSIONS.md`](CONCLUSIONS.md) | Main results table, conclusions, open issues |
| [`METHODS.md`](METHODS.md) | Protocol (4-fold CV with a dev split), every edit with its formula and footprint, evaluation, reproduction steps |
| [`DECISION_LOG.md`](DECISION_LOG.md) | Dated decisions D1–D51: why each choice was made, and interim and final results |
| `results/` | Numerical results for the expert segmentation (top level), `results/sam_bbox/`, `results/sam_mask/`, `results/phase3/` (E4–E8) and `results/all_models/` (one table for all 37 models: AUC with CI, DeLong, Brier, ECE, calibration slope/intercept, E/O and O/E, 2×2 counts) |
| `results/**/comparison/` | Comparison package per segmentation condition: `comparison_report.md`, pooled and per-fold metrics, 2×2 matrices, flips, error rates by stratum, weighted-ensemble weights |
| `figures/` | All figures. `all_models_*.png` compare every model; `figures/sam_bbox/` and `figures/sam_mask/` repeat the per-condition figures |
| `frozen_fusion/` | Phase 4 (in progress): frozen pretrained CXR models + calibrated logistic head. Protocol `configs/experiment.json`, step reports `reports/`, aggregate results and figures |
| `src/` | Code: `s00`–`s14` scripts in run order, `common.py` (paths and condition switch), `wsp_lib.py` and `p3_lib.py` (edit and evaluation helpers), and the shell scripts that queued the runs |

## Data handling

The CDSL cohort is under a data-use agreement, so this folder contains **aggregate results only**. The following files were produced by the code but are **not included**:
* the per-image prediction tables (`*preds*.csv.gz`, `predictions_oof_*`, `failed_predictions_core*`);
* the hard-case and failed-segmentation lists (`hard_cases.csv`, `failed_segmentations_manifest.csv`). They hold patient IDs and file names;
* the image montage of view groups (`figures/p3_view_groups_montage.png`), which shows individual radiographs;
* the image cache, the checkpoints (`runs/`) and the derived dataset (`data/`).

`METHODS.md` and `DECISION_LOG.md` refer to some of these files. They are kept locally with the source data.

## Reproduction

Requirements are those of the root `requirements.txt` (PyTorch, torchxrayvision, scikit-learn, pandas, matplotlib). Set two environment variables:

```bash
export RASCAL_SRC_DATA=/path/to/CDSL/data   # holds discharge_info_cdsl/ and Segmented_images/
export RASCAL_REPO=/path/to/this/repo        # optional; defaults to the parent of research/
cd research/src
python s00_build_dataset.py && python s01_cache_images.py experts
python s02_train_baseline.py 0 1 2 3         # ~1 h per fold on CPU
bash run_wsp_pipeline.sh 0 1 2 3             # s03–s08: reading, edits, report, comparison package
```

`METHODS.md` §6 gives the full order, including the SAM conditions (`SEG=sam_bbox` / `SEG=sam_mask`), Phase 3 (`s09`–`s13`) and the all-models figures (`s14`).
