# Conclusions to date: weight-space programming of the RASCAL-SAM mortality model

Status at 2026-11-25: Phases 0, 1, 1b, 2 and 3 complete (decision log D1–D34). Every number below is **pooled out-of-fold**: the 4 outer test folds concatenated (1,112 frontal CXRs, 98 deaths within 30 days, 8.8%). Thresholds are chosen on each fold's dev split, never on test. *p* is a paired DeLong test against the seed-42 expert-segmentation baseline (B_single s42, AUC 0.618), unless stated otherwise. The full table for all 37 models is `results/all_models/all_models_metrics.csv`; methods are in `METHODS.md`.

## 1. Main results

| Model | AUC [95% CI] | *p* | AUC within AP views | Sens / Spec at dev threshold |
|---|---|---|---|---|
| B_single, seeds 42 / 123 / 7 (original recipe) | 0.618 / 0.636 / 0.603 | — | 0.583 (s42) | 0.57 / 0.60 (s42) |
| B_ensemble, 30 checkpoints, 3 seeds | 0.651 [0.594, 0.704] | 0.052 | — | 0.50 / 0.67 |
| Metadata only (view, scanner, modality; no pixels) | 0.629 [0.576, 0.684] | 0.75 | 0.569 | 0.64 / 0.47 |
| Best head/backbone edit: E2c uniform weight soup | 0.656 [0.600, 0.709] | 0.023 | — | 0.57 / 0.64 |
| E8b pretrained transition1 readout + fusion\* | 0.700 [0.649, 0.753] | 0.006 | 0.669 | 0.71 / 0.60 |
| **Retrain with standardised input, seeds 42 / 123 / 7** | **0.716 / 0.728 / 0.734** | all < 0.001 | 0.666 / 0.702 / 0.691 | 0.65–0.67 / 0.66–0.68 |
| **Retrain with standardised input, 30-checkpoint ensemble** | **0.739 [0.686, 0.791]** | < 0.0001 | 0.698 | 0.76 / 0.62 |

\* E8 is a ridge head fitted to the labels in closed form on frozen weights. It is not a pure weight edit.

Comparisons of the retrain ensemble: +0.088 over the original 30-checkpoint ensemble (*p* < 0.0001), +0.110 over metadata only (*p* = 0.0009), +0.039 over E8b (*p* = 0.088, not significant).

## 2. Conclusions

1. **The original model mostly reads acquisition, not disease.** A model that sees only view, scanner and modality (0.629) matches the image network (0.618). Erasing the view/scanner directions from the head drops the network to chance (0.47–0.51). The network computes one global axis: uniform darkening and loss of contrast in the lung box. Much of that axis comes from 155 view-unknown images that were exported without proper windowing (D16, D21, D24).

2. **Post-hoc weight edits do not fix this.** None of the head and backbone edits (E1–E3) improves discrimination reliably. The only nominally significant one, a uniform soup of epoch checkpoints (0.656), does no better than plain checkpoint averaging (0.650). The edits that make the network contrast-invariant (E6) or remove the box-geometry shortcut (E7_inv) cut shortcut leakage at unchanged AUC (0.60–0.61). They do not uncover a stronger disease signal. The pre-registered E7 selection rule failed (0.514, *p* = 0.002). The reading of localized-opacity channels (E4) found no usable set in any fold, so the amplification step (E5) was never run.

3. **Fixing the input at training time is what works.** Retraining with per-image standardisation of the lung box raises AUC from 0.62 to 0.72–0.73 in all three seeds, and to 0.74 for the 30-checkpoint ensemble. **The gain holds within AP images** (0.67–0.70 vs 0.58), so it is not a shortcut gain. The seeds also agree more closely than with the original recipe. The weight-space analogue of the same fix (E6) did not reproduce it. A frozen network cannot learn what the corrected input lets training learn.

4. **The useful signal in the pretrained network is shallow.** A readout of the pretrained `transition1` features (E8) reaches 0.70. It keeps most of that gain after contrast standardisation (E8b_inv 0.688, within-AP 0.655). It is statistically indistinguishable from the retrain (*p* = 0.47 for the seed-42 retrain), which suggests that the retrain recovers early-layer texture information that the original fine-tuning suppressed.

5. **The segmentation source does not matter for discrimination.** SAM bounding boxes (0.574) and SAM masks (0.587) are not significantly different from the expert segmentation (*p* = 0.19, 0.30). The view/scanner shortcut is equally strong with SAM inputs, so it is not an artefact of the expert masks. SAM segments correctly the 12 images where the expert export failed.

6. **Almost every network is miscalibrated by design.** Training with `pos_weight` = n_neg/n_pos makes every network predict about 5 times the observed risk (E/O = mean predicted / observed 4.8–5.8; O/E ≈ 0.2, ECE 0.34–0.42), including the retrain. Only models with a dev-fitted output map are calibrated (ECE ≤ 0.03): the analytic bias shift E1d (b' = b − log pos_weight), the Platt-scaled ensembles, E8 and the metadata model. AUC and the dev-threshold 2×2 tables are unaffected, but **risk values from the unscaled networks must not be read as probabilities.**

7. **Single-fold pilots misled us in both directions.** On fold 0, E6 looked like a gain and E8 like a shortcut. Pooled over 4 folds, E6 gives no gain and E8 keeps most of its signal (D28 → D31). Conclusions here rest only on 4-fold pooled results.

## 3. Open issues and limitations

* **One cohort (one hospital group), 98 events.** Confidence intervals are wide (±0.05 AUC), and there is no external validation.
* **The retrain still partly reads the unknown-view artefact.** Its scores separate view-unknown images from the rest with AUC 0.70–0.76, against 0.81–0.86 for the original network. A fix at the data source (re-export with proper windowing) has been requested from the data owners.
* **Calibration of the retrain** needs a dev-fitted map (Platt or the E1d bias shift) before clinical risk values are reported.
* **Some dev thresholds transfer poorly.** SAM-mask B_single and E1d catch only 27–30% of deaths on test.
* **The full per-image comparison package (METHODS §5b) is not yet built for the Phase 3 families, the extra seeds and the retrain.** Their pooled metrics, calibration and 2×2 tables are complete (`results/all_models/`).
* The original repository's reported AUC (0.649) used thresholds chosen on the test fold and 3 seeds × 10 checkpoints. It is quoted for context only (D3, D5).

## 4. Key figures

* `figures/all_models_calibration_summary.png`: AUC with 95% CI, calibration slope and intercept, ECE and Brier for all 37 models.
* `figures/all_models_calibration.png`: reliability curves per model group.
* `figures/all_models_confusion_matrices.png`: pooled 2×2 matrices at the dev-chosen thresholds.
* `figures/shortcut_vs_within_view_auc.png`, `figures/forest_delta_auc.png`: shortcut leakage and ΔAUC for the E1–E3 edits.
* `figures/e0_pc1_axis_fold*.png`: the global intensity axis the original network computes (averages of 60 images).
