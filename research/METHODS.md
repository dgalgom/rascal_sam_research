# Methods — Weight-space programming (WSP) of the RASCAL-SAM mortality model

Written for: the RASCAL-SAM research team (clinicians and data scientists familiar with the original pipeline).

## 1. What we mean by weight-space programming

Takehi, Teoh, Zhang & Khattab (MIT CSAIL, *Sparks of Weight-Space Programming*, Nov 2026) show that a frontier LLM can **read** the raw weights of a neural network, infer what it computes, and then **write or edit** weights directly, with no gradient descent. The LLM may use a small budget of forward passes to check its edits. The best-known example is a "looping" direction in Qwen3.5-0.8B: it was found by reading weights and subtracted from 64 output columns of two MLPs. That edit touched 0.016% of the weights and lifted MATH-500 from 7.9 to 48.1. The post presents WSP as a capability and a concept, not as a fixed algorithm.

In this study the LLM is Claude. It reads the fine-tuned DenseNet121, forms hypotheses, and writes closed-form edits into its weights. Every edit:
* is written analytically (no optimiser, no back-propagation);
* is chosen using only the **dev** split, with the forward-pass budget recorded;
* is reported with its footprint: which tensors, how many scalars, and relative ΔW.

## 2. Model, data and protocol

| Item | Value |
|---|---|
| Cohort | CDSL (HM Hospitales); 1,112 frontal CXRs, one per patient; 98 deaths within 30 days (8.8%) |
| Input | expert lung segmentation (bounding box), grayscale, 320×320, pixels normalised to [-1,1] |
| Model | `DenseNetCXR` from `rascal_sam/core_pipeline.py`: torchxrayvision DenseNet121 (MIMIC-CXR) features, then GAP, dropout 0.1, Linear(1024→1) |
| Fine-tuning | Adam 1e-4, batch 8, 10 epochs, BCE with `pos_weight`=n_neg/n_pos, log-odds bias init, flip and ±10° rotation |
| Outer CV | StratifiedKFold(4, shuffle, seed 42), the same rule as the original |
| Inner split | 20% stratified **dev** split of each outer-train fold (167 images, 15 deaths), used for checkpoint choice, threshold choice and every WSP choice |
| Checkpoint to edit | best dev BalAcc at 0.5 (the original criterion), ties broken by dev AUC |
| Baselines | **B_single**: that checkpoint. **B_ensemble10**: mean probability of the 10 epoch checkpoints, the original recipe with 1 seed instead of 3 |
| Threshold | max balanced accuracy over 200 grid points on **dev** (`find_threshold_clinical`) |

## 3. Reading the network (E0)

`s04_read_weights.py`, for the selected checkpoint of each fold:
* **R1 Where fine-tuning wrote:** relative Frobenius drift ‖W_ft − W_pre‖/‖W_pre‖ per tensor and per block.
* **R2 Input interface:** `norm0` running statistics against the pretrained ones. This led to D8 and D14 in the decision log.
* **R3 Head anatomy:** ‖w‖, bias, sign balance, and how many channels carry 50% or 90% of the logit variance. Importance is |w_j|·std(f_j), the column-norm statistic of Nusrat & Nusrat (2026).
* **R4 Concept alignment:** cosine between the mortality head w and each of the 11 named MIMIC-CXR pathology heads, and the fraction of ‖w‖² inside their span. Under randomness that fraction would be 11/1024 ≈ 0.011.
* **R5 Shortcut alignment:** covariance directions c_z = Cov(f, z) for acquisition dummies (AP/PA/unknown view; scanner UID roots with ≥50 train images), cos(w, c_z), and how well the logit separates AP from PA (view-leak AUC).

## 4. Edits

Notation: f ∈ ℝ¹⁰²⁴ are pooled `norm5` features, logit = w·f + b, θ are all backbone weights, and τ = θ_ft − θ_pre is the task vector.

| ID | Edit | Formula | Footprint | Chosen on dev |
|---|---|---|---|---|
| E1a | Erase acquisition shortcut directions | w' = (I − C C⁺) w, C = [c_z] estimated on train; b' keeps the mean train logit | 1,025 params, rank ≤ m | none (deterministic) |
| E1b | Sparse head: rewrite the head as a short program | keep the top-k channels by \|w_j\|·std(f_j), zero the rest | 1,025 − k params set to 0 | k = smallest within 0.01 dev AUC of the best |
| E1c | Clinical concept prior | w' = w + λ·s·Σ_k a_k W^path_k, with a_k fixed a priori and s matching logit std | 1,025 params | λ ∈ {0, .25, .5, 1, 2} |
| E1d | Analytic prior-shift calibration | b' = b − log(pos_weight) | 1 param | none |
| E2a | WiSE-FT interpolation / extrapolation | θ(α) = θ_pre + α·τ (stem and head kept fine-tuned), ± BN recalibration | ~6.95 M params | α ∈ {0.5, .75, 1, 1.25, 1.5} × recal |
| E2b | Block-wise reversion (lesion study) | θ_G ← θ_pre for block group G, then compose the harmless reversions | one block | groups with dev AUC ≥ reference |
| E2c | Weight soups of epoch checkpoints | uniform mean of epochs 2–10; greedy soup in dev-AUC order | all params | greedy on dev |
| E2d | Data-free repair of the broken epoch-1 checkpoint | r_true = (r_N − 0.9^N r_pre)/(1 − 0.9^N) on `norm0` running stats | 128 BN buffers, 0 params | none |
| E3a | Data-free programmed classifier | pretrained MIMIC-CXR net (canonical 224 px) plus hand-written head score = Σ_k a_k z(logit_k) | no labels used | none |
| E3b | Parallel-path fusion | z(fine-tuned logit) + γ·z(E3a score) | adds a second, frozen path | γ ∈ {0, .25, .5, 1} |

BN recalibration means re-estimating BatchNorm running statistics with forward passes on the train split (cumulative average, no parameter update). It is the standard companion of weight interpolation, because averaged weights change activation statistics.

## 4b. Phase 3 (run on all 4 folds; results in D31–D34): below the pooled features, localized-opacity channels, contrast invariance

**Why.** E0–E3 showed that the fine-tuned network computes one global axis (PC1, D16): uniform darkening and loss of contrast of the lung box. No edit on the pooled features recovers a signal that does not depend on that axis (E1a, E1e collapse). Phase 3 reads **inside** the network for localized features, and edits the input interface so the global axis cannot be computed at all.

**What the preliminary checks found (P3-0, D24); these checks shape the design:**
* The view-unknown images (155, mortality 14.8%) come from two scanners and look like exports **without proper windowing**: lung-box mean intensity 78 against 166, contrast halved, not inverted (`figures/p3_view_groups_montage.png`). The "darkening" end of PC1 is mostly this export artefact.
* Lung-box contrast still has some signal within strata (AUC 0.53–0.57 within view, 0.54–0.70 within scanner), so not all of it is artefact. The direction of mean brightness flips between scanners (AUC 0.35 → 0.73).
* **Box geometry** is a third non-pixel signal: images whose two lung boxes overlap (73; `data/segmentation_geometry.csv`) have 19.2% mortality against 7.9%. Only 11 images have a single lung.

### E4 — Reading below the pooled features (no edits; label-free unless stated)
Read at four depths of the selected checkpoint: `transition1` (128 ch, 40×40 at 320 px), `transition2` (256 ch, 20×20), `transition3` (512 ch, 10×10) and `norm5` (1024 ch, 10×10). Channel statistics are computed on train images; maps are summarised, not stored.

| ID | Reading | Measure per channel |
|---|---|---|
| R7 | Global-intensity tracking | correlation of the channel's masked mean activation with lung-box mean / std, and with an NA-view indicator |
| R8 | Spatial concentration | share of activation mass in the top 10% of lung-box positions; normalised spatial entropy (inside the lung mask only) |
| R9 | Controlled stimuli | insert a synthetic localized opacity (smooth Gaussian blob, +15–30 grey levels, σ ≈ 12–20 px, random position inside the box) **vs** global changes of cohort-typical size (brightness −30, contrast ×0.7, gamma 1.4). Selectivity SI = local Δ at the blob / (local Δ + global Δ), both measured as mean |Δactivation| per lung position |
| R10 | Concept co-localization | spatial correlation of the channel map with class-activation maps (CAMs) of the pretrained MIMIC-CXR heads Lung Opacity, Consolidation, Edema, Pneumonia and Effusion (unmodified pretrained network, interface fix D8) |
| R11 | Box-geometry channels | response at box edges and in the background (zero region) vs inside the box; correlation with box overlap and aspect ratio |
| R12 | Depth probes (closed-form ridge, diagnostic only) | per depth: how well the features decode mortality, and how well they decode it after residualising on lung-box mean / std, view, scanner and box geometry. Fitted on train, read on dev |

Every channel is labelled **global-intensity**, **box-geometry**, **localized** or **other**. R1 drift (fine-tuned vs pretrained) is reported for each category, to answer whether fine-tuning suppressed localized channels that the pretrained net had.
**Candidate set S (pre-registered, label-free):** channels in the top decile of SI (R9), with |correlation with lung-box mean and std| < 0.2 (R7) and positive co-localization with the opacity CAMs (R10). The **only label-based check** is one test on dev: the AUC of the aggregate z-scored activation of S. Channels are not tested one by one.
**Go / no-go for E5:** E5 runs only if |S| ≥ 10 and the dev aggregate AUC > 0.55 (both overall and within AP). Otherwise E4 is reported as a negative finding, and S is searched again in the **pretrained** network (E5 then edits pretrained channels into the fine-tuned path, as in E3b).

### E5 — Amplifying localized channels (conditional on E4)
| ID | Edit | Formula / mechanism | Footprint | Chosen on dev |
|---|---|---|---|---|
| E5a | Head re-weighting toward S | w' = (1−λ)·w + λ·s·u_S, where u_S is the unit vector over S with signs from the stimulus direction (more opacity → more risk), not from labels; s matches the logit std | ≤ 1,024 head weights | λ ∈ {0, .25, .5, 1} |
| E5b | In-backbone amplification | multiply the output filters of the dense-layer convolutions that produce S by α. Downstream BatchNorm running statistics are **not** recalibrated, so the gain propagates | 32·9·C_in weights per amplified layer slice | α ∈ {1, 1.5, 2, 3} |
| E5c | Localized pooling | for the channels in S, replace global average pooling with mean pooling over the top 10% of lung-mask positions (focal evidence is not diluted by area). Head weights are rescaled to keep the logit std. Parameter-free graph edit | 0 parameters | on / off |
| E5d | E5a/E5c on top of E6 | localized evidence plus contrast invariance | sum of the above | best of each, on dev |

### E6 — Contrast-invariant input interface
Notation: x is the pixel in [-1,1], M the lung mask (non-zero pixels), h = conv0(x), μ/σ statistics inside M.

| ID | Edit | Mechanism | Invariant to | Footprint |
|---|---|---|---|---|
| E6a | Masked per-image input standardisation (reference) | inside M: x ← (x − μ_M(x))/σ_M(x) · S + m, where S and m are train-population averages (label-free). The background is unchanged. A parameter-free layer prepended to the network | global affine intensity changes (brightness and contrast) inside the box | 0 parameters |
| E6b | exact per-channel standardisation at `norm0`'s input | split conv0's output into h = P + B, with P = conv0(x·M) and B = conv0(M−1) (mask only). Per channel, P̃ = (P − μ/s_k·conv0(M))/σ, with μ, σ over interior positions and s_k the filter's DC gain. Then h' = S_k·P̃ + (M_k/s_k)·conv0(M) + B, followed by `norm0` as stored. This is the BatchNorm route (D25) | as E6a, exactly, edges included | 0 parameters; 2 extra mask-only convolutions |
| E6c | Zero-DC `conv0` filters | W_k ← W_k − mean(W_k); `norm0.running_mean` is corrected analytically for the removed DC term (data-free) | additive brightness only | 64×49 weights |
| E6± | each with or without label-free BN recalibration on train | absorbs the distribution shift downstream | — | BN buffers |

**Invariance check (counted forward passes, 48 dev images):** the median |Δlogit| / SD(logit) under synthetic global changes: contrast ×0.5–1.5, brightness ±30, gamma 0.7–1.4, and a simulated "missing window" that maps a normal image into the NA-view intensity range. Reported before and after each edit. **Gate:** the median over the affine and missing-window changes must be ≤ 0.10; gamma is reported but not gated. **E6 selection (dev):** the highest dev AUC among variants that pass the gate; if none pass, the most invariant variant.
**Optional non-WSP comparator:** retrain seed 42 with E6a preprocessing (≈ 7 h). It shows whether the weight-space edit approximates what training with the fix would give.

### E7 — Neutralising the box-geometry shortcut (added after the fold-0 pilot, D26–D27)
Box overlap and shape predict mortality (D24c), and every network so far reads them (overlap-leak AUC ≈ 0.88). E7 removes the two routes by which geometry reaches the score: the black background with its sharp box edges, and pooling over background positions.

| ID | Edit | Mechanism | Footprint |
|---|---|---|---|
| E7a | Mask-only pooling | norm5 average over lung-mask positions only, mapped per channel to the GAP scale using train statistics (label-free); head unchanged | 0 parameters |
| E7b | Background fill | the background and a 2-px box border strip (the dark outline in the expert exports) are replaced by a smooth extrapolation of the box (normalised convolution, σ = 24 px); ± label-free BN recalibration | 0 parameters |
| E7ab | both | E7a + E7b, with BN recalibration | 0 parameters |

Each edit is applied on B_single and on top of contrast invariance. E7a is applied on the fold's dev-selected E6 variant. E7b and E7ab are applied on E6a, because standardising the input and then filling stays exactly contrast-invariant, while E6b's exact decomposition assumes a black background. All variants keep the mean train logit.
**Gate (label-free, pre-registered):** overlap-leak AUC on 300 train images must be ≥ 0.05 below B_single's. **Selection:** the highest dev AUC among passing variants; if none passes, there is no E7. **`E7_inv`** (added after the fold-0 pilot, D29) applies the same rule only to variants stacked on E6, so that removing geometry cannot bring the intensity shortcut back. Both selections are reported. **Descriptive:** geometry sensitivity, i.e. the median |Δlogit|/SD when 8 or 16 px are eroded from the box borders (48 dev images); correlation with box area and aspect ratio.

### E8 — Following the pretrained transition1 signal (D26–D27)
On fold 0 a ridge readout of the **pretrained** network's transition1 features predicted mortality better than the fine-tuned network (test 0.717 vs 0.606). E8 tests whether that signal survives contrast standardisation and background fill, and whether it adds to the contrast-invariant network.
* **Features:** per transition1 channel (128 channels, 40×40), the mean, SD and top-10% mean over lung-mask positions (384 features).
* **Readout:** closed-form ridge fitted on train, with λ chosen on dev, then 2-parameter Platt scaling on dev. This is a **label-fitted head written in closed form on frozen weights** (no optimiser). It is reported as such, not as a pure weight edit.
* **Variants:** `E8a_pre_t1_raw_mean` (replicates the diagnostic), `E8a_pre_t1_raw`, `E8a_pre_t1_std` (E6a input), `E8a_pre_t1_std_fill` (E6a + E7b), and `E8a_ft_t1_std` (fine-tuned transition1, as a comparator). The E8a selected on dev, among the four non-replicate variants, feeds **E8b**: z(E6-selected logit) + γ·z(E8a), with γ ∈ {0.25, 0.5, 1} chosen on dev.
* **Interpretation:** the share of readout weight falling on each E4 channel category (global-intensity / box-geometry / localized / other).

### Phase 3 evaluation
* The comparison package (§5b) applies to every E4–E6 variant; `s08_compare.py` gains a registry so that new families are included automatically.
* **Primary criteria (pre-registered):** AUC within AP and mean AUC within scanner versus B_single, together with lower shortcut leakage. Leakage is measured as: view-leak AUC; NA-leak AUC (score → view unknown); correlation of the score with lung-box mean and std; correlation with box overlap. **A drop in pooled AUC is acceptable**, because pooled AUC partly rewards the shortcut (D21); it is reported but is not the success criterion.
* Edits are made on the seed-42 checkpoint. Variants that pass are replicated on seeds 123 and 7 (D23).
* Compute (CPU): E4 ≈ 30 min per fold (≈ 4k stimulus forwards), E5 ≈ 15 min per fold, E6 ≈ 20 min per fold, so ≈ 4–5 h in total. This runs after the Phase 1b training, so the two jobs don't compete for memory bandwidth (D2).

## 5. Evaluation

* **Per fold:** test AUC, AUPRC, Brier, ECE (10 bins); BalAcc, Sens, Spec, Precision, F1, F2 and MCC at the dev-chosen threshold.
* **Pooled out-of-fold (OOF):** the 4 test folds are concatenated (1,112 images). We report 1,000-sample bootstrap 95% CIs, and paired bootstrap and DeLong tests of ΔAUC against both baselines.
* **Shortcut diagnostics:** AUC within AP images only, and view-leak AUC (score → AP vs PA).
* **"Selected" pipelines** apply, in each fold, the variant chosen on that fold's dev split. These are the honest performance estimates. The full grids are descriptive only.
* **The original repository results** (AUC 0.649, 3 seeds × 10 checkpoints, threshold chosen on the test fold) are quoted for context. They are not directly comparable (D3, D5).

## 5b. Comparison principle (applies to every run: experts, SAM bbox, SAM mask, extra seeds)

Every WSP-edited network is compared with the baseline networks (**B_single** and **B_ensemble10**) through the same four outputs. Results produced without all four are incomplete (D18).

1. **Performance metrics.** The full metric set of §5, per fold and pooled OOF, for the baselines and every edited network, in one table with identical columns.
2. **2×2 confusion matrices.** For each model, TN/FP/FN/TP at the dev-chosen threshold: per fold, and pooled OOF as the sum of the four fold matrices (each fold keeps its own threshold). Both counts and row-normalised rates are reported.
3. **Prediction dataframes for error analysis.** One row per test image (1,112 OOF rows), with identifiers (`idx`, `PATIENT_ID`, `Filename`, fold), true label, covariates (`ViewPosition`, `uid_root`, lung-box contrast, failed-segmentation flag), and for each model: probability, threshold, predicted class and outcome (TP/FP/FN/TN). From it we derive:
   * the images misclassified by **all** models (hard cases) and by **none**;
   * **flips** against B_single and B_ensemble10 (edit fixes an error / edit introduces an error), with exact McNemar tests overall, within deaths and within survivors. With a 9:1 class ratio the overall test mostly reflects specificity;
   * error rates stratified by view, scanner and failed segmentation.
4. **Weighted ensemble** (first called the "bagging" model; D20). All member predictions are averaged, with larger weights for the better-performing models:
   * **Members:** B_single and the dev-selected variant of each edit family (E1b, E1c, E1d, E3b, E2a, E2b, E2c greedy, E2c uniform). B_ensemble10 is a comparator, not a member. Diagnostic and degenerate variants (E1a, E1e, E2d epoch-1 alone) and the `REF_*` predictors are excluded.
   * **Duplicates merged:** a member whose z-scored dev and test logits correlate > 0.9999 with an earlier member is merged into it. Otherwise a family that fell back to B_single on dev, or E1d (a pure bias shift), would silently multiply B_single's weight.
   * **Weights are computed on dev only:** w_m ∝ max(0, dev AUC_m − 0.5), normalised to sum to 1, in two schemes that are both reported. **Per fold:** that fold's dev split. **Pooled across folds:** the four dev splits pooled, after removing every image that belongs to the current test fold, because other folds' dev splits contain it. The test fold is never used to weight or select members.
   * **Scale before averaging:** each member's logit is z-scored with that fold's dev mean and SD, because the edits change calibration (e.g. E1d moves the bias by −log(pos_weight)). The weighted score is mapped back to a probability with 2-parameter Platt scaling fitted on dev.
   * **Threshold** chosen on the ensemble's own dev predictions, with the same `find_threshold_clinical` rule.
   * **Controls:** a uniform average of the same members, and pairwise member-correlation / disagreement matrices to show how much diversity the ensemble actually has.
   * Evaluated like any other pipeline: pooled OOF metrics with bootstrap CIs, paired ΔAUC and DeLong against B_single **and** B_ensemble10, 2×2 matrix and flips.
5. **Sensitivity to the 12 failed expert segmentations** (D19): all pooled metrics are repeated without them, with the same models, thresholds and weights.

Implementation: `src/s08_compare.py` → `results/comparison/` (summary in `comparison_report.md`) and `figures/comparison_*.png`.

## 6. Reproduction

```bash
cd RASCAL_SAM_research && source .venv/bin/activate && cd src
python s00_build_dataset.py            # labels, metadata, folds -> data/dataset_experts.csv
python s01_cache_images.py experts     # 320x320 uint8 cache
# Phase 2 (D30): the same steps for SAM; every script reads SEG from the environment (default experts)
#   python s01_cache_images.py sam_bbox; SEG=sam_bbox python s01b_image_stats.py   (likewise sam_mask)
#   SEG=sam_bbox python s02_train_baseline.py 0 1 2 3; SEG=sam_bbox bash run_wsp_pipeline.sh 0 1 2 3
#   -> runs/sam_bbox/, results/sam_bbox/ (incl. comparison/), figures/sam_bbox/   (queued: run_phase2.sh)
python s02_train_baseline.py 0 1 2 3   # ~1 h per fold on this CPU server
python s03_extract.py pre 0 1 2 3      # zero-shot pretrained outputs; checkpoint selection; features
python s04_read_weights.py 0 1 2 3     # E0
python s05_head_edits.py 0 1 2 3       # E1, E3
python s06_backbone_edits.py 0 1 2 3   # E2 (~30 min per fold)
python s07_report.py                   # tables + figures
python s08_compare.py                  # comparison package (§5b): 2x2, error analysis, weighted ensembles (~15 min)
python s14_all_models_figures.py       # all experimental models: calibration + 2x2 figures, metrics (D32)
```
