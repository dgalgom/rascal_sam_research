# Decision log — Weight-space programming on RASCAL-SAM

Chronological record of every non-trivial decision, with its reason and its consequence.
Date of work: 2026-11-20. Code: `src/`. Numbers: `results/`. Figures: `figures/`.

## Setup and data

**D1 — Source of the input files.** There is no `~/Downloads` folder on this server. A file-system search found the four files the task named under the shared project
`<CDSL data root>/discharge_info_cdsl/`
(`cxr_discharge_info.csv`, `19_04_2021/COVID_DSL_01.CSV`, `20_07_2020/CDSL_01.csv`, `24_04_2020/01.csv`). The segmented images were next to them, in `data/Segmented_images/{1_Experts,2_SAM_bboxs,3_SAM_masks}`, 1,174 images each. These are the outputs of the segmentation pipeline (steps 0–3 of RASCAL-SAM).
*Consequence:* we did **not** regenerate images with SAM. We read the existing segmentations, read-only. Re-running SAM ViT-H on a CPU would take days and would not change the classifier task. **To confirm with the team:** are these the images used for the published results?

**D2 — Compute constraints.** No GPU. The CPU is 4 sockets × 4 cores, Xeon E5-2620 v4. Benchmarks for DenseNet121 at 320 px, batch 8: one 8-thread process takes 3.3 s per training step. 16 threads take 6.2 s per step, because of the cross-socket penalty. Four parallel 4-thread processes take 13.7 s per step each, so total throughput is the same as one process (the limit is memory bandwidth). `OMP_NUM_THREADS=1` is set in the user's environment, so the scripts override it with `torch.set_num_threads(8)`.
*Consequence:* about 1 hour per (fold, seed) training run. The original protocol has 12 runs for the expert condition alone (4 folds × 3 seeds), which would take more than 12 hours.

**D3 — One training seed instead of three.** We train seed 42 only (the first of `ENSEMBLE_SEEDS=[42,123,7]`), for 4 folds × 10 epochs.
*Consequence:* the reproduced "10-checkpoint ensemble" baseline has 10 members instead of 30. We report the original 30-checkpoint numbers next to ours for reference. We do not claim our baseline equals theirs.

**D4 — Expert segmentation only.** WSP experiments were run on the expert-segmentation condition, the best original model (AUC 0.649). The SAM bbox and mask conditions are left for the next steps. They need the same pipeline, `s01_cache_images.py sam_bbox|sam_mask` followed by the same scripts.

**D5 — Clean evaluation protocol (nested dev split).** In the original pipeline, the outer **test** fold is used for three things: (a) ranking checkpoints, (b) choosing the classification threshold, and (c) reporting. Point (a) is in fact a no-op, because `top_k=10` and `epochs=10` keep every epoch. Point (b) inflates every threshold metric (BalAcc, Sens, Spec, F1, F2, MCC). Weight-space programming needs extra choices (edit strengths, which channels or blocks to edit). Making them on the test fold would overfit the test fold.
*Decision:* we keep the same outer `StratifiedKFold(4, shuffle=True, random_state=42)`. Inside each outer-train fold we carve a stratified 20% **dev** split (167 images, 15 deaths), then train on the remaining 667 images (58–59 deaths). Checkpoint choice, threshold, and every WSP choice are made on dev only. The test fold is touched only for the final report.
*Cost:* 20% less training data than the original, so the baseline may be slightly weaker. With only 15 positives, dev AUC has a standard error of about 0.07, so dev-based choices are noisy. We report every grid point on test as a descriptive result, but the headline numbers use the dev-selected variants only.

**D6 — Row order and fold membership.** Notebook 01 builds `df_all` from `os.listdir` (order depends on the filesystem). We cannot guarantee identical fold membership. We sort rows by (label, filename), which is deterministic, and save the folds in `data/dataset_experts.csv`. Our cohort has 1,112 images (98 deaths). The original had 1,111, because one `sam_mask` image was missing in their copy and is present now. The extra image is one survivor.

**D7 — Model and preprocessing identical to the repo.** We import `DenseNetCXR`, `set_seed`, `predict_from_model`, `find_threshold_clinical` and `_balanced_accuracy` directly from the cloned `rascal_sam/core_pipeline.py`, unmodified. Images are decoded once, converted to grayscale, resized to 320×320 with torchvision `Resize` and cached as uint8 (`s01_cache_images.py`). Resize is the first transform in both train and val pipelines, so caching does not change any number.

## Findings from reading the code and weights (before any edit)

**D8 — Input-scale mismatch.** torchxrayvision weights expect pixels in [-1024, 1024]. The pipeline feeds [-1, 1] (`Normalize([0.5],[0.5])`). Since x_txrv = 1024·x_pipeline exactly, an **exact weight-space fix** exists: multiply `features.conv0.weight` by 1024. `wsp_lib.pretrained_state(interface_fix=True)` does this. In the fine-tuned model, `norm0` (BatchNorm right after `conv0`) re-estimates its running statistics during training and absorbs the scale, so the mismatch mostly affects the first steps of fine-tuning. Results are in E0/R2.
*Consequence for E2:* the stem (`conv0` + `norm0`) is always taken from the fine-tuned model when interpolating pretrained and fine-tuned weights. The two stems live at input scales 10⁶ apart in variance and cannot be mixed.

**D9 — Missing final ReLU.** torchxrayvision's DenseNet computes `relu(norm5) → GAP → classifier`. `DenseNetCXR` computes `norm5 → GAP → classifier`, without the ReLU. The mortality head therefore reads signed BatchNorm outputs. We keep this unchanged, because it is the architecture under study. The pretrained pathology heads were trained on ReLU'd features, so applying them to `DenseNetCXR` features (E1c) is an approximation. We quantify it in E0/R4.

**D10 — Acquisition shortcut risk.** From DICOM metadata, mortality is 3.0% for PA views (6/200), 9.1% for AP (69/757) and 14.8% when the view is missing (23/155). By scanner UID root it ranges from 1.8% to 14%. View alone predicts mortality with AUC 0.60, and the published model reaches 0.65. Patients imaged AP (portable, bedside) are sicker, which is a classic CXR shortcut. Every variant is therefore evaluated on (a) AUC within AP images only and (b) "view-leak AUC", how well its score predicts AP vs PA. We designed a shortcut-erasure edit (E1a).

**D11 — Clinical prior written before seeing fine-tuned results.** The mortality "program" in terms of the 11 named MIMIC-CXR concepts (`s05_head_edits.PRIOR_SPEC`) comes from the CXR-severity literature (extent of opacity and consolidation, then edema, then effusion, atelectasis and cardiomegaly). It was fixed before any fine-tuned checkpoint existed. *Disclosure:* the univariate zero-shot AUC of each pathology logit on all 1,112 images had already been printed (range 0.49–0.58). The spec does **not** follow that ranking: Edema (AUC 0.49) gets 0.75, and Fracture (0.57) gets 0. So contamination is minimal, but it is not zero.

## Weight-space programming design

**D12 — What "weight-space programming" means here.** The source post (Takehi et al., Nov 2026) describes a concept, not an algorithm: a frontier LLM *reads* raw weights to infer what a network computes, then *writes or edits* weights directly, with no gradients and optionally a small budget of forward passes. We apply it literally. The LLM (Claude) reads the fine-tuned DenseNet's weights (E0), forms hypotheses (shortcut directions, concept alignment, where fine-tuning wrote), and writes targeted, auditable edits (E1–E3) in closed form. Forward passes are used only on dev, and they are counted (`wsp_lib.BUDGET`). Two follow-up papers shaped the guard-rails. Nusrat & Nusrat (arXiv 2611.05341) found that minimal edits plus a column-norm statistic were enough to find confounds, and that some LLM edits used extreme weights that overflow in fp16. Lindholz et al. (arXiv 2611.12066) found that LLM-written CNNs without data reach AUC ~0.72 on MedMNIST but stay near chance on ChestMNIST. Our guard-rails follow: small, interpretable edits; a column-norm importance measure (E1b); no extreme weights (E1c scale is matched to the logit std); and a data-free baseline (E3a).

**D13 — Editing target: the single best dev checkpoint.** WSP edits one network. The 10-checkpoint prediction ensemble is kept as a second baseline. E2c tests whether averaging the checkpoints *in weight space* (a soup) can replace it with a single network.

**D14 — Broken epoch-1 checkpoints, found by reading BatchNorm buffers.** Because of the input-scale mismatch (D8), `norm0.running_var` starts at about 1.0×10⁶ (pretrained median). The true variance on pipeline inputs is about 1.4. With momentum 0.1, after the 84 steps of epoch 1 the stored value is 0.9⁸⁴·10⁶ + … ≈ 145. We **predicted this from the weights before checking**, then measured a median of **147.9** in the fold-0 epoch-1 checkpoint and **1.37** at epoch 2. In eval mode, the epoch-1 network therefore scales every first-layer activation down by about 10×. This is why epoch 1 always reports BalAcc = 0.500 and AUC ≈ 0.47, in the original notebook and here. It also means that in the original pipeline 3 of the 30 ensemble members (epoch 1 of each seed) are broken networks that `top_k=10` keeps.
*Weight-space repair (E2d, data-free):* r_true = (r_N − 0.9^N·r_pre)/(1 − 0.9^N), applied to `norm0.running_mean/var` (128 buffers, 0 trainable parameters). We check it against data-based BN recalibration.
*Exactness check of D8:* the pretrained net with `conv0`×1024 on [-1,1] input matches torchxrayvision on [-1024,1024] input to a max relative error of 0.0. Without the fix, the pretrained eval-mode features correlate only r = 0.07 with the intended ones.

## Iterations during the experiments (read → edit → check on dev → refine)

**D15 — Shortcut erasure collapses discrimination; class-conditional refinement added.** On fold 0, erasing the view covariance directions from the head (E1a) dropped **dev** AUC from 0.651 to 0.530, and test AUC from 0.606 to 0.504, *including within AP images*. The decision to refine was triggered by the dev result alone. We added a class-conditional variant, c_z = Σ_y P(y)·Cov(f, z | y), which keeps view information mediated by the outcome. It also collapsed (dev 0.543). A decomposition of w followed: only 13% of ‖w‖² lies in the 2-D view subspace, yet that part carries 76% of the logit variance and all of the discrimination (test AUC 0.612 for that part, 0.504 for the rest).

**D16 — The fine-tuned head computes one principal axis (E0/R6 → E1e).** PCA of train-image features (label-free) shows that the logit is almost exactly PC1 (r = −0.95). PC1 explains 30% of feature variance and is aligned with the "PA view" direction (|cos| 0.93) and with the low-mortality scanner (0.83). The mean images at the two ends of PC1 differ by a *uniform* darkening and loss of contrast of the whole lung box, not by localized opacities (`figures/e0_pc1_axis_fold*.png`). Of the 60 lowest-risk images 48% are PA; of the 60 highest-risk, 3%. We added E1e: rewrite the head as its rank-1 PC1 component (`E1e_rank1_keep_PC1`), and its complement (`E1e_remove_PC1`).

**D17 — Trivial reference predictors and a data-quality issue.**
(a) **Lung-box contrast alone** (pixel std inside the segmentation) predicts 30-day mortality with AUC 0.603 over all images (0.56–0.64 per fold). **Acquisition metadata alone** (view, scanner, modality; logistic regression fit on train) gives about 0.57. Both are added as `REF_*` rows so that every WSP variant can be compared with them.
(b) **11 expert-segmented images are completely black and 1 more is near-empty** (<5% non-zero area): 12 failed segmentations, 9 survivors and 3 deaths. The model sees no lung for these patients. We keep them, for comparability with the original cohort, and flag them for the data owners.
(c) Images with unknown `ViewPosition` are much darker (mean in-box intensity 78, against 166 for AP and 165 for PA), so they probably come from a different export or processing path. This group has the highest mortality (14.8%).

## Comparison protocol

**D18 — Standard comparison package for every run (added 2026-11-23).** For comparison purposes, every run must report the same four outputs for the baseline networks and every weight-space-programmed network: (1) performance metrics, (2) 2×2 confusion matrices, (3) per-image prediction dataframes to inspect failed predictions, and (4) a final performance-weighted ensemble (first proposed as a "bagging" model; renamed in D20) that averages all member predictions and gives more weight to the best-performing models. The ensemble tests whether combining the edited networks improves on each one alone. The full specification is in METHODS §5b.
*Guard-rails:* ensemble weights, member scaling and the threshold come from **dev** only, like every other WSP choice (D5). With 15 dev positives per fold, dev AUC is noisy (SE ≈ 0.07), so the weighted ensemble is always reported next to its uniform-weight control. Most members are small edits of the same checkpoint and their predictions are highly correlated, so the member-correlation matrix is reported to show how much diversity the ensemble has.
*Consequence:* the package can be computed from existing outputs (`results/preds/*.csv.gz` hold per-image dev and test probabilities and the dev threshold for every variant and fold). It needs no retraining and runs as `src/s08_compare.py` after `s07_report.py` (outputs in `results/comparison/`).

**D19 — Policy for the 12 failed expert segmentations (D17b).** *Primary analysis:* keep them. The original cohort included them, a deployed model would also meet failed segmentations, and dropping them after seeing results would be a post-hoc exclusion. *Sensitivity analysis:* every comparison is repeated without them (`metrics_pooled_oof_excl_failed_seg.csv`), using the same models, thresholds and ensemble weights, so only the evaluation set changes. Retraining without them is done only if the sensitivity analysis changes a conclusion. *Reporting:* the images are flagged in every prediction dataframe (`failed_segmentation`, non-zero lung-box fraction < 0.05). `failed_segmentations_manifest.csv` lists them for the data owners (internal use only: it contains patient IDs). *To ask the data owners:* re-annotate them, or confirm the export failure. For the SAM conditions (D4), check whether SAM segmented the same 12 images correctly. If it did, the failure is in the expert export, not in the images.
*Observation:* every baseline-type model scores these blank images in the 72nd–98th percentile of risk and predicts death for all 12 (9 are survivors). A blank lung box is the extreme end of the "darker / lower contrast = higher risk" axis (D16), which independently confirms that axis.

**D20 — Weighted-ensemble specification, agreed with the team (2026-11-23).**
(a) *Name:* "weighted ensemble". Strictly, bagging trains on bootstrap resamples, which is not done here.
(b) *Members:* B_single plus the dev-selected variant of each edit family (E1b, E1c, E1d, E3b, E2a, E2b, E2c greedy, E2c uniform). B_ensemble10 is **not** a member, because it is already an average of checkpoints and remains a comparator.
(c) *Weights:* w ∝ max(0, dev AUC − 0.5), computed in two ways, both reported: **per fold** (that fold's dev split, 15 deaths) and **pooled across folds** (all four dev splits pooled, ~45 deaths). For the pooled weights of test fold k, every dev image that belongs to test fold k is **removed**. Each fold's dev split is carved from its outer-train set, which contains the other folds' test images, so pooling without this exclusion would leak test labels into the weights. A uniform-weight ensemble of the same members is the control.
(d) *Duplicates are merged before weighting:* dev selection often returns B_single (E3b in folds 0–2; E1c and E2a in fold 3), and E1d (bias shift only) is identical to B_single after z-scoring. Kept as separate members, these copies would give B_single about 2–4× its weight without anyone choosing that. A member whose z-scored dev and test logits correlate > 0.9999 with an earlier member is merged into it (`ensemble_weights.csv`, column `merged_into`).
(e) *Scaling and calibration:* member logits are z-scored with each fold's dev mean and SD. The weighted sum is mapped to a probability by 2-parameter Platt scaling fitted on dev, and the threshold is chosen on the ensemble's own dev predictions (`find_threshold_clinical`).
(f) *Paired-error tests:* flips against the baselines are tested with exact McNemar overall **and** separately within deaths and within survivors. With a 9:1 class ratio the overall test mostly rewards gains in specificity: E2c greedy, for example, fixes 199 false positives but misses 19 more deaths.

**D21 — Correction to D17a (metadata-only reference).** D17a reported that acquisition metadata alone gives "about 0.57". That matches fold 0 only (0.566). Across all folds the `REF_metadata_only` predictor (logistic regression on view, scanner and modality, fit on train) reaches test AUC 0.566 / 0.656 / 0.692 / 0.588 (mean 0.625; pooled OOF 0.633). That **equals B_single** (mean 0.625; pooled 0.618). The fine-tuned network therefore does not yet beat a model that sees only acquisition metadata and no pixels. This strengthens D10/D15–D16 and should frame every result in this study.

**D22 — Result of the first comparison package (expert segmentation, seed 42; `results/comparison/comparison_report.md`).** The three ensembles reach the same pooled AUC, 0.631 [0.57, 0.69]. That is +0.013 vs B_single (DeLong p ≈ 0.22, not significant) and −0.019 vs B_ensemble10 (p ≈ 0.09). They do **not** beat the uniform weight soup E2c (0.656, the only edit significantly above B_single, p = 0.023), nor B_ensemble10. The weighting scheme barely matters: dev AUCs cluster at 0.6–0.75, so max(0, AUC − 0.5) gives nearly uniform weights (0.11–0.16 per member, apart from E3b at 0.04 because it is merged in 3 of 4 folds). Why so little gain: the members are edits of one checkpoint, and their z-scored test logits correlate 0.66–0.99. The ensemble catches 3 more deaths and misses 4 more than B_single. Its BalAcc gain comes from survivors (73 fixed vs 35 new false positives, McNemar p < 0.001). 152 images (26 deaths) are misclassified by all 13 core models. Excluding the 12 failed segmentations changes no conclusion (ΔAUC shifts ≤ 0.006), so per D19 no retraining is needed.
*Implication:* an ensemble needs members that genuinely differ (other seeds, other segmentation conditions, the soup itself), not more edits of the same checkpoint. This supports Phase 1b/2 before more single-checkpoint edits.

## Phase 1b — extra training seeds

**D23 — Train seeds 123 and 7 (the other two original `ENSEMBLE_SEEDS`), launched 2026-11-23 08:26.** Same protocol as seed 42 (D5), with the same folds and the **same dev splits**: those are fixed in `dataset_experts.csv`, so dev-based choices stay comparable across seeds. `s02_train_baseline.py` takes `--seed N`, and each run goes to `runs/experts/fold_k/seed_N/`. `common.TRAIN_SEED` stays 42: it marks the network that s03–s06 edit, and those scripts name result files by fold only, so changing it would overwrite the seed-42 results. Runs are sequential (no throughput gain from parallel processes, D2), detached (`run_extra_seeds.sh`, log `logs/train_seeds.log`) and resumable: finished (fold, seed) runs are skipped. Expected ≈ 1.5 h per (fold, seed) → ≈ 12 h. Disk ≈ 2.9 GB.
*Note on D2:* `nproc` reports 1 in this environment only because `OMP_NUM_THREADS=1` is set. The process affinity covers all 16 cores.
*Purpose:* (1) rebuild the original 30-checkpoint baseline (3 seeds × 10 epochs), now with a dev-chosen threshold; (2) test whether the uniform-soup gain (+0.039, D22) holds for each seed; (3) supply ensemble members that genuinely differ, since D22 showed that edits of a single checkpoint correlate 0.66–0.99.

## Phase 3 scoping

**D24 — Preliminary Phase 3 checks (P3-0, 2026-11-23; no network forward passes).** Requested scope: read below the pooled features for localized-opacity channels, amplify them, and make the input contrast-invariant. Full design in METHODS §4b (E4–E6). Three findings changed that design:
(a) **The view-unknown group is a windowing/export artefact.** Its images are not inverted. They are dark (lung-box mean 78 vs 166) with half the contrast, as if the display window (VOI LUT) was not applied, and they come from scanners `1.3.12.2` (134) and `1.3.46.670589` (21) only (`figures/p3_view_groups_montage.png`). The "uniform darkening" end of PC1 (D16) is largely this artefact. An affine contrast-invariance edit (E6) targets it directly. The invariance is exact only if the missing window is close to affine; the "simulated missing window" check (§4b) measures this. **To ask the data owners together with D19:** can these 155 images be re-exported with the window applied?
(b) **Contrast is not purely artefact.** Excluding failed segmentations, lung-box std predicts mortality with AUC 0.603 overall, 0.53–0.57 within view and 0.54–0.70 within scanner. The direction of mean brightness flips between scanners (AUC 0.35 to 0.73). Removing contrast information may therefore cost some genuine signal (diffuse opacity lowers contrast). This is why Phase 3's primary criteria are within-stratum AUC and shortcut leakage, not pooled AUC.
(c) **Box geometry is a third non-pixel signal.** 73 images whose two expert lung boxes overlap (they form one connected region) have 19.2% mortality, against 7.9% for 1,016 images with separated boxes. Only 11 images contain a single lung (no signal). The network can read box edges and the zero background, so E4 adds a box-geometry channel category (R11) and geometry leakage metrics. Per-image geometry is in `data/segmentation_geometry.csv`.
*Order:* E6 and E4 first (independent of each other). E5 runs only if E4 passes its pre-registered go/no-go rule. All Phase 3 compute runs after the Phase 1b training (D23).

**D25 — Phase 3 decisions agreed with the team, and implementation (2026-11-23).**
(1) **Success criterion confirmed:** a lower pooled AUC is acceptable if within-stratum AUC holds and leakage falls (METHODS §4b).
(2) **Non-WSP comparator approved:** seed 42 is retrained with E6a input standardisation (`s02_train_baseline.py --input-std`, saved to `seed_42_inputstd`). It is queued to start automatically once the D23 seed runs finish (`run_inputstd_retrain.sh`, log `logs/train_inputstd.log`). The training-time preprocessing was checked to equal the E6a layer exactly (max difference 0.0).
(3) **Data owners:** a query covering the 12 failed segmentations, the 155 unwindowed view-unknown images and the 73 overlapping-box images is drafted in `notes/data_owner_query/` (QUERY.md plus three CSVs; internal, contains patient IDs). It is to be sent by the team.
(4) **Code** (`p3_lib.py`, `s09_e6_contrast.py`, `s10_e4_read.py`, `s11_e5_amplify.py`), piloted on fold 0 while training runs. Outputs go to `results/phase3/`, kept apart from the seed-42 tables until all folds are done.
*Implementation details decided while coding:*
* **E6b had to be reformulated to be exact.** Standardising conv0's output directly is not invariant, because near the box edges the 7×7 filters mix box pixels with the fixed black background. The output is split instead into P = conv0(x·M), which is linear in box pixels, plus two mask-only terms. Each channel is standardised by its interior statistics after removing μ/s_k·conv0(M), where s_k is the filter's DC gain. This is exactly invariant to x_box → a·x_box + b, edges included (verified: |Δlogit| = 0.000 for contrast ×0.6 and the simulated missing window; residuals come only from clipping at 0/255). The baseline moves by up to 3.2 logits under the simulated missing window.
* **E6 invariance gate:** median |Δlogit| / SD(dev logit) ≤ 0.10 over the affine and missing-window changes, measured on 48 dev images. Gamma is reported but not gated (non-affine).
* **E6 selection (pre-registered):** the highest dev AUC among variants that pass the gate; if none pass, the most invariant variant.
* **E4 (R9) stimulus magnitudes:** global changes are set to cohort-typical size (brightness −30, contrast ×0.7, gamma 1.4), not matched in energy to the blob (σ = 16 px, +25 grey levels). SI = L/(L+G), with both terms measured as mean |Δactivation| per lung position.
* **E5 runs only on E4 GO** (`--force` overrides; such runs are flagged `forced`). E5a signs come from the stimulus response, never from labels.

**D26 — Phase 3 pilot, fold 0 (seed-42 checkpoint, epoch 9). Test numbers are descriptive only: one fold, 278 images, about 25 deaths, AUC 95% CI ≈ ±0.10.**
*E6 (contrast invariance), `results/phase3/E6_contrast_fold0_*`:*
* **Invariance works for E6a and E6b.** Median normalised |Δlogit| over the affine and missing-window changes is 0.007–0.014, against 0.572 for B_single. The simulated missing window moves B_single by 1.47 logit SD and E6a/E6b by 0.000. E6c (zero-DC filters) fails the gate (0.24 / 0.32) and increases leakage. Removing brightness alone is not enough.
* **Dev selection picked `E6b_norm0_instance_bnrecal`** (dev AUC 0.672). Against B_single on test: AUC 0.675 vs 0.606, within AP 0.627 vs 0.590, within-scanner mean 0.649 vs 0.585, NA-leak AUC 0.582 vs 0.817, corr(score, box std) +0.035 vs −0.424, BalAcc 0.558 vs 0.552. The non-recalibrated E6b scored higher on test (0.722, within AP 0.694) but lower on dev (0.639), so the pre-registered rule did not pick it. That is dev noise with 15 deaths, and is reported as such.
* **The box-geometry shortcut is untouched.** Overlap-leak AUC stays 0.85–0.88 for every E6 variant (0.883 for B_single). That is expected, since E6 removes intensity, not box shape, and box geometry is now the largest remaining shortcut.
*E4 (reading):* **no-go** in both the fine-tuned network (|S| = 16, dev AUC of S 0.52, within AP 0.43) and the pretrained fallback (|S| = 4 < 10, dev AUC 0.57, within AP 0.51). Most channels at every depth track global intensity (fine-tuned: 106/128 at transition1, 513/1,024 at norm5; pretrained: 739/1,024 at norm5). Stimulus selectivity stays within 0.2–0.6, so no channel is strongly local-selective. E5 is not run on fold 0 (`E5_amplify_fold0_selection.json`).
*Diagnostic, not used for any choice:* ridge probes still decode mortality after linear removal of the confounds (fine-tuned norm5: test AUC 0.632, within AP 0.652). The pretrained network's transition1 features give test AUC 0.717 raw and 0.634 residualised. Non-shortcut information exists, but it is spread across channels, not concentrated in localized ones.
*Next:* run E6, E4 (with the pretrained fallback) and E5 (gated) on folds 1–3 once the D23 seed training finishes (queued: `src/run_phase3_folds.sh`, log `logs/phase3_folds.log`). Only the pooled 4-fold results, with the §5b package, are headline numbers.

**D27 — Two further Phase 3 experiments, approved by the team (2026-11-23): E7 (box geometry) and E8 (pretrained transition1).** Specification in METHODS §4b.
*E7:* box geometry is the largest shortcut left after E6 (overlap-leak AUC ≈ 0.88). E7 removes its two routes: mask-only pooling (E7a) and a smooth background fill that also hides the expert exports' dark 2-px box outline (E7b; checked visually, `p3_lib.P3Net.fill_background`). E7b is combined with E6a rather than E6b: standardising and then filling stays exactly contrast-invariant, while E6b's exact decomposition assumes a black background. The gate (label-free) requires overlap-leak AUC on 300 train images ≥ 0.05 below B_single's. Overlap is a property of the box, not the outcome, so measuring it on train does not use labels.
*E8:* follows up the D26 diagnostic. Its readout is a closed-form ridge on train with λ and Platt scaling on dev, i.e. **a label-fitted head on frozen weights**. It is reported separately from the pure weight edits, so the "no gradients" claim of E0–E7 is not stretched.
*Code:* `s12_e7_geometry.py`, `s13_e8_t1probe.py`, and extensions to `p3_lib.py` (background fill, mask pooling, truncated forward to transition1, box erosion). All new options default to off; the identity check against the original network still gives a max difference of 0.0, so the queued E4/E6 runs are unaffected. Folds 1–3 are queued after the D26 queue (`src/run_phase3b_folds.sh`, log `logs/phase3b_folds.log`).

**D28 — Two corrections to E8 after the fold-0 pilot (before folds 1–3).**
(a) **λ is now chosen by 5-fold stratified CV inside train, not on dev.** The first version chose λ on dev and then used the same dev to choose the fusion weight γ. That double use made the 384-feature readout pick the weakest regularisation (dev 0.771 → test 0.594), and its inflated dev scores pushed γ to the maximum. With train-CV λ the overfitting is gone (raw readout: dev 0.723, test 0.654), and dev is used only for Platt scaling, the E8a choice and γ.
(b) **Added `E8b_inv`, a fusion that uses only contrast-invariant readouts (E6a input), kept next to the registered `E8b`.** Dev selected the raw-input readout, and fusing it with E6 reintroduced the shortcut E6 removed (NA-leak 0.582 → 0.732; corr with box std +0.04 → −0.25) for a +0.02 test AUC. *Disclosure:* this variant was added after seeing fold-0 leakage numbers, test leakage included. The rule follows from Phase 3's pre-registered criterion (leakage must fall), but it is reported as a post-pilot addition, and both fusions are shown.
*Fold-0 E8 reading so far:* the D26 signal replicates (mean-only raw readout test 0.725), but 80% of the readout weight lies on global-intensity channels and the score leaks view-unknown status (NA-leak 0.81). With intensity removed (E6a input) the transition1 readouts fall to test 0.64–0.66, the same range as the fine-tuned transition1 (0.65) and E6 (0.675). **The pretrained transition1 advantage was mostly the windowing shortcut.**

**D29 — Fold-0 pilot results for E7 and final E8, and a post-pilot `E7_inv` selection (2026-11-23).** Test numbers are descriptive only (one fold, about 25 test deaths, AUC CI ≈ ±0.10).
*E7, `results/phase3/E7_geometry_fold0_*`:*
* **Background fill removes the geometry route; mask-only pooling does not.** Overlap-leak AUC on train subset: B_single 0.854, E7a 0.864, fill variants 0.60–0.69 (all pass the gate). Test overlap-leak falls from 0.883 to 0.56–0.72, and sensitivity to 8-px box erosion halves (0.52 → 0.22–0.34). Geometry therefore enters through receptive fields that see the box edges, not through pooling over background positions.
* **Fill alone breaks B_single.** Without recalibration test AUC is 0.446. With recalibration dev rises to 0.686–0.690 but test is 0.521–0.526 and within-AP 0.47, and NA-leak goes *up* to 0.86. The pre-registered rule selects `E7ab_bnrecal` (dev 0.690, test 0.526): the largest dev–test gap so far, reported as the registered result.
* **Fill on top of E6a is the only variant that lowers both shortcuts while keeping discrimination.** `E7b_bg_fill_bnrecal+E6a`: test 0.627, within AP 0.625, NA-leak 0.549, overlap-leak 0.720, corr(score, box area) 0.00. Its own base, `E6a_input_std_bnrecal`, scores 0.641 / 0.577 / 0.562 / 0.845. So on fold 0 the fill costs 0.014 pooled AUC, raises within-AP AUC by 0.05 and lowers overlap-leak by 0.125. The selected E6 (E6b + recal) scores 0.675 / 0.627 / 0.582 / 0.856.
* **Added `E7_inv`:** the same gate and dev rule, restricted to variants stacked on E6. On fold 0 it selects `E7b_bg_fill_bnrecal+E6a`. *Disclosure:* this was added after seeing fold-0 test results. The motivation is the Phase 3 criterion that leakage must fall, which the registered E7 rule checks only for geometry. Both selections are reported. The fold-0 JSON was backfilled from the saved summary, and folds 1–3 compute both.
*E8 final (train-CV λ):* readouts give test 0.644–0.660 with E6a input (raw 0.654, raw mean-only 0.725 with NA-leak 0.81). Dev selected `E8b` γ = 1 (test 0.694, NA-leak 0.732) and `E8b_inv` γ = 1 (test 0.699, within AP 0.675, NA-leak 0.618). Every fusion raises overlap-leak (0.89–0.92 vs E6's 0.856). E8 therefore adds about +0.02 AUC over E6, but none of it comes from geometry-free signal. Whether it survives fill is the `E8a_pre_t1_std_fill` readout (test 0.660), which dev did not select for fusion.

**D30 — Phase 2 set-up: SAM bbox and SAM mask conditions (2026-11-23).**
*Pipeline:* every script now reads the condition from the `SEG` environment variable (`common.SEG`, default `experts`). With the default, all paths are exactly as before, so the queued expert jobs are unaffected. SAM runs write to `runs/<SEG>/`, `results/<SEG>/` (including `comparison/` and `phase3/`) and `figures/<SEG>/`. The folds and dev splits are the same rows of `dataset_experts.csv`, which already holds all three image paths. Every condition is therefore compared on identical train/dev/test images. The previous scripts are backed up in the session scratchpad.
*Data:* both SAM caches were built (`s01_cache_images.py`). A new `s01b_image_stats.py` computes lung-region intensity statistics and geometry per condition (`*_sam_bbox`, `*_sam_mask`). It reproduces the expert files' failed-segmentation and single-lung flags exactly and their region counts for 99.8% of images. The expert files are left unchanged.
*Findings (label-free audit, plus two marginal AUCs given as descriptions):*
(a) **SAM segments all 12 failed expert images normally** (two regions; 12–67% of the image). This answers D19's question: the failure is in the expert annotation or export. The data-owner query was updated.
(b) **No overlapping-box shortcut in SAM.** On the 73 expert-overlap images, SAM bboxes are separate in 70 and SAM masks in all 73. Across the cohort there are 4 single-region SAM bboxes and no single-region SAM masks. SAM region area is weakly linked to mortality (smaller region → death, AUC 0.58 for both conditions; experts 0.51).
(c) **The view-unknown windowing problem remains.** Mean intensity of view-unknown images is 72 against 153 for AP/PA (SAM bbox), with NA-vs-rest AUC 0.94 as for experts. It is a property of the source images, so E6-type contrast invariance stays relevant for SAM.
*Choices:*
(1) The s08 sensitivity set is the same 12 expert-failed images in every condition, so conditions are compared on identical image sets.
(2) `overlap_leak_AUC` returns NaN when a set has no overlapping regions.
(3) Seed 42 only for now. Extra SAM seeds wait for a look at the seed-42 results.
*Queue:* `run_phase2.sh` (log `logs/phase2.log`) waits for the input-std retrain to end, so only one training process runs at a time (D2). It trains sam_bbox and then sam_mask (folds 0–3, about 3.5–4 h each at full CPU). After each condition it runs that condition's WSP pipeline and comparison package in the background (`logs/phase2_wsp_<SEG>.log`).

**D31 — Interim pooled 4-fold results: Phase 1b seeds, input-std retrain, Phase 3 (E6–E8), SAM bbox baseline (2026-11-24 08:50).** These are pooled out-of-fold test AUCs (1,112 images, 98 deaths), with paired DeLong tests against seed-42 B_single (0.618). They were computed directly from the prediction files. The §5b comparison package for these families (an s08 registry) is still to be built, so these numbers are interim.
*Phase 1b (expert baselines):* B_single is 0.618 / 0.636 / 0.603 for seeds 42 / 123 / 7; B_ensemble10 is 0.650 / 0.651 / 0.635. The 30-checkpoint 3-seed ensemble reaches 0.651, so extra seeds add nothing over one seed's 10-checkpoint ensemble. Per-fold B_single varies by up to 0.08 between seeds.
*Retrain with input standardisation (non-WSP comparator, D25):* **0.716 (+0.099, p = 0.0002)**, within-AP 0.666 (B_single 0.583), NA-leak 0.698 (0.808). This is the best single network so far, though from one seed only.
*Phase 3, pooled:*
* **E6 does not replicate the fold-0 gain.** The dev-selected E6 scores 0.604 (−0.013, p = 0.67), and the fixed E6a + recal 0.627 and E6b 0.619. It does remove the view-unknown shortcut (NA-leak 0.81 → 0.55) at unchanged AUC, but within-AP AUC does not rise (0.555–0.580 vs 0.583). Dev selection picked a different E6 variant across folds.
* **The registered E7 rule fails:** 0.514 (−0.103, p = 0.002). In 3 of 4 folds it selects fill on the uncorrected network, which collapses on test, as in the fold-0 pilot. **E7_inv** scores 0.611 (p = 0.84), with the lowest leakage on both shortcuts (NA 0.505, overlap 0.672 vs 0.732). In fold 2 no E6-stacked variant passed the gate, so E6 was used. The gate compares with that fold's own B_single, whose overlap-leak varies from 0.64 to 0.88 across folds.
* **The E8 transition1 readout is the only edit-side gain**, and it is a label-fitted head (D27). E8b scores 0.700 (+0.083, p = 0.006) and E8b_inv 0.688 (+0.070, p = 0.022; within-AP 0.655, NA-leak 0.638). The readout alone does as well: 0.718 dev-selected, 0.693 for the invariant readout (within-AP 0.665). **γ was selected at the grid maximum (1.0) in 4/4 folds for both fusions**, so the E6 term adds nothing. **This revises D28's fold-0 reading:** pooled, the contrast-invariant readout keeps most of the gain, so the transition1 advantage was *not* mainly the windowing shortcut. E8 and the input-std retrain are statistically indistinguishable (Δ 0.016, p = 0.47).
* E4 was no-go in all 4 folds for both the fine-tuned and pretrained networks, so E5 never ran.
*SAM bbox (seed 42):* B_single 0.574 (vs experts −0.043, p = 0.19), B_ensemble10 0.594, within-AP 0.509, NA-leak 0.839.
*Implications to discuss:* the input interface (contrast standardisation applied at training time) matters more than any post-hoc weight edit. The fold-0 pilot was optimistic for E6 and pessimistic for E8, so single-fold pilots should not drive conclusions.

**D32 — All-models calibration and 2×2 figures, then a 3-seed standardised-input retrain (team request, 2026-11-24).**
*Figures:* the new `s14_all_models_figures.py` collects pooled OOF predictions for every experimental model in one registry:
* baselines for 3 seeds, B_ensemble10/30;
* the dev-selected E1–E3 families and the s08 ensembles;
* E6, E7, E7_inv, E8b, E8b_inv;
* the standardised-input retrain;
* SAM bbox/mask baselines, E1d, the E2c soup and the weighted ensemble;
* the metadata-only reference.

It writes `results/all_models/all_models_metrics.csv` (AUC with bootstrap CI and DeLong vs B_single s42, Brier, ECE, calibration slope and intercept, E/O and O/E, and 2×2 counts at each fold's dev threshold) and `all_models_preds.csv.gz`. Its figures are `figures/all_models_calibration.png` (reliability, risk deciles, per group), `all_models_calibration_summary.png` and `all_models_confusion_matrices.png`. Missing models are skipped, so the script can be re-run as runs finish.
*Calibration finding (test run on the models available at 09:30):* every network trained with `pos_weight` = n_neg/n_pos over-predicts risk about 5× (E/O 4.9–5.8, ECE 0.34–0.42, calibration intercept ≈ −2.5). The cause is the class weighting of the original recipe, not the edits. Only models with a dev-fitted output map are calibrated (ECE 0.006–0.021): E1d bias shift, the s08 ensembles (Platt), E8 (Platt) and metadata-only. Calibration slopes are below 1 for most single checkpoints (0.2–0.8, over-dispersed scores) and above 1 for 10-checkpoint ensembles. AUC is unaffected. Thresholds are taken on dev, so the 2×2 tables are unaffected too.
*Retrain:* `run_after_phase2.sh` (log `logs/after_phase2.log`) waits for Phase 2 and runs s14. It then retrains seeds 123 and 7 with standardised input (`s02 --seed N --input-std`; about 3.5 h per seed at full CPU) and re-runs s14 so that the 3-seed retrain and its 30-checkpoint ensemble are included.

**D33 — Phase 2 complete: SAM bbox and SAM mask vs expert segmentation (2026-11-24 14:25).** Both SAM conditions ran the full seed-42 pipeline (s02–s08) on the same rows, folds and dev splits as the experts, with no failures. Reports: `results/sam_{bbox,mask}/comparison/comparison_report.md`. All-models figures were regenerated at 14:24 (`figures/all_models_*.png`). DeLong tests are against expert B_single s42 (0.618).
*Baselines:* SAM bbox B_single 0.574 (−0.043, p = 0.19), B_ensemble10 0.594 (p = 0.47). SAM mask B_single 0.587 (−0.031, p = 0.30), B_ensemble10 0.620 (+0.002, p = 0.94). **SAM segmentation neither helps nor significantly hurts discrimination.** The variation between conditions is the same size as the seed-to-seed variation of the expert baseline (0.603–0.636).
*Edits within each SAM condition:* no edit beats its own condition's B_single. The best is the E2c uniform soup (bbox 0.582; mask 0.602, p = 0.46). In SAM mask, E1b sparse falls significantly (−0.041, p = 0.005), and the weighted ensembles (0.588) are significantly below that condition's B_ensemble10 (p ≈ 0.035).
*Shortcut:* E1a erasure of the view or scanner signal drops AUC to 0.47–0.53 in both SAM conditions, as with the expert masks. **The shortcut reliance is not an artefact of the expert segmentation.** Metadata-only (0.629) is at least as good as every SAM image model.
*Thresholds:* SAM mask B_single and E1d transfer poorly from dev to test, with a predicted-positive rate of 0.21–0.23 and sensitivity 0.27–0.30 against 0.46–0.57 for the other baselines. Their calibration slopes are the lowest of all models (0.21), which means over-dispersed scores. The SAM bbox E2c soup shows the same pattern (sensitivity 0.32).
*Calibration:* unchanged from D32. Every pos_weight network has E/O ≈ 5 (mean predicted / observed). Only dev-mapped models (E1d, ensembles, E8, metadata-only) have ECE ≤ 0.03.
*Fix:* the s07 and s08 report and ROC titles were hard-coded "expert segmentation"; they now use `SEG`. The title of the SAM bbox report file was corrected by hand. Its ROC figure title is stale until s07 is re-run for sam_bbox.
*Next:* standardised-input retrain seeds 123 and 7 started 14:24 (about 7 h), then a final s14 run.

**D34 — 3-seed standardised-input retrain and final all-models figures (2026-11-24 21:12).** Seeds 123 and 7 trained 14:24–21:01 without failures. `s14` was re-run at 21:03 and the SAM bbox s07 figures were refreshed at 21:12, so their titles are now correct. All figures in `figures/all_models_*.png` include the 3 seeds and the 30-checkpoint retrain ensemble.
*Discrimination (pooled OOF; DeLong against expert B_single s42, 0.618):* retrained B_single scores 0.716 / 0.728 / 0.734 for seeds 42 / 123 / 7 (all p < 0.001). Its seed spread is narrower than the original recipe's (0.603–0.636). The 30-checkpoint retrain ensemble reaches **0.739 [0.686, 0.791]**. Against the original 30-checkpoint ensemble (0.651) that is +0.088 (p < 0.0001); against metadata-only, +0.110 (p = 0.0009); against E8b, +0.039 (p = 0.088, n.s.).
*Shortcut checks:* AP-only AUC is 0.666 / 0.702 / 0.691 for the three seeds and 0.698 for the ensemble, against 0.583 for B_single and 0.610 for B_ens10. **The gain is within-view, not shortcut.** NA-leak is 0.70–0.76, against 0.81–0.86 for the original baselines. It is still well above 0.5, so the view-NA darkness remains partly learnable.
*Calibration:* unchanged problem. The retrain over-predicts risk about 5× (E/O 4.8–5.2, ECE 0.34–0.37), because it uses the same pos_weight recipe. Its 30-checkpoint ensemble is under-dispersed (slope 1.46). It needs the same dev-fitted mapping (Platt / E1d-style bias shift) before risk values are reported.
*2×2 at dev thresholds:* the retrain ens30 has sensitivity 0.755 and specificity 0.618 (BalAcc 0.687), the best balanced accuracy of all 37 models.

**D35 — Phase 4 started: plan agreed, E/O label fixed, P4.0 data and protocol lock (2026-11-27).**
*Plan:* `RASCAL_SAM_pretrained_ensemble_plan.md` (27 Nov). The user agreed points 1, 2, 7, 8, 9 and 10:
* frozen-feature fusion with ridge logistic is primary; late fusion (F09) is secondary;
* success = higher point-estimate AUC than B2 (0.739) with better calibration and less shortcut leakage, and significance is not required;
* F02 = 6 TorchXRayVision scores + COVID-Net GEO/OPC, falling back to XRV-only if COVID-Net cannot run;
* the plan's step order is kept, with no external-cohort step;
* code lives in `frozen_fusion/`, and only aggregates go to the fork.

Questions 3–6 are still open: model access and the data-use agreement, GPU, environments, and data gates.
*E/O fix (agreed point 10):* the column called `O_E` in `results/all_models/all_models_metrics.csv` was mean predicted / observed. It is now `E_O`, and a true `O_E` column was added. `s14` was re-run (2 min 36 s). D32–D34 and the fork's CONCLUSIONS now say E/O ≈ 5. The conclusion (about 5× over-prediction) is unchanged.
*P4.0:* protocol locked in `frozen_fusion/configs/experiment.json` (JSON, because there is no YAML library in the environment). `frozen_fusion/src/manifest.py` builds the restricted manifest and audit in 89 s; the report is `frozen_fusion/reports/P4.0_data_protocol.md`. Results:
* one patient per row;
* folds identical to all 32 saved run splits;
* all four inputs available for 1,112/1,112, with I0_full = `all_cxr_rgb/`, the pixel source of all three exports (the windowing artefact is therefore present in I0 too);
* no cross-patient duplicates (top thumbnail correlation 0.973);
* the image-based endpoint differs by fewer than 5 events.

**Issue:** the CXR-file outcome and the clinical discharge reason disagree for 19 patients. These are 12 of the 98 labelled deaths and 7 labelled survivors, 6 of whom would be events. 11 transfers are counted as survivors. A sensitivity analysis excluding the 19 is proposed, pending the user.

**D36 — P4.2: frozen TorchXRayVision scores + ridge logistic (2026-11-27).**
*User decisions (27 Nov):* add the label-conflict sensitivity analysis (19 patients) and the data-owner query entry; publish only small-cell-suppressed versions of the P4.0 report. The 19-patient list is in `notes/data_owner_query/death_coding_conflicts_19.csv` (local only). 12 of the 19 have an inexact admission match (`diff_dias` > 0), against 4.8% of the rest, which points to wrong-episode matching.
*Run:* XRV DenseNet121-all, official P0 preprocessing, 4 conditions. Extraction took 20.6 min on CPU and fitting 95 s for 8 pipelines × 4 folds. Every parity and frozen-weight check passed.
*Results (pooled OOF; report `frozen_fusion/reports/P4.2_xrv_mvp.md`):*
* XRV-18 on the full image reaches 0.694 [0.641, 0.743]; the F02 fallback (XRV-6) reaches 0.678 on the full image and 0.653 on the expert bbox.
* Against B2 dev-Platt (0.739): the locked primary contrast (XRV-6, I1) is −0.086 (p = 0.002), and the best pipeline is −0.044 (p = 0.063). Against B_single s42 the best pipeline is +0.077 (p = 0.019).
* Within AP, the frozen scores match B2 (0.700 vs 0.698), with less view leakage (0.57 vs 0.68).
* Calibrated without recalibration: ECE ≤ 0.02.
* The full image is better than the segmentations; the SAM mask is −0.073 (p = 0.029).
* Without the 19 conflicting labels, all AUCs rise by 0.02–0.04 and the ranking is unchanged.

The success criterion is not met at this step.
*Issues:*
* 1-SE ridge over-shrinkage: C_chosen < C_best in 25/32 fits, giving slope 1.3–1.6.
* The official XRV centre crop drops more than 5% of lung pixels in 68–265 segmented images.
* The Pneumonia and Edema scores read the view-NA artefact (NA-leak 0.84–0.90).

*Proposed, pending the user:* (A) a best-C sensitivity analysis, (B) a pad-to-square sensitivity, (C) an exploratory variant without the leaking scores.

**D37 — Sensitivity analyses A and B approved; COVID-Net severity unavailable, locked fallback accepted (2026-11-27).**
*User decisions:*
* (A) a best inner-CV C sensitivity analysis: **approved**;
* (B) a pad-to-square preprocessing sensitivity analysis: **approved**;
* (C) a variant without the leaking Pneumonia/Edema scores: **rejected**;
* separate environments: approved (`envs/tf_legacy`: Python 3.11, TF-CPU 2.15.1);
* no GPU;
* local inference with third-party weights: confirmed.

*COVID-Net:* the official catalogue (`docs/models.md`) links COVIDNet-S-GEO/OPC and COVIDNet-SEV-GEO/OPC to Google Drive folders that return 404 (checked 27 Nov). COVIDNet-CXR-3 (M02) downloaded fine (114 MB) and gives 0.992 positive on the upstream example image. **User chose option 1:** F02 = the locked XRV-6 fallback (as evaluated in P4.2); CXR-3 stays in F03 as planned; the authors will be asked for the GEO/OPC checkpoints, and if they arrive, F02 will be run as originally specified. COVIDNet-CXR-S (available) is not used. No COVID-Net feature had been linked to labels when this decision was made.

**D38 — P4.2 sensitivity analyses A and B; attention maps; README summary (2026-11-27).**
*A, best inner-CV C instead of the 1-SE rule:*
* calibration slopes move to about 1 (0.75–1.13, against 1.3–7.6);
* AUC changes by 0.000 to +0.024; the best pipeline is XRV-18 on the full image at 0.697 [0.645, 0.747], −0.042 vs B2 dev-Platt (p = 0.071).

The conclusions are unchanged.
*B, pad to square before the official XRV crop:*
* expert bbox improves: XRV-6 reaches 0.682 (+0.029), −0.056 vs B2 (p = 0.035);
* the full image gets worse (XRV-18: 0.680, −0.014);
* SAM bbox gets worse (−0.02 to −0.03);
* SAM mask is unchanged.

No variant reaches B2. The full image with the official crop stays the best XRV input.
*Attention maps:* `frozen_fusion/src/attention_maps.py` computes exact CAMs of the mortality logit. Reconstructed probabilities equal the OOF predictions. The public figure uses 2 NIH ChestX-ray14 test images (torchxrayvision test set); the CDSL version (2 random patients, seed 2026) stays local in `frozen_fusion/runs/attention/`. In those CDSL examples, B2 draws part of its positive evidence from the black background and the box borders (box-geometry shortcut, D24), while the XRV head's map stays within the thorax.
*README:* `src/s15_readme_summary.py` writes `results/all_models/summary_all_models.csv` and `figures/summary_auc_forest.png` (all models, AUC with CI and within-AP AUC).

**D39 — P4.4 started: MoCo and CheXFound; GLoRI scores approved as a sensitivity analysis (2026-11-27).**
*MoCo (M01 fallback):* CovidPrognosis `mimic-chexpert_lr_0.01_bs_128_fd_128_qs_65536.pt`, fixed a priori (official `models.yaml`; the plan's example). Strict load: 727 tensors. The representation is the 1,024-d pooled features before the MoCo projection head. Preprocessing is the official SIP validation transform (Resize 224, CenterCrop 224, histogram equalisation). This is **MoCo transfer, not a Meta deterioration-risk model**: no public SIP head exists.
*CheXFound (M07):* official Google Drive checkpoint (`teacher_checkpoint.pth`, `config.yaml`); upstream code pinned at 7e288d06. The environment is `envs/chexfound` (torch 2.2.2 CPU, no xFormers). All 344 backbone tensors load, with 0 missing and 16 training-head tensors ignored. Representation: normalised last-block CLS token, 1,024-d (primary); mean patch tokens are the registered ablation. The official eval transform is used at 512 px. Inference takes about 2.2 s/image on CPU.
*Probes (`frozen_fusion/src/p4_4_embed.py`):* F04 PCA probe with k ∈ {4, 8, 16} and C tuned jointly on outer-train (locked 1-SE, plus sensitivity A, best), and the plan's secondary direct ridge probe.
*User decision:* extract CheXFound's GLoRI 40-class pathology scores **as a sensitivity analysis**, after the primary analyses are complete. GLoRI needs the last 4 blocks, so it needs a second extraction pass.
*2026-11-30 (operational):*
* The 27 Nov extraction jobs died with that session.
* The 08:53 relaunch deadlocked: worker processes were forked after PyTorch's thread pool had started, and the workers' torchvision transforms use torch. Each worker spent 0 s of CPU in 3 h.
* Fix: `multiprocessing` "spawn" pools in `extract_moco.py` and `extract_chexfound.py`, tested on 8 images each.
* Relaunched 12:15, detached (`setsid nohup`). No results are affected.

**D40 — P4.4, MoCo probes: first model above B2 (2026-11-30).** MoCo extraction took 20.6 min, with every check passed and 7 constant dimensions in SAM mask. The probes took 10.6 min to fit and 15 min to evaluate. Report: `frozen_fusion/reports/P4.4_embeddings.md`.
*Results:*
* **The MoCo PCA probe on the full image (locked 1-SE) reaches 0.781 [0.736, 0.822]: +0.043 vs B2 dev-Platt (p = 0.049), +0.087 vs XRV-18 (p < 0.001).** Within AP it scores 0.748, against B2's 0.698; ECE is 0.015 and E/O 0.98.
* The direct probe reaches 0.793 (+0.054, p = 0.022).
* Per-fold AUC is 0.76–0.81, within-view and within-scanner AUC are high, and there is no date effect (ρ = −0.015). Without the 19 conflicts: 0.812.
* Segmented inputs lose the gain: expert bbox 0.690–0.743, SAM bbox 0.635–0.671, SAM mask 0.575–0.639.
* View-leak (AP vs PA) is higher than B2 (0.76 vs 0.68).

*Interpretation:* exploratory, because the plan's primary F02 contrast was negative (P4.2); the p-value is not adjusted for the selection across 16 MoCo pipelines and earlier families. The signal needs the whole radiograph.
*Proposed, pending the user:*
* an age/sex/ICU-proxy audit of the MoCo score (uses clinical variables for audit only);
* CAM maps of the MoCo probe (public images in the README, CDSL only locally).
*Operational:* the forest plot now uses distinct colours per family and an x-axis up to 0.87.

**D41 — Proxy audit and MoCo attention maps (approved 2026-11-30).**
*Audit:* covariates from the discharge files, audit only.
* **Age alone gives AUC 0.740**, the same as B2.
* MoCo correlates most with age (ρ = 0.47). It keeps prognostic value within age bands (age-stratified AUC 0.713, the best of all models, against B2 0.673) and after adjustment (OR 2.16 per SD [1.65, 2.84], age + sex + score).
* Fewer than 5 patients were in ICU at the CXR, so devices are not the explanation.

*CAM:* exact for MoCo. The evidence sits on the cardiomediastinal silhouette and the left hilum, plus perihilar opacities when present.
*Implications:*
* report every image model against an age-only reference;
* an "age + image" model would be a separate clinical comparator, which is a group decision.

The public README attention figure now shows XRV and MoCo maps on the two NIH images.

**D42 — Age + image comparator approved, scheduled last (2026-11-30).** The user approved an "age + image" model as a **separate clinical comparator**: it is not image-only and does not replace the image-only primary. **It runs only after** the CheXFound probes, the GLoRI sensitivity pass and the P4.5 fusion are complete. Its design (which image score, how age enters, same folds and dev rules, compared against age alone and against the image-only models) will be proposed to the user before it runs.

**D43 — P4.4, CheXFound probes (2026-11-30, reported 2026-12-01).** Extraction took 4.2 h (CPU) and the probes 23 min. The 11 all-black expert exports give non-finite CheXFound features (official min–max rescale), as for CXR-3. They are excluded complete-case (n = 1,101), with comparators on the same patients; `p4_4_embed.py` now supports this.
*Results:*
* direct probe 0.799 on the full image (+0.060 vs B2, p = 0.011), 0.794 on the expert bbox (+0.054, p = 0.013), 0.792 on the SAM bbox (+0.053, p = 0.015), 0.751 on the SAM mask;
* the locked PCA probe reaches 0.751–0.756 (n.s. vs B2);
* without the 19 conflicts, 0.846 / 0.838;
* correlation with MoCo, ρ 0.70–0.83.

**CheXFound keeps its performance on segmented inputs (MoCo did not).** For both foundation models the direct (secondary) probe beats the PCA (primary) probe.
*Next (agreed order):* GLoRI sensitivity pass, then P4.5 fusion, then the age + image comparator (D42).
*GLoRI pass (D39 sensitivity) started 2026-12-01 07:50:*
* head = the official notebook's selected classifier (`blocks=4, lr=0.0005`), 19 tensors, strict load;
* input = the last 4 normalised blocks;
* sanity on the official example images: own class 0.70–0.99, rank 1–2 of 40;
* running detached, about 4 h.

**D44 — P4.4, GLoRI pathology-score sensitivity (2026-12-01).** Extraction took 3.7 h and the probes 13 min. The 40 GLoRI logits with the F04 probes reach 0.740 (PCA, full image) and 0.750 (PCA, expert bbox, n = 1,101): equal to B2 (Δ +0.001 to +0.010, n.s.), above XRV-18 (+0.045, p ≈ 0.06), below CheXFound CLS (0.79–0.80). They are the least view-leaky image scores so far (view leak 0.51–0.58 vs B2 0.68) and calibrated (ECE ≤ 0.024). Top single classes: Edema 0.70, Pleural Effusion 0.67. ρ with CheXFound/MoCo scores = 0.57. Kept as a sensitivity block only (D39); not in the primary fusion sets. An earlier probe launch failed instantly because it used the system Python (no torch); relaunched with the project venv, no results lost.
*Next (agreed order):* P4.5 fusion, then the age + image comparator (D42; design to be proposed before running).

**D45 — P4.5 fusion launched (2026-12-01).** *User decisions (1 Dec):* run P4.5 fusion, then the secondary late fusion (F09); add a GLoRI-augmented fusion, reported as a sensitivity result.
*Implementation (`frozen_fusion/src/p4_5_fusion.py`; plan §7.1–7.3, recovered verbatim to `notes/RASCAL_SAM_pretrained_ensemble_plan.md`, local only):*
* blocks: xrv6 (locked F02 fallback), xrv18, cxr3 (logit of COVIDNet-CXR-3 P(positive)), moco, chexfound CLS, glori (sensitivity only);
* sets: F01_cxr3; F03 = xrv18 + cxr3 (GEO/OPC unavailable); F05 = moco + chexfound; F06 = xrv6 + moco + chexfound; F07 = F06 minus one family; F05w/F06w = 1/sqrt(width) block weighting (plan §7.2 comparison); S_F06_glori = F06 + glori;
* head: unweighted ridge logistic; per-block PCA k ∈ {4, 8, 16} with total latent ≤ 32 (so {4, 8} with 3 embedding blocks), C ∈ {0.001 … 10}, joint inner-CV log-loss tuning, locked 1-SE plus best-C sensitivity;
* F09: base heads [xrv6 ridge, moco, chexfound probes] cross-fitted inside outer-train (each tuned within its own cross-fit training part), ridge stacker on the base logits; base heads refitted on outer-train for dev/test. Variants: F09 (PCA probes = registered F04), F09_direct (direct probes, §7.2 secondary; implementation choice, the plan does not fix the base-head probe), S_F09_glori;
* complete-case per pipeline; contrasts vs B2 dev-Platt, F02 and the CheXFound probes (ΔAUC DeLong + bootstrap; ΔAP, ΔBrier bootstrap); key-secondary family with Holm (9 contrasts); F07 ablation table; Spearman diversity matrix.

F08 (nonlinear/sparse, exploratory) and P1 robust preprocessing are not in this run.

**D46 — P4.5 fusion results (2026-12-02).** Fitting took 19.8 min (84 pipelines) and evaluation 30 min; report `frozen_fusion/reports/P4.5_fusion.md`. The first run crashed after fitting: single-encoder comparators are NaN on the 11 black exports. Fixed by pairing comparisons on common rows, persisting predictions right after fitting and parallelising evaluation; validated by a dry run with one-point grids.
*Results (full image unless stated):*
* F06 combined fusion 0.749 (expert bbox 0.744), +0.010 vs B2 (n.s.); beats F02 by +0.071 (full image) and +0.089 (expert bbox), Holm p = 0.002 and < 0.001.
* F06 is below the CheXFound direct probe (−0.050, p = 0.002), because blockwise PCA loses signal.
* F09_direct late fusion 0.800 (expert bbox 0.788): +0.062 vs B2 (p = 0.004), better within AP (0.780), Brier 0.071, E/O 1.03; equal to CheXFound direct alone (+0.001, p = 0.92). F09 with PCA heads 0.790.
* CXR-3 0.55 (uninformative); F03 = XRV-18. XRV adds nothing once embeddings are present (ablation Δ ≈ 0).
* GLoRI sensitivity: S_F09_glori 0.797, S_F06_glori 0.752.
* Success criterion: F06 is only partially met (AUC marginal; slope 1.34; view leak 0.71 vs 0.68). F09_direct meets it on AUC, Brier and within-AP but has higher view leak (0.72).

**D47 — Age + image comparator (2026-12-02).** Image model: CheXFound direct, full image; age for 1,112/1,112. Age + image 0.795 vs image only 0.799 (Δ −0.004, p = 0.76) vs age only 0.736: age adds nothing to the image score (ρ = 0.47 with age). Age-stratified AUC: image 0.740, age + image 0.694. With dev-Platt, the image-only model is best calibrated (ECE 0.010, slope 1.03). Report `frozen_fusion/reports/P4.6_age_image.md`.
*Next:* the user chooses the app model and the role of age, then the app is built.

**D48 — Clinician app built (2026-12-02).** *User decisions:* model = CheXFound alone; age = option (a), context only; threshold = mean of the per-fold dev balanced-accuracy thresholds, adjustable by the user; show the original image, heatmap and named findings; internal use, short docs; used through the browser.
*Implementation (`frozen_fusion/app/`; local Gradio 4.44 app in envs/chexfound):*
* model: CheXFound CLS (full image) + ridge logistic (C = 0.001, 1-SE on all 1,112) + Platt on 5-fold cross-fitted logits;
* uncertainty: 200 stratified bootstrap refits, with patient-grouped cross-fitting inside each resample. Without grouping, duplicates biased the bootstrap Platt slope (2.13 vs 1.50); with it, the main estimate lies inside its interval for 100% of the cohort, with median width 8.5 points;
* default threshold 0.102; operating points from the evaluated OOF Platt predictions (AUC 0.794 [0.748, 0.837], ECE 0.010, slope 1.03);
* image checks: resolution, blank, polarity, aspect ratio, and out-of-distribution distance (Mahalanobis, 32 PCs of the training CLS);
* heatmap: gradient × activation at the last block (approximate). Findings: GLoRI head, ranked by probability, with the cohort percentile;
* one-page PDF report.

The app reproduces cached CheXFound and GLoRI features (≤ 6×10⁻⁶). Timing: analysis 3.5–4.5 s and heatmap 7–9 s per image.
*Environment issues:* Gradio 4.44 needs huggingface_hub < 0.26, fastapi 0.112.2 / starlette 0.38, httpx < 0.28 and pydantic 2.10 (pinned in `app/requirements.txt`).
*Privacy:* binds to localhost by default, telemetry off, uploads deleted at the next analysis and at start. The bundle is CDSL-derived and stays local (`app/.gitignore`).

**D49 — MedGemma 2 evaluation plan (2026-12-04).** *User decisions:* test only `medgemma-2-E4B-it` (26B-A4B is not tested: about 52 GB bf16, more than the free RAM). Use all three readouts: embeddings, yes/no question scores and the zero-shot 30-day-death question. Add a Brixia-based severity score as a sensitivity substitute for GEO/OPC in F02; the locked F02 is unchanged. Companion encoder at my discretion: MedSigLIP-448 is added, since the model card recommends it for classification. Full image first; expert bbox only if MedGemma is competitive on I0. No need to notify other server users.
*Protocol:* locked in `frozen_fusion/configs/experiment.json` → `medgemma2` before any label use. It fixes the system prompt and context, 14 yes/no questions (6 Brixia zones, consolidation, GGO, effusion, edema, cardiomegaly, devices, severe, zero-shot 30-day death), the logit-difference score, deterministic decoding with thinking off, and embedding pooling (image-token mean + final token, middle and last layer). It also fixes the analysis: the same folds, probes, rules and statistics as P4.4/P4.5. `max_soft_tokens` (280 vs 1,120) and dtype are chosen in a label-free pilot, by latency and answer sanity only.
*Steps:* M0 access + environment; M1 label-free pilot (2 NIH + 20 local images); M2 extraction (detached, resumable); M3 analysis; M4 report, README, push.
*Update 2026-12-04, user go-ahead for an unattended run:* "chain the full extraction after the pilot". The pilot and I0 extraction run detached on the server (`frozen_fusion/src/run_medgemma_pilot.sh`, then `run_full_extraction.sh`); the user's PC may be off. Settings are chosen automatically by `src/medgemma_decide.py`, using only the locked label-free rules:
* *gate:* all 22 pilot images scored, scores finite, and cached vs full-forward |Δscore| < 0.05 on both NIH images. If the gate fails, MedGemma is not run;
* `max_soft_tokens`: 1,120 if the projected full I0 time is ≤ 24 h, else 280;
* *dtype:* bf16 unless fp32 ran, was faster and ≥ 40 GB RAM is free.
MedSigLIP I0 runs first. Every choice is written to `logs/medgemma2_pilot/decision.json`.
*Download:* the single-stream HF download collapsed to 1 MB/s, so it was replaced by an 8-connection range download with SHA-256 verification (`src/dl_parallel.py`). Weights are in `frozen_fusion/models/medgemma2/` (gitignored).

**D50 — MedSigLIP results; MedGemma pilot fix (2026-12-09).** Report: `frozen_fusion/reports/P4.7_medgemma_medsiglip.md`.
* *MedSigLIP-448, I0:* direct probe 0.779 [0.732, 0.823]; PCA probe 0.766. Compared with B2: +0.040, p = 0.095. Compared with CheXFound direct: −0.020, p = 0.28 (ρ 0.73). NA leak 0.66 is the lowest so far; without the conflicts, 0.821. Second-best single encoder, with little complementarity to CheXFound.
* *MedGemma pilot:* the 4 Dec chain crashed at load because the SDPA attention argument is rejected by the audio sub-model; the gate held. Fixed by removing the argument.
* *dtype:* bf16 fails the cached-vs-full gate (|Δ| 0.09–0.14) and takes 155 s per image. fp32 passes (|Δ| < 1e-5) at 54 s per image and 33 GB, so fp32 is chosen under the dtype rule.
* *Status:* pilot rerun and full I0 extraction relaunched detached (`logs/medgemma2_pilot/status.txt`). The failed run is archived in `logs/medgemma2_pilot/failed_run_20261204/`.

**D51 — MedGemma 2 results (2026-12-10).** Full I0 extraction: 1,112 images in 15.1 h (fp32, 280 soft tokens, 45.6 s/img), no failures. Analysis: `src/p4_7_medgemma.py`, report `frozen_fusion/reports/P4.7_medgemma_medsiglip.md`.
*Results:*
* best MedGemma readout (image-token mean, middle layer, direct probe): 0.746. Equal to B2 (+0.008, p = 0.79), below CheXFound (−0.053, p = 0.018); highest view leak of any encoder (0.79);
* other readouts: last layer and final token 0.67–0.74; 14 question scores 0.666 (NA leak 0.45, the lowest);
* zero-shot death logit 0.698 without fitting; in free text the model refuses to answer;
* Brixia substitute in F02: +0.022 (p = 0.085);
* F09_direct + MedGemma 0.793, + MedSigLIP 0.802, + both 0.800, all equal to F09_direct (p ≥ 0.17). Without the 19 conflicting labels, F09 + MedSigLIP reaches 0.848.
*Decisions:* per the locked rule, I1 is not run for MedGemma (not competitive on I0). The app is unchanged (CheXFound), pending the user's decision.
