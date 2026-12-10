| Model | Family | AUC [95% CI] | Within-AP AUC | ECE | E/O | Sens / Spec | NA-leak |
|---|---|---|---|---|---|---|---|
| B_single s42 | Baselines (experts) | 0.618 [0.559, 0.677] | 0.583 | 0.409 | 5.65 | 0.57 / 0.60 | 0.81 |
| B_single s123 | Baselines (experts) | 0.636 [0.580, 0.689] | 0.593 | 0.387 | 5.40 | 0.52 / 0.68 | 0.83 |
| B_single s7 | Baselines (experts) | 0.603 [0.545, 0.662] | 0.547 | 0.393 | 5.46 | 0.58 / 0.54 | 0.82 |
| B_ensemble10 s42 | Baselines (experts) | 0.650 [0.592, 0.706] | 0.610 | 0.369 | 5.19 | 0.46 / 0.67 | 0.85 |
| B_ensemble30 (3 seeds) | Baselines (experts) | 0.651 [0.594, 0.704] | 0.614 | 0.372 | 5.22 | 0.50 / 0.66 | 0.88 |
| E1b sparse head | WSP edits E1–E3 (experts) | 0.584 [0.523, 0.644] | 0.554 | 0.414 | 5.70 | 0.51 / 0.63 | 0.82 |
| E1c prior head | WSP edits E1–E3 (experts) | 0.607 [0.550, 0.665] | 0.569 | 0.401 | 5.55 | 0.56 / 0.59 | 0.81 |
| E1d bias shift | WSP edits E1–E3 (experts) | 0.618 [0.560, 0.677] | 0.584 | 0.015 | 1.16 | 0.57 / 0.63 | 0.81 |
| E3b zero-shot fusion | WSP edits E1–E3 (experts) | 0.623 [0.562, 0.680] | 0.594 | 0.408 | 5.62 | 0.54 / 0.65 | 0.81 |
| E2a WiSE-FT | WSP edits E1–E3 (experts) | 0.619 [0.558, 0.678] | 0.587 | 0.400 | 5.53 | 0.55 / 0.62 | 0.80 |
| E2b block revert | WSP edits E1–E3 (experts) | 0.598 [0.539, 0.656] | 0.577 | 0.372 | 5.22 | 0.53 / 0.58 | 0.77 |
| E2c greedy soup | WSP edits E1–E3 (experts) | 0.645 [0.586, 0.703] | 0.617 | 0.391 | 5.44 | 0.40 / 0.79 | 0.83 |
| E2c uniform soup | WSP edits E1–E3 (experts) | 0.656 [0.600, 0.709] | 0.628 | 0.382 | 5.34 | 0.57 / 0.64 | 0.84 |
| Weighted ensemble (per fold) | WSP edits E1–E3 (experts) | 0.631 [0.571, 0.685] | 0.604 | 0.016 | 1.07 | 0.56 / 0.64 | 0.85 |
| Weighted ensemble (pooled) | WSP edits E1–E3 (experts) | 0.631 [0.572, 0.686] | 0.604 | 0.015 | 1.07 | 0.56 / 0.63 | 0.84 |
| Uniform ensemble | WSP edits E1–E3 (experts) | 0.631 [0.572, 0.686] | 0.605 | 0.015 | 1.07 | 0.56 / 0.64 | 0.84 |
| E6 contrast (dev-sel.) | WSP Phase 3 (experts) | 0.604 [0.547, 0.660] | 0.555 | 0.421 | 5.77 | 0.52 / 0.60 | 0.54 |
| E7 geometry (registered) | WSP Phase 3 (experts) | 0.514 [0.450, 0.579] | 0.521 | 0.400 | 5.53 | 0.30 / 0.77 | 0.61 |
| E7_inv (fallback E6) | WSP Phase 3 (experts) | 0.611 [0.556, 0.669] | 0.580 | 0.413 | 5.68 | 0.52 / 0.65 | 0.50 |
| E8b t1 fusion* | WSP Phase 3 (experts) | 0.700 [0.649, 0.753] | 0.669 | 0.010 | 1.05 | 0.71 / 0.60 | 0.68 |
| E8b_inv t1 fusion* | WSP Phase 3 (experts) | 0.688 [0.634, 0.741] | 0.655 | 0.021 | 1.02 | 0.63 / 0.65 | 0.64 |
| Retrain std-input s42 | Retrain, standardised input | 0.716 [0.667, 0.767] | 0.666 | 0.367 | 5.16 | 0.65 / 0.66 | 0.70 |
| Retrain std-input s123 | Retrain, standardised input | 0.728 [0.676, 0.776] | 0.702 | 0.344 | 4.90 | 0.65 / 0.68 | 0.74 |
| Retrain std-input s7 | Retrain, standardised input | 0.734 [0.677, 0.787] | 0.691 | 0.361 | 5.10 | 0.67 / 0.68 | 0.73 |
| Retrain std-input ens10 s42 | Retrain, standardised input | 0.718 [0.665, 0.771] | 0.663 | 0.340 | 4.86 | 0.60 / 0.70 | 0.73 |
| Retrain std-input ens30 (3 seeds) | Retrain, standardised input | 0.739 [0.686, 0.791] | 0.698 | 0.338 | 4.83 | 0.76 / 0.62 | 0.76 |
| SAM-bbox B_single | SAM bbox | 0.574 [0.512, 0.637] | 0.509 | 0.406 | 5.61 | 0.46 / 0.66 | 0.84 |
| SAM-bbox B_ensemble10 | SAM bbox | 0.594 [0.531, 0.656] | 0.541 | 0.394 | 5.47 | 0.55 / 0.56 | 0.83 |
| SAM-bbox E1d bias shift | SAM bbox | 0.574 [0.512, 0.636] | 0.509 | 0.017 | 1.13 | 0.44 / 0.67 | 0.84 |
| SAM-bbox E2c uniform soup | SAM bbox | 0.582 [0.524, 0.643] | 0.505 | 0.372 | 5.22 | 0.32 / 0.78 | 0.88 |
| SAM-bbox Weighted ensemble (per fold) | SAM bbox | 0.582 [0.519, 0.642] | 0.511 | 0.016 | 1.02 | 0.50 / 0.65 | 0.88 |
| SAM-mask B_single | SAM mask | 0.587 [0.531, 0.647] | 0.529 | 0.349 | 4.91 | 0.30 / 0.78 | 0.79 |
| SAM-mask B_ensemble10 | SAM mask | 0.620 [0.562, 0.680] | 0.557 | 0.418 | 5.74 | 0.46 / 0.63 | 0.87 |
| SAM-mask E1d bias shift | SAM mask | 0.587 [0.531, 0.648] | 0.529 | 0.030 | 0.95 | 0.27 / 0.80 | 0.79 |
| SAM-mask E2c uniform soup | SAM mask | 0.603 [0.545, 0.663] | 0.534 | 0.409 | 5.64 | 0.46 / 0.64 | 0.87 |
| SAM-mask Weighted ensemble (per fold) | SAM mask | 0.588 [0.529, 0.648] | 0.517 | 0.024 | 1.01 | 0.52 / 0.62 | 0.82 |
| Metadata only (view, scanner, modality) | Reference | 0.629 [0.576, 0.684] | 0.569 | 0.006 | 1.00 | 0.64 / 0.47 | 0.94 |
| XRV-6 scores, full image | Phase 4 frozen XRV + ridge (locked 1-SE) | 0.678 [0.625, 0.731] | 0.681 | 0.014 | 1.00 | 0.56 / 0.72 | 0.71 |
| XRV-18 scores, full image | Phase 4 frozen XRV + ridge (locked 1-SE) | 0.694 [0.641, 0.743] | 0.700 | 0.019 | 1.00 | 0.57 / 0.69 | 0.74 |
| XRV-6 scores, expert bbox | Phase 4 frozen XRV + ridge (locked 1-SE) | 0.653 [0.597, 0.706] | 0.655 | 0.009 | 1.01 | 0.74 / 0.44 | 0.77 |
| XRV-18 scores, expert bbox | Phase 4 frozen XRV + ridge (locked 1-SE) | 0.649 [0.594, 0.704] | 0.655 | 0.017 | 1.00 | 0.61 / 0.57 | 0.76 |
| XRV-6 scores, SAM bbox | Phase 4 frozen XRV + ridge (locked 1-SE) | 0.657 [0.602, 0.712] | 0.637 | 0.009 | 1.01 | 0.70 / 0.46 | 0.64 |
| XRV-18 scores, SAM bbox | Phase 4 frozen XRV + ridge (locked 1-SE) | 0.677 [0.623, 0.729] | 0.651 | 0.018 | 1.00 | 0.63 / 0.57 | 0.74 |
| XRV-6 scores, SAM mask | Phase 4 frozen XRV + ridge (locked 1-SE) | 0.605 [0.551, 0.657] | 0.563 | 0.000 | 0.99 | 0.77 / 0.38 | 0.82 |
| XRV-18 scores, SAM mask | Phase 4 frozen XRV + ridge (locked 1-SE) | 0.607 [0.550, 0.665] | 0.559 | 0.001 | 1.00 | 0.33 / 0.71 | 0.88 |
| Retrain std-input ens30, dev-Platt | Retrain, standardised input | 0.739 [0.687, 0.784] | 0.698 | 0.022 | 1.07 | 0.77 / 0.61 | 0.76 |
| XRV-6 scores, full image (best C) | Phase 4 sensitivity A (best C) | 0.688 [0.634, 0.739] | 0.686 | 0.015 | 1.00 | 0.49 / 0.74 | 0.74 |
| XRV-18 scores, full image (best C) | Phase 4 sensitivity A (best C) | 0.697 [0.645, 0.747] | 0.695 | 0.006 | 0.99 | 0.57 / 0.69 | 0.76 |
| XRV-6 scores, expert bbox (best C) | Phase 4 sensitivity A (best C) | 0.659 [0.603, 0.712] | 0.635 | 0.011 | 1.00 | 0.62 / 0.56 | 0.77 |
| XRV-18 scores, expert bbox (best C) | Phase 4 sensitivity A (best C) | 0.650 [0.596, 0.700] | 0.645 | 0.008 | 1.00 | 0.68 / 0.52 | 0.79 |
| XRV-6 scores, SAM bbox (best C) | Phase 4 sensitivity A (best C) | 0.674 [0.618, 0.726] | 0.649 | 0.003 | 1.01 | 0.63 / 0.57 | 0.68 |
| XRV-18 scores, SAM bbox (best C) | Phase 4 sensitivity A (best C) | 0.679 [0.626, 0.728] | 0.656 | 0.010 | 1.01 | 0.66 / 0.56 | 0.76 |
| XRV-6 scores, SAM mask (best C) | Phase 4 sensitivity A (best C) | 0.629 [0.576, 0.679] | 0.587 | 0.003 | 1.00 | 0.74 / 0.48 | 0.83 |
| XRV-18 scores, SAM mask (best C) | Phase 4 sensitivity A (best C) | 0.607 [0.547, 0.661] | 0.569 | 0.010 | 1.00 | 0.67 / 0.50 | 0.80 |
| XRV-6 scores, full image (padded) | Phase 4 sensitivity B (pad to square) | 0.667 [0.612, 0.718] | 0.660 | 0.009 | 1.00 | 0.53 / 0.72 | 0.74 |
| XRV-18 scores, full image (padded) | Phase 4 sensitivity B (pad to square) | 0.680 [0.628, 0.729] | 0.679 | 0.014 | 1.00 | 0.70 / 0.57 | 0.74 |
| XRV-6 scores, expert bbox (padded) | Phase 4 sensitivity B (pad to square) | 0.682 [0.627, 0.734] | 0.674 | 0.017 | 1.00 | 0.48 / 0.76 | 0.77 |
| XRV-18 scores, expert bbox (padded) | Phase 4 sensitivity B (pad to square) | 0.671 [0.616, 0.723] | 0.660 | 0.008 | 1.00 | 0.48 / 0.73 | 0.75 |
| XRV-6 scores, SAM bbox (padded) | Phase 4 sensitivity B (pad to square) | 0.638 [0.582, 0.691] | 0.604 | 0.008 | 1.00 | 0.68 / 0.51 | 0.72 |
| XRV-18 scores, SAM bbox (padded) | Phase 4 sensitivity B (pad to square) | 0.650 [0.597, 0.704] | 0.611 | 0.011 | 1.00 | 0.65 / 0.50 | 0.80 |
| XRV-6 scores, SAM mask (padded) | Phase 4 sensitivity B (pad to square) | 0.601 [0.544, 0.660] | 0.529 | 0.006 | 1.00 | 0.68 / 0.48 | 0.86 |
| XRV-18 scores, SAM mask (padded) | Phase 4 sensitivity B (pad to square) | 0.609 [0.546, 0.669] | 0.518 | 0.020 | 1.00 | 0.50 / 0.65 | 0.78 |
| CheXFound CLS pca probe, full image | Phase 4 embedding probes (F04) | 0.756 [0.712, 0.797] | 0.724 | 0.014 | 0.99 | 0.67 / 0.70 | 0.73 |
| CheXFound CLS pca probe, full image (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.766 [0.720, 0.812] | 0.745 | 0.015 | 0.97 | 0.71 / 0.72 | 0.71 |
| CheXFound CLS direct probe, full image | Phase 4 embedding probes (F04) | 0.799 [0.756, 0.840] | 0.781 | 0.024 | 0.96 | 0.72 / 0.72 | 0.76 |
| CheXFound CLS direct probe, full image (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.786 [0.740, 0.831] | 0.768 | 0.021 | 0.89 | 0.67 / 0.76 | 0.69 |
| CheXFound CLS pca probe, expert bbox | Phase 4 embedding probes (F04) | 0.751 [0.701, 0.798] | 0.734 | 0.003 | 0.97 | 0.76 / 0.61 | 0.70 |
| CheXFound CLS pca probe, expert bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.749 [0.701, 0.796] | 0.729 | 0.012 | 0.97 | 0.78 / 0.57 | 0.68 |
| CheXFound CLS direct probe, expert bbox | Phase 4 embedding probes (F04) | 0.794 [0.748, 0.835] | 0.770 | 0.024 | 0.97 | 0.79 / 0.64 | 0.74 |
| CheXFound CLS direct probe, expert bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.787 [0.737, 0.832] | 0.770 | 0.014 | 0.90 | 0.81 / 0.61 | 0.69 |
| CheXFound CLS pca probe, SAM bbox | Phase 4 embedding probes (F04) | 0.731 [0.680, 0.779] | 0.697 | 0.011 | 0.96 | 0.77 / 0.55 | 0.71 |
| CheXFound CLS pca probe, SAM bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.734 [0.682, 0.781] | 0.711 | 0.014 | 0.96 | 0.79 / 0.56 | 0.71 |
| CheXFound CLS direct probe, SAM bbox | Phase 4 embedding probes (F04) | 0.792 [0.747, 0.835] | 0.771 | 0.031 | 0.98 | 0.70 / 0.76 | 0.74 |
| CheXFound CLS direct probe, SAM bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.794 [0.744, 0.838] | 0.777 | 0.030 | 0.95 | 0.69 / 0.75 | 0.71 |
| CheXFound CLS pca probe, SAM mask | Phase 4 embedding probes (F04) | 0.691 [0.632, 0.747] | 0.647 | 0.010 | 0.97 | 0.59 / 0.66 | 0.72 |
| CheXFound CLS pca probe, SAM mask (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.730 [0.678, 0.778] | 0.699 | 0.008 | 0.96 | 0.70 / 0.62 | 0.73 |
| CheXFound CLS direct probe, SAM mask | Phase 4 embedding probes (F04) | 0.751 [0.700, 0.797] | 0.725 | 0.018 | 0.98 | 0.70 / 0.64 | 0.74 |
| CheXFound CLS direct probe, SAM mask (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.751 [0.700, 0.797] | 0.725 | 0.018 | 0.98 | 0.70 / 0.64 | 0.74 |
| CheXFound patch-mean pca probe, full image | Phase 4 embedding probes (F04) | 0.771 [0.724, 0.815] | 0.764 | 0.023 | 0.98 | 0.71 / 0.71 | 0.79 |
| CheXFound patch-mean pca probe, full image (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.787 [0.741, 0.830] | 0.768 | 0.010 | 1.00 | 0.72 / 0.72 | 0.76 |
| CheXFound patch-mean pca probe, expert bbox | Phase 4 embedding probes (F04) | 0.728 [0.680, 0.776] | 0.693 | 0.006 | 0.98 | 0.72 / 0.61 | 0.79 |
| CheXFound patch-mean pca probe, expert bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.766 [0.719, 0.809] | 0.742 | 0.005 | 1.00 | 0.67 / 0.69 | 0.74 |
| CheXFound patch-mean pca probe, SAM bbox | Phase 4 embedding probes (F04) | 0.748 [0.697, 0.793] | 0.724 | 0.027 | 0.98 | 0.80 / 0.54 | 0.70 |
| CheXFound patch-mean pca probe, SAM bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.751 [0.699, 0.798] | 0.727 | 0.019 | 0.98 | 0.79 / 0.53 | 0.71 |
| CheXFound patch-mean pca probe, SAM mask | Phase 4 embedding probes (F04) | 0.629 [0.570, 0.687] | 0.568 | 0.015 | 1.00 | 0.36 / 0.80 | 0.64 |
| CheXFound patch-mean pca probe, SAM mask (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.687 [0.631, 0.740] | 0.652 | 0.005 | 0.99 | 0.69 / 0.53 | 0.72 |
| GLoRI 40 pathology scores pca probe, full image | Phase 4 GLoRI pathology scores (sensitivity) | 0.740 [0.690, 0.788] | 0.725 | 0.013 | 0.98 | 0.77 / 0.55 | 0.67 |
| GLoRI 40 pathology scores pca probe, full image (best C) | Phase 4 GLoRI pathology scores (sensitivity) | 0.739 [0.685, 0.789] | 0.731 | 0.016 | 1.00 | 0.69 / 0.74 | 0.66 |
| GLoRI 40 pathology scores direct probe, full image | Phase 4 GLoRI pathology scores (sensitivity) | 0.726 [0.667, 0.778] | 0.696 | 0.022 | 0.99 | 0.68 / 0.65 | 0.69 |
| GLoRI 40 pathology scores direct probe, full image (best C) | Phase 4 GLoRI pathology scores (sensitivity) | 0.743 [0.689, 0.792] | 0.725 | 0.020 | 1.00 | 0.59 / 0.74 | 0.68 |
| GLoRI 40 pathology scores pca probe, expert bbox | Phase 4 GLoRI pathology scores (sensitivity) | 0.750 [0.698, 0.799] | 0.739 | 0.024 | 0.98 | 0.72 / 0.68 | 0.64 |
| GLoRI 40 pathology scores pca probe, expert bbox (best C) | Phase 4 GLoRI pathology scores (sensitivity) | 0.737 [0.683, 0.786] | 0.723 | 0.014 | 0.99 | 0.72 / 0.67 | 0.65 |
| GLoRI 40 pathology scores direct probe, expert bbox | Phase 4 GLoRI pathology scores (sensitivity) | 0.749 [0.697, 0.797] | 0.732 | 0.022 | 0.98 | 0.63 / 0.72 | 0.68 |
| GLoRI 40 pathology scores direct probe, expert bbox (best C) | Phase 4 GLoRI pathology scores (sensitivity) | 0.743 [0.688, 0.794] | 0.726 | 0.020 | 0.97 | 0.61 / 0.73 | 0.68 |
| GLoRI 40 pathology scores pca probe, SAM bbox | Phase 4 GLoRI pathology scores (sensitivity) | 0.667 [0.609, 0.724] | 0.669 | 0.009 | 0.99 | 0.56 / 0.77 | 0.63 |
| GLoRI 40 pathology scores pca probe, SAM bbox (best C) | Phase 4 GLoRI pathology scores (sensitivity) | 0.730 [0.677, 0.778] | 0.725 | 0.012 | 0.99 | 0.63 / 0.72 | 0.65 |
| GLoRI 40 pathology scores direct probe, SAM bbox | Phase 4 GLoRI pathology scores (sensitivity) | 0.704 [0.648, 0.755] | 0.699 | 0.014 | 0.99 | 0.48 / 0.78 | 0.62 |
| GLoRI 40 pathology scores direct probe, SAM bbox (best C) | Phase 4 GLoRI pathology scores (sensitivity) | 0.729 [0.673, 0.780] | 0.729 | 0.027 | 0.98 | 0.62 / 0.74 | 0.62 |
| GLoRI 40 pathology scores pca probe, SAM mask | Phase 4 GLoRI pathology scores (sensitivity) | 0.624 [0.567, 0.678] | 0.610 | 0.001 | 1.01 | 0.68 / 0.49 | 0.63 |
| GLoRI 40 pathology scores pca probe, SAM mask (best C) | Phase 4 GLoRI pathology scores (sensitivity) | 0.640 [0.586, 0.695] | 0.632 | 0.007 | 1.00 | 0.61 / 0.60 | 0.63 |
| GLoRI 40 pathology scores direct probe, SAM mask | Phase 4 GLoRI pathology scores (sensitivity) | 0.647 [0.591, 0.701] | 0.630 | 0.012 | 1.01 | 0.79 / 0.38 | 0.64 |
| GLoRI 40 pathology scores direct probe, SAM mask (best C) | Phase 4 GLoRI pathology scores (sensitivity) | 0.668 [0.614, 0.719] | 0.634 | 0.015 | 1.00 | 0.62 / 0.64 | 0.66 |
| MedSigLIP-448 pca probe, full image | Phase 4 MedSigLIP probes (D49) | 0.766 [0.713, 0.814] | 0.727 | 0.022 | 0.99 | 0.69 / 0.68 | 0.67 |
| MedSigLIP-448 pca probe, full image (best C) | Phase 4 MedSigLIP probes (D49), best C | 0.773 [0.724, 0.819] | 0.740 | 0.010 | 0.99 | 0.68 / 0.70 | 0.69 |
| MedSigLIP-448 direct probe, full image | Phase 4 MedSigLIP probes (D49) | 0.779 [0.732, 0.823] | 0.752 | 0.013 | 0.99 | 0.67 / 0.70 | 0.66 |
| MedSigLIP-448 direct probe, full image (best C) | Phase 4 MedSigLIP probes (D49), best C | 0.779 [0.732, 0.823] | 0.752 | 0.013 | 0.99 | 0.67 / 0.70 | 0.66 |
| MoCo (CovidPrognosis) pca probe, full image | Phase 4 embedding probes (F04) | 0.781 [0.736, 0.822] | 0.748 | 0.015 | 0.98 | 0.64 / 0.71 | 0.74 |
| MoCo (CovidPrognosis) pca probe, full image (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.769 [0.724, 0.812] | 0.732 | 0.016 | 1.00 | 0.63 / 0.70 | 0.73 |
| MoCo (CovidPrognosis) direct probe, full image | Phase 4 embedding probes (F04) | 0.793 [0.748, 0.834] | 0.763 | 0.017 | 0.97 | 0.74 / 0.70 | 0.72 |
| MoCo (CovidPrognosis) direct probe, full image (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.793 [0.748, 0.834] | 0.763 | 0.017 | 0.97 | 0.74 / 0.70 | 0.72 |
| MoCo (CovidPrognosis) pca probe, expert bbox | Phase 4 embedding probes (F04) | 0.690 [0.634, 0.742] | 0.678 | 0.009 | 0.98 | 0.70 / 0.57 | 0.67 |
| MoCo (CovidPrognosis) pca probe, expert bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.722 [0.672, 0.769] | 0.705 | 0.016 | 0.96 | 0.64 / 0.69 | 0.70 |
| MoCo (CovidPrognosis) direct probe, expert bbox | Phase 4 embedding probes (F04) | 0.743 [0.694, 0.790] | 0.724 | 0.014 | 0.98 | 0.73 / 0.62 | 0.70 |
| MoCo (CovidPrognosis) direct probe, expert bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.743 [0.694, 0.790] | 0.724 | 0.014 | 0.98 | 0.73 / 0.62 | 0.70 |
| MoCo (CovidPrognosis) pca probe, SAM bbox | Phase 4 embedding probes (F04) | 0.635 [0.577, 0.691] | 0.620 | 0.012 | 0.98 | 0.60 / 0.64 | 0.57 |
| MoCo (CovidPrognosis) pca probe, SAM bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.650 [0.593, 0.705] | 0.652 | 0.005 | 0.99 | 0.72 / 0.46 | 0.62 |
| MoCo (CovidPrognosis) direct probe, SAM bbox | Phase 4 embedding probes (F04) | 0.650 [0.597, 0.704] | 0.645 | 0.018 | 0.99 | 0.69 / 0.50 | 0.57 |
| MoCo (CovidPrognosis) direct probe, SAM bbox (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.671 [0.618, 0.724] | 0.663 | 0.013 | 0.99 | 0.69 / 0.52 | 0.59 |
| MoCo (CovidPrognosis) pca probe, SAM mask | Phase 4 embedding probes (F04) | 0.575 [0.513, 0.636] | 0.584 | 0.009 | 1.00 | 0.83 / 0.17 | 0.52 |
| MoCo (CovidPrognosis) pca probe, SAM mask (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.590 [0.529, 0.654] | 0.593 | 0.007 | 0.99 | 0.53 / 0.62 | 0.50 |
| MoCo (CovidPrognosis) direct probe, SAM mask | Phase 4 embedding probes (F04) | 0.611 [0.544, 0.675] | 0.578 | 0.016 | 0.99 | 0.31 / 0.79 | 0.54 |
| MoCo (CovidPrognosis) direct probe, SAM mask (best C) | Phase 4 embedding probes (F04), sensitivity A | 0.639 [0.581, 0.701] | 0.615 | 0.015 | 0.99 | 0.46 / 0.68 | 0.54 |
| CXR-3 score alone (F01), full image | Phase 4 feature fusion (F01/F03/F05–F07) | 0.549 [0.491, 0.605] | 0.522 | 0.002 | 0.99 | 0.73 / 0.34 | 0.60 |
| CXR-3 score alone (F01), full image (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.558 [0.499, 0.618] | 0.535 | 0.003 | 0.99 | 0.79 / 0.30 | 0.62 |
| XRV-18 + CXR-3 (F03), full image | Phase 4 feature fusion (F01/F03/F05–F07) | 0.696 [0.643, 0.746] | 0.702 | 0.019 | 1.00 | 0.57 / 0.69 | 0.74 |
| XRV-18 + CXR-3 (F03), full image (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.699 [0.647, 0.750] | 0.698 | 0.007 | 0.99 | 0.52 / 0.71 | 0.76 |
| MoCo + CheXFound PCA fusion (F05), full image | Phase 4 feature fusion (F01/F03/F05–F07) | 0.753 [0.706, 0.797] | 0.710 | 0.011 | 0.96 | 0.58 / 0.72 | 0.72 |
| MoCo + CheXFound PCA fusion (F05), full image (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.775 [0.732, 0.819] | 0.745 | 0.013 | 1.00 | 0.62 / 0.75 | 0.71 |
| F05, block-weighted, full image | Phase 4 feature fusion (F01/F03/F05–F07) | 0.752 [0.704, 0.796] | 0.709 | 0.005 | 0.96 | 0.59 / 0.70 | 0.71 |
| F05, block-weighted, full image (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.776 [0.733, 0.818] | 0.747 | 0.009 | 1.00 | 0.67 / 0.73 | 0.71 |
| XRV-6 + MoCo + CheXFound PCA fusion (F06), full image | Phase 4 feature fusion (F01/F03/F05–F07) | 0.749 [0.700, 0.795] | 0.721 | 0.017 | 0.98 | 0.67 / 0.71 | 0.75 |
| XRV-6 + MoCo + CheXFound PCA fusion (F06), full image (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.767 [0.720, 0.809] | 0.751 | 0.011 | 0.98 | 0.68 / 0.73 | 0.73 |
| F06, block-weighted, full image | Phase 4 feature fusion (F01/F03/F05–F07) | 0.732 [0.680, 0.777] | 0.701 | 0.003 | 0.99 | 0.59 / 0.70 | 0.76 |
| F06, block-weighted, full image (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.769 [0.722, 0.811] | 0.743 | 0.011 | 1.01 | 0.69 / 0.70 | 0.73 |
| F06 without MoCo (F07), full image | Phase 4 feature fusion (F01/F03/F05–F07) | 0.722 [0.673, 0.768] | 0.727 | 0.026 | 0.98 | 0.68 / 0.67 | 0.77 |
| F06 without MoCo (F07), full image (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.765 [0.719, 0.808] | 0.752 | 0.006 | 0.99 | 0.74 / 0.64 | 0.73 |
| F06 without CheXFound (F07), full image | Phase 4 feature fusion (F01/F03/F05–F07) | 0.766 [0.718, 0.809] | 0.739 | 0.021 | 1.00 | 0.72 / 0.66 | 0.74 |
| F06 without CheXFound (F07), full image (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.762 [0.716, 0.806] | 0.732 | 0.016 | 1.00 | 0.65 / 0.68 | 0.74 |
| F06 + GLoRI scores, full image | Phase 4 fusion, GLoRI sensitivity | 0.752 [0.704, 0.795] | 0.724 | 0.009 | 0.99 | 0.59 / 0.73 | 0.75 |
| F06 + GLoRI scores, full image (best C) | Phase 4 fusion, GLoRI sensitivity | 0.786 [0.741, 0.826] | 0.754 | 0.011 | 0.99 | 0.63 / 0.75 | 0.72 |
| Late fusion, PCA heads (F09), full image | Phase 4 late fusion (F09) | 0.790 [0.747, 0.831] | 0.767 | 0.018 | 1.01 | 0.66 / 0.72 | 0.77 |
| Late fusion, direct heads (F09), full image | Phase 4 late fusion (F09) | 0.800 [0.757, 0.840] | 0.780 | 0.018 | 1.03 | 0.68 / 0.75 | 0.75 |
| Late fusion + GLoRI head, full image | Phase 4 fusion, GLoRI sensitivity | 0.797 [0.752, 0.836] | 0.772 | 0.015 | 1.01 | 0.72 / 0.66 | 0.76 |
| CXR-3 score alone (F01), expert bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.549 [0.483, 0.609] | 0.506 | 0.001 | 0.99 | 0.78 / 0.27 | 0.72 |
| CXR-3 score alone (F01), expert bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.557 [0.492, 0.621] | 0.501 | 0.003 | 0.99 | 0.58 / 0.45 | 0.82 |
| XRV-18 + CXR-3 (F03), expert bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.639 [0.581, 0.695] | 0.626 | 0.004 | 0.99 | 0.63 / 0.55 | 0.77 |
| XRV-18 + CXR-3 (F03), expert bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.656 [0.598, 0.713] | 0.649 | 0.011 | 1.00 | 0.61 / 0.57 | 0.78 |
| MoCo + CheXFound PCA fusion (F05), expert bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.751 [0.702, 0.800] | 0.719 | 0.015 | 0.99 | 0.77 / 0.63 | 0.72 |
| MoCo + CheXFound PCA fusion (F05), expert bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.773 [0.728, 0.815] | 0.749 | 0.006 | 0.98 | 0.74 / 0.66 | 0.69 |
| F05, block-weighted, expert bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.753 [0.705, 0.800] | 0.721 | 0.016 | 0.99 | 0.78 / 0.63 | 0.72 |
| F05, block-weighted, expert bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.774 [0.729, 0.817] | 0.748 | 0.008 | 0.99 | 0.79 / 0.61 | 0.70 |
| XRV-6 + MoCo + CheXFound PCA fusion (F06), expert bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.744 [0.694, 0.792] | 0.723 | 0.019 | 1.00 | 0.74 / 0.60 | 0.76 |
| XRV-6 + MoCo + CheXFound PCA fusion (F06), expert bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.763 [0.717, 0.807] | 0.734 | 0.006 | 0.99 | 0.68 / 0.63 | 0.70 |
| F06, block-weighted, expert bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.742 [0.692, 0.791] | 0.718 | 0.017 | 1.00 | 0.64 / 0.67 | 0.76 |
| F06, block-weighted, expert bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.752 [0.704, 0.796] | 0.724 | 0.013 | 0.98 | 0.72 / 0.65 | 0.69 |
| F06 without MoCo (F07), expert bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.751 [0.703, 0.800] | 0.730 | 0.019 | 1.00 | 0.77 / 0.61 | 0.70 |
| F06 without MoCo (F07), expert bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.745 [0.697, 0.791] | 0.729 | 0.012 | 0.97 | 0.73 / 0.62 | 0.69 |
| F06 without CheXFound (F07), expert bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.691 [0.638, 0.742] | 0.681 | 0.023 | 1.00 | 0.66 / 0.63 | 0.76 |
| F06 without CheXFound (F07), expert bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.713 [0.663, 0.761] | 0.692 | 0.013 | 0.97 | 0.71 / 0.60 | 0.71 |
| F06 + GLoRI scores, expert bbox | Phase 4 fusion, GLoRI sensitivity | 0.734 [0.679, 0.783] | 0.711 | 0.018 | 0.99 | 0.71 / 0.69 | 0.68 |
| F06 + GLoRI scores, expert bbox (best C) | Phase 4 fusion, GLoRI sensitivity | 0.782 [0.734, 0.826] | 0.753 | 0.006 | 0.99 | 0.71 / 0.68 | 0.69 |
| Late fusion, PCA heads (F09), expert bbox | Phase 4 late fusion (F09) | 0.738 [0.688, 0.787] | 0.718 | 0.009 | 1.01 | 0.76 / 0.56 | 0.72 |
| Late fusion, direct heads (F09), expert bbox | Phase 4 late fusion (F09) | 0.788 [0.743, 0.829] | 0.762 | 0.022 | 1.06 | 0.77 / 0.64 | 0.75 |
| Late fusion + GLoRI head, expert bbox | Phase 4 fusion, GLoRI sensitivity | 0.760 [0.706, 0.812] | 0.746 | 0.014 | 1.01 | 0.65 / 0.70 | 0.69 |
| CXR-3 score alone (F01), SAM bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.513 [0.452, 0.573] | 0.503 | 0.000 | 1.00 | 0.94 / 0.04 | 0.69 |
| CXR-3 score alone (F01), SAM bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.516 [0.455, 0.574] | 0.492 | 0.004 | 0.99 | 0.63 / 0.38 | 0.78 |
| XRV-18 + CXR-3 (F03), SAM bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.687 [0.632, 0.738] | 0.664 | 0.013 | 1.00 | 0.69 / 0.53 | 0.77 |
| XRV-18 + CXR-3 (F03), SAM bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.674 [0.619, 0.726] | 0.646 | 0.004 | 1.01 | 0.66 / 0.54 | 0.75 |
| MoCo + CheXFound PCA fusion (F05), SAM bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.696 [0.642, 0.747] | 0.669 | 0.022 | 0.98 | 0.76 / 0.54 | 0.73 |
| MoCo + CheXFound PCA fusion (F05), SAM bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.736 [0.687, 0.780] | 0.717 | 0.017 | 0.98 | 0.74 / 0.59 | 0.69 |
| F05, block-weighted, SAM bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.697 [0.643, 0.747] | 0.665 | 0.013 | 0.98 | 0.77 / 0.50 | 0.73 |
| F05, block-weighted, SAM bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.738 [0.691, 0.781] | 0.721 | 0.015 | 0.98 | 0.81 / 0.51 | 0.69 |
| XRV-6 + MoCo + CheXFound PCA fusion (F06), SAM bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.681 [0.627, 0.733] | 0.665 | 0.014 | 0.97 | 0.66 / 0.58 | 0.68 |
| XRV-6 + MoCo + CheXFound PCA fusion (F06), SAM bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.744 [0.696, 0.789] | 0.736 | 0.015 | 0.97 | 0.73 / 0.67 | 0.68 |
| F06, block-weighted, SAM bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.725 [0.670, 0.772] | 0.695 | 0.015 | 0.98 | 0.70 / 0.62 | 0.72 |
| F06, block-weighted, SAM bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.746 [0.697, 0.791] | 0.735 | 0.006 | 0.99 | 0.64 / 0.69 | 0.67 |
| F06 without MoCo (F07), SAM bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.736 [0.686, 0.782] | 0.703 | 0.009 | 0.96 | 0.74 / 0.57 | 0.71 |
| F06 without MoCo (F07), SAM bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.758 [0.711, 0.801] | 0.742 | 0.013 | 0.97 | 0.78 / 0.59 | 0.69 |
| F06 without CheXFound (F07), SAM bbox | Phase 4 feature fusion (F01/F03/F05–F07) | 0.682 [0.625, 0.736] | 0.667 | 0.016 | 1.00 | 0.72 / 0.45 | 0.62 |
| F06 without CheXFound (F07), SAM bbox (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.689 [0.633, 0.741] | 0.678 | 0.013 | 1.00 | 0.74 / 0.47 | 0.63 |
| F06 + GLoRI scores, SAM bbox | Phase 4 fusion, GLoRI sensitivity | 0.703 [0.646, 0.755] | 0.692 | 0.022 | 0.98 | 0.69 / 0.54 | 0.68 |
| F06 + GLoRI scores, SAM bbox (best C) | Phase 4 fusion, GLoRI sensitivity | 0.749 [0.700, 0.795] | 0.735 | 0.018 | 0.99 | 0.64 / 0.70 | 0.69 |
| Late fusion, PCA heads (F09), SAM bbox | Phase 4 late fusion (F09) | 0.728 [0.675, 0.776] | 0.691 | 0.017 | 0.99 | 0.84 / 0.46 | 0.69 |
| Late fusion, direct heads (F09), SAM bbox | Phase 4 late fusion (F09) | 0.782 [0.733, 0.826] | 0.759 | 0.024 | 0.99 | 0.68 / 0.74 | 0.74 |
| Late fusion + GLoRI head, SAM bbox | Phase 4 fusion, GLoRI sensitivity | 0.733 [0.681, 0.779] | 0.704 | 0.014 | 1.00 | 0.79 / 0.52 | 0.69 |
| CXR-3 score alone (F01), SAM mask | Phase 4 feature fusion (F01/F03/F05–F07) | 0.500 [0.441, 0.559] | 0.542 | 0.000 | 1.00 | 1.00 / 0.00 | 0.36 |
| CXR-3 score alone (F01), SAM mask (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.500 [0.441, 0.559] | 0.542 | 0.000 | 1.00 | 1.00 / 0.00 | 0.36 |
| XRV-18 + CXR-3 (F03), SAM mask | Phase 4 feature fusion (F01/F03/F05–F07) | 0.616 [0.557, 0.671] | 0.575 | 0.001 | 1.00 | 0.41 / 0.68 | 0.83 |
| XRV-18 + CXR-3 (F03), SAM mask (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.642 [0.583, 0.697] | 0.608 | 0.001 | 1.00 | 0.59 / 0.59 | 0.76 |
| MoCo + CheXFound PCA fusion (F05), SAM mask | Phase 4 feature fusion (F01/F03/F05–F07) | 0.685 [0.629, 0.740] | 0.649 | 0.005 | 0.98 | 0.60 / 0.66 | 0.69 |
| MoCo + CheXFound PCA fusion (F05), SAM mask (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.707 [0.648, 0.761] | 0.675 | 0.009 | 0.98 | 0.62 / 0.64 | 0.68 |
| F05, block-weighted, SAM mask | Phase 4 feature fusion (F01/F03/F05–F07) | 0.657 [0.599, 0.714] | 0.605 | 0.005 | 0.98 | 0.62 / 0.54 | 0.68 |
| F05, block-weighted, SAM mask (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.716 [0.662, 0.768] | 0.686 | 0.006 | 0.97 | 0.55 / 0.72 | 0.70 |
| XRV-6 + MoCo + CheXFound PCA fusion (F06), SAM mask | Phase 4 feature fusion (F01/F03/F05–F07) | 0.675 [0.618, 0.729] | 0.642 | 0.016 | 0.98 | 0.69 / 0.57 | 0.70 |
| XRV-6 + MoCo + CheXFound PCA fusion (F06), SAM mask (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.705 [0.648, 0.759] | 0.681 | 0.008 | 0.98 | 0.64 / 0.67 | 0.68 |
| F06, block-weighted, SAM mask | Phase 4 feature fusion (F01/F03/F05–F07) | 0.681 [0.625, 0.734] | 0.653 | 0.013 | 0.98 | 0.71 / 0.58 | 0.69 |
| F06, block-weighted, SAM mask (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.706 [0.650, 0.760] | 0.679 | 0.022 | 0.98 | 0.60 / 0.70 | 0.70 |
| F06 without MoCo (F07), SAM mask | Phase 4 feature fusion (F01/F03/F05–F07) | 0.679 [0.622, 0.731] | 0.647 | 0.006 | 0.98 | 0.70 / 0.50 | 0.73 |
| F06 without MoCo (F07), SAM mask (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.729 [0.678, 0.778] | 0.704 | 0.017 | 0.97 | 0.55 / 0.70 | 0.72 |
| F06 without CheXFound (F07), SAM mask | Phase 4 feature fusion (F01/F03/F05–F07) | 0.623 [0.564, 0.681] | 0.608 | 0.012 | 0.99 | 0.68 / 0.50 | 0.68 |
| F06 without CheXFound (F07), SAM mask (best C) | Phase 4 feature fusion (F01/F03/F05–F07) | 0.629 [0.575, 0.684] | 0.604 | 0.016 | 1.02 | 0.70 / 0.49 | 0.67 |
| F06 + GLoRI scores, SAM mask | Phase 4 fusion, GLoRI sensitivity | 0.679 [0.622, 0.733] | 0.658 | 0.013 | 0.98 | 0.65 / 0.58 | 0.71 |
| F06 + GLoRI scores, SAM mask (best C) | Phase 4 fusion, GLoRI sensitivity | 0.702 [0.644, 0.757] | 0.683 | 0.017 | 0.98 | 0.62 / 0.69 | 0.71 |
| Late fusion, PCA heads (F09), SAM mask | Phase 4 late fusion (F09) | 0.655 [0.594, 0.714] | 0.608 | 0.015 | 0.99 | 0.62 / 0.54 | 0.71 |
| Late fusion, direct heads (F09), SAM mask | Phase 4 late fusion (F09) | 0.731 [0.675, 0.780] | 0.699 | 0.025 | 0.99 | 0.74 / 0.63 | 0.74 |
| Late fusion + GLoRI head, SAM mask | Phase 4 fusion, GLoRI sensitivity | 0.661 [0.601, 0.718] | 0.621 | 0.014 | 0.99 | 0.83 / 0.33 | 0.71 |
| MedGemma image tokens, mid layer pca probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.737 [0.684, 0.784] | 0.713 | 0.009 | 0.98 | 0.61 / 0.72 | 0.71 |
| MedGemma image tokens, mid layer pca probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.737 [0.684, 0.784] | 0.713 | 0.009 | 0.98 | 0.61 / 0.72 | 0.71 |
| MedGemma image tokens, mid layer direct probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.746 [0.693, 0.792] | 0.718 | 0.018 | 1.00 | 0.61 / 0.76 | 0.70 |
| MedGemma image tokens, mid layer direct probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.752 [0.699, 0.798] | 0.729 | 0.008 | 0.99 | 0.65 / 0.72 | 0.71 |
| MedGemma image tokens, last layer pca probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.692 [0.633, 0.744] | 0.651 | 0.018 | 0.97 | 0.54 / 0.73 | 0.71 |
| MedGemma image tokens, last layer pca probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.715 [0.658, 0.766] | 0.675 | 0.005 | 0.98 | 0.63 / 0.63 | 0.68 |
| MedGemma image tokens, last layer direct probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.723 [0.666, 0.776] | 0.691 | 0.020 | 0.96 | 0.51 / 0.74 | 0.72 |
| MedGemma image tokens, last layer direct probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.724 [0.668, 0.779] | 0.689 | 0.006 | 0.97 | 0.60 / 0.69 | 0.72 |
| MedGemma final token, mid layer pca probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.696 [0.642, 0.747] | 0.667 | 0.002 | 1.00 | 0.73 / 0.48 | 0.63 |
| MedGemma final token, mid layer pca probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.708 [0.657, 0.757] | 0.671 | 0.010 | 1.01 | 0.57 / 0.67 | 0.66 |
| MedGemma final token, mid layer direct probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.739 [0.688, 0.786] | 0.708 | 0.019 | 1.00 | 0.55 / 0.77 | 0.66 |
| MedGemma final token, mid layer direct probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.739 [0.686, 0.789] | 0.705 | 0.016 | 0.97 | 0.53 / 0.80 | 0.68 |
| MedGemma final token, last layer pca probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.670 [0.616, 0.723] | 0.638 | 0.004 | 1.00 | 0.61 / 0.62 | 0.58 |
| MedGemma final token, last layer pca probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.683 [0.629, 0.733] | 0.662 | 0.014 | 1.00 | 0.61 / 0.61 | 0.57 |
| MedGemma final token, last layer direct probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.697 [0.646, 0.747] | 0.675 | 0.005 | 1.00 | 0.52 / 0.71 | 0.58 |
| MedGemma final token, last layer direct probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.713 [0.661, 0.762] | 0.687 | 0.013 | 1.00 | 0.60 / 0.69 | 0.63 |
| MedGemma 14 question scores direct probe, full image | Phase 4 MedGemma 2 E4B (D51) | 0.666 [0.610, 0.721] | 0.669 | 0.022 | 0.99 | 0.46 / 0.72 | 0.45 |
| MedGemma 14 question scores direct probe, full image (best C) | Phase 4 MedGemma 2 E4B (D51) | 0.678 [0.622, 0.734] | 0.667 | 0.011 | 0.99 | 0.41 / 0.77 | 0.48 |
| XRV-6 + MedGemma Brixia substitute (F02 sens.), full image | Phase 4 fusion + MedGemma/MedSigLIP (sensitivity) | 0.701 [0.646, 0.751] | 0.705 | 0.011 | 1.00 | 0.64 / 0.60 | 0.65 |
| XRV-6 + MedGemma Brixia substitute (F02 sens.), full image (best C) | Phase 4 fusion + MedGemma/MedSigLIP (sensitivity) | 0.700 [0.646, 0.753] | 0.701 | 0.013 | 1.00 | 0.73 / 0.51 | 0.67 |
| Late fusion + MedGemma head, full image | Phase 4 fusion + MedGemma/MedSigLIP (sensitivity) | 0.793 [0.748, 0.834] | 0.769 | 0.018 | 1.03 | 0.56 / 0.79 | 0.74 |
| Late fusion + MedSigLIP head, full image | Phase 4 fusion + MedGemma/MedSigLIP (sensitivity) | 0.802 [0.756, 0.843] | 0.779 | 0.015 | 1.00 | 0.76 / 0.65 | 0.72 |
| Late fusion + MedGemma + MedSigLIP heads, full image | Phase 4 fusion + MedGemma/MedSigLIP (sensitivity) | 0.800 [0.753, 0.843] | 0.778 | 0.019 | 1.00 | 0.69 / 0.71 | 0.72 |
| image only (CheXFound direct, full image) | Age + image comparator (clinical input) | 0.799 [0.756, 0.840] | 0.781 | 0.024 | 0.96 | 0.72 / 0.72 | 0.76 |
| age only | Age + image comparator (clinical input) | 0.736 [0.687, 0.785] | 0.701 | 0.017 | 1.01 | 0.54 / 0.76 | 0.57 |
| age + image (CheXFound direct, full image) | Age + image comparator (clinical input) | 0.795 [0.749, 0.837] | 0.770 | 0.019 | 1.03 | 0.70 / 0.75 | 0.68 |
