# frozen_fusion — Phase 4: frozen radiological models for 30-day mortality

Implements the Phase 4 plan (`RASCAL_SAM_pretrained_ensemble_plan.md`, 27 Nov 2026). The approach:
* frozen pretrained chest X-ray models produce disease/severity scores and embeddings;
* a small regularised logistic model, fitted fold by fold, turns them into calibrated 30-day mortality probabilities;
* the comparison uses the same patients, folds and dev splits as the WSP study (`../METHODS.md`).

The protocol is locked in `configs/experiment.json` (P4.0). Decisions are recorded in `../DECISION_LOG.md` (D35 onwards).

| Step | Script | Output |
|---|---|---|
| P4.0 data/protocol lock | `src/manifest.py` | `data/manifest.csv.gz` (restricted), `results/P4_0_audit.json`, `reports/P4.0_data_protocol.md` |

Restricted, local only (`.gitignore`): `data/`, `cache/`, `runs/`. Only `results/` (aggregates), `reports/`, `configs/` and `src/` are copied to the GitHub fork.
