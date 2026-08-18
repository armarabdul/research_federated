# Change Log — Manuscript Revision

**Date:** 2026-08-18
Nothing from the original submission was deleted. The original manuscript remains at
`C:\Users\kfazl\Downloads\manuscript.pdf`, and the original results, graphs, and pre-revision
source files are archived under `results_original_leaky/`.

---

## 1. New files

| File | Purpose |
|---|---|
| `local_only.py` | Local-only baseline: each hospital trains in isolation with no aggregation, evaluated on the shared global test set. |
| `run_all_experiments.py` | Multi-seed orchestration of every reported experiment; writes `results/suite/`. |
| `build_tables.py` | Generates Tables I–VII from the saved results into `results/tables/tables.md` and `tables.tex`. |
| `make_paper_figures.py` | Generates Figs. 1–6 as vector PDF plus 600 dpi PNG into `figures/`. |
| `qa_check.py` | Automated consistency check of the manuscript against `results/`. |
| `manuscript_revised/manuscript_revised.md` | Revised manuscript, review copy. |
| `manuscript_revised/manuscript_revised.tex` | Revised manuscript, IEEEtran source. |
| `manuscript_revised/RESPONSE_TO_REVIEWERS.md` | Point-by-point response to all three reviewers. |
| `references_needing_user_confirmation.md` | Verified / unverified reference triage. |
| `FINAL_REVISION_AUDIT.md` | Reviewer comment → change → evidence → status table. |
| `CHANGELOG.md` | This file. |

## 2. Modified source files

| File | Change | Reason |
|---|---|---|
| `dataset/data_loader.py` | Added `prepare_splits()` and `_oversample()`: split first, fit scaler on train only, oversample train only. Existing `preprocess()`/`split_data()` left in place. | Eliminates the preprocessing/resampling leak (28 % of the old test set were training duplicates). |
| `dataset/data_partitioner.py` | Added `enforce_min_samples`; refactored the Dirichlet draw into `_draw_dirichlet_indices()` with a redraw loop. | Enables the balanced non-IID variant requested for the distribution comparison. |
| `server/fl_server.py` | Added optional `val_data`; refactored evaluation into `_evaluate()`; validation-based checkpoint selection and early stopping; full per-round metric records; `load_best_model()`; `save_round_history()`. | Removes test-set model selection; supplies the convergence logs Reviewer 1 requested. |
| `centralized.py` | Uses `prepare_splits()`; **`copy.deepcopy` for the best checkpoint** (was a shallow `.copy()` that tracked live weights); added `seed` parameter and `best_epoch`. | Leak-free pipeline; fixes a real bug that caused the final-epoch model to be evaluated instead of the best. |
| `federated.py` | Uses `prepare_splits()`; passes the validation split to the server; per-round mean local loss/accuracy; restores the validation-selected checkpoint before final evaluation; `seed`, `enforce_min_samples`, and `results_subdir` parameters; supports >5 clients. | Leak-free pipeline, correct model selection, multi-seed and sweep support. |
| `config.py` | Added `DATA_DISTRIBUTION["enforce_min_samples"]`. | Exposes the new partitioning switch. |

## 3. Experiments run

All under the corrected pipeline; outputs in `results/suite/` (45 entries).

| Experiment | Seeds | Output |
|---|---|---|
| Centralized baseline | 42, 1, 2, 3, 4 | `suite_results.json` → `centralized` |
| Local-only baseline | 42, 1, 2, 3, 4 | `local_only_seed*/results.json` |
| Federated, severe non-IID (main) | 42, 1, 2, 3, 4 | `federated_noniid_severe_seed*/` |
| Federated, moderate non-IID | 42, 1, 2, 3, 4 | `federated_noniid_moderate_seed*/` |
| Federated, IID | 42, 1, 2, 3, 4 | `federated_iid_seed*/` |
| Client-count sweep (3/5/7/10) | 42, 1, 2 | `scal_*c_seed*/` |
| Gradient-noise ablation | 42, 1, 2, 3, 4 | `noise_ablation.json`, `ablation_noise_*_seed*/` |

Per-round convergence logs are written as `round_history.csv` inside every federated run
directory. Total suite runtime 677 s plus ~90 s for the ablation.

## 4. Result changes

| Quantity | Original (archived) | Revised |
|---|---|---|
| Federated accuracy | 95.10 % (best round, test-selected, single seed) | **96.32 ± 0.39 %** (validation-selected, 5 seeds) |
| Federated AUC-ROC | 0.9975 | **0.9923 ± 0.0029** |
| Test set | 143 samples, 40 duplicated from training | **114 samples, zero overlap** |
| Centralized baseline | 93.71 % (not reported in the paper) | **95.26 ± 0.48 %** |
| Local-only baseline | did not exist | **90.49 ± 2.35 %** |

The original values remain available in `results_original_leaky/` for audit and are **not**
presented as results anywhere in the revised manuscript.

## 5. Manuscript changes by section

| Section | Change |
|---|---|
| Title | Unchanged. |
| Abstract | Rewritten with verified numbers; framework corrected; privacy limitation added. |
| Keywords | TensorFlow and Flower removed; non-IID data added; IEEE formatting. |
| I. Introduction | Rewritten; new contribution subsection; new paper-organization paragraph. |
| II. Related Work | Rewritten into five thematic subsections with critical analysis and an honest gap. |
| III. Methodology | Renamed from "Proposed Methodology"; expanded to eight subsections; BatchNorm documented; FedAvg equation and aggregation location added; gradient-perturbation subsection added. |
| IV. Experimental Setup | Rewritten; conclusions removed; full configuration table. |
| V. Results and Discussion | Restructured into seven subsections, numbers first. |
| VI. Conclusion | Consolidated from five paragraphs to four. |
| Figures | Six new vector figures replacing the two unclear originals; duplicate "Fig. 2" caption fixed. |
| Tables | Seven generated tables replacing the two originals. |
| References | Rebuilt: 4 corrected, 5 verified additions, unverifiable entries removed; all cited, no orphans. |

## 6. Environment note

`pypdf` (6.16.1) was installed into `venv/` to read the submitted manuscript PDF. It is not
imported by any experiment, table, figure, or QA script, and can be removed with
`pip uninstall pypdf` without affecting reproducibility.

## 7. Reproduction

```bash
python run_all_experiments.py
python build_tables.py
python make_paper_figures.py
python qa_check.py
```

Last verified: `qa_check.py` — 87 checks passed, 0 failed.
