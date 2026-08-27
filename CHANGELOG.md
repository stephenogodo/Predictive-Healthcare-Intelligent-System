# Changelog

## Unreleased — bug fixes, honest re-evaluation, and repo cleanup

### Fixed — readmission model (`training_models/train_readmission_model.py`)
- **Threshold search was silently broken.** The precision/recall
  evaluation block was indented one level too shallow, so it only ever
  evaluated the last threshold in the search range (t≈0.98) instead of
  the intended full grid search. Fixed the indentation, and fixed a
  second logic issue underneath it: even correctly indented, the "best
  threshold" tracking wasn't actually constrained to the stated
  precision target. It now only updates among thresholds that meet
  **both** the precision and recall targets, as the code's own comments
  said it should.
- **SHAP section crashed with `NotFittedError`.** `calibrated_xgb.estimator`
  (and the deprecated `.base_estimator`) is the *unfitted* template
  originally passed into `CalibratedClassifierCV`, not a fitted pipeline.
  The fitted per-fold pipeline lives at `calibrated_classifiers_[0].estimator`
  — this is the same pattern `app/helper/explainability.py` already used
  correctly; the training script now matches it.
- **SHAP `DataFrame` construction crashed.** Modern pandas no longer
  auto-densifies a scipy sparse matrix passed to `pd.DataFrame(...)`.
  The preprocessor's sparse output is now explicitly densified first.
- **`mlflow.sklearn.log_model()` crashed on newer mlflow.** mlflow ≥3.x
  defaults to a stricter `skops` serialization format that rejects
  `CalibratedClassifierCV`/numpy dtypes as "untrusted types." All model
  logging calls now explicitly pass `serialization_format="cloudpickle"`
  so behavior doesn't depend on the ambient mlflow version's default.
- Removed a debug leftover: `logger.info(Pipeline.named_steps)` logged
  the *class's* property object, not any actual pipeline's steps.

### Fixed — app helpers
- `app/helper/prediction.py` and `app/helper/explainability.py` checked
  for a column named `readmitted_within_30day` (singular) to drop it as
  the target column, but the real column is `readmitted_within_30days`
  (plural) — the check silently never fired. Fixed in both files.

### Rebuilt — ED demand forecasting
- The dashboard's "7-day ED demand forecast" previously fed the model an
  **all-zero placeholder row** for every forecast day (`build_forecast_input()`
  in the old `app/helper/forecasting.py`), so it produced the same
  output regardless of actual recent demand.
- Investigating the fix surfaced a deeper issue: several of the original
  training features leaked information that isn't knowable in advance.
  `avg_wait_time`/`avg_los` were confirmed byte-for-byte identical to
  the already-excluded `wait_time_minutes`/`ed_los_minutes`, and
  `trend_7`/`trend_28` were confirmed to equal `ed_arrivals.diff(7)`/
  `.diff(28)` — i.e. they used the **current day's own** arrivals count.
- Added `app/helper/forecast_features.py`: a single shared feature-build
  function (calendar features + lag/rolling stats of historical arrivals
  only, every window strictly excluding the current day) used by
  **both** `training_models/train_ed_forecast.py` and the live app, so
  training-time and inference-time features can't drift apart.
- Rewrote `generate_ed_forecast()` to do genuine recursive multi-day-ahead
  forecasting: seeds from real recent arrivals history, predicts one day
  at a time, and feeds each prediction into the next day's features.

### Removed — misplaced file
- `training_models/train_drc_model.py` referenced a `utils.helpers`
  module that doesn't exist anywhere in this repo, and its variables
  (`incidentType`, `declarationType`, FEMA disaster-cost terminology)
  belong to a different project entirely. Archived under
  `archive/training_scripts/` rather than this repo's active code.

### Repo cleanup
- Removed `training_models/Project/` — a full accidental duplicate of
  `app/`, `datasets/`, and `models/` that had been committed to git,
  roughly doubling the tracked repo size for no reason.
- Removed committed `mlruns/`, `training_pipeline.log`, `report.txt`
  (the latter also leaked a local Windows file path), and all
  `__pycache__/` directories. Added `.gitignore` to keep them out going
  forward.
- Consolidated three near-duplicate training scripts
  (`train_readmission_model.py`, `_1.py`, `_v0.py`) down to one
  canonical script; the other two are preserved under
  `archive/training_scripts/`.
- Consolidated seven overlapping EDA notebooks down to two canonical,
  topic-labeled notebooks in `notebooks/` (`readmission_eda.ipynb`,
  `ed_forecasting_eda.ipynb`); the rest are preserved under
  `archive/notebooks/`.
- Archived several orphaned dataset CSVs at repo root and in `datasets/`
  that weren't referenced by any code (`read_ml.csv`, `read_ml_with_age.csv`,
  `df_ml.csv`, `readmission_feature_store.csv`, `readmission_ml_dataset.csv`)
  under `archive/datasets/`. Confirmed via `grep` that only
  `datasets/processed/read_ml.csv` is actually used by the training
  script and the app.
- Added a single pinned `requirements.txt` (verified in a clean venv —
  install, import, and a real headless `streamlit run` all succeed) and
  archived the old unpinned `requirements_app.txt`.
- Moved `WBS1.docx` into `docs/`.

### Documentation
- README: fixed the clone URL (was a placeholder pointing to a
  nonexistent repo), fixed the install instructions to match the new
  `requirements.txt`, added a "Reproducing the Models" section
  (previously undocumented anywhere but a stray log file), added an
  explicit synthetic-data disclosure, and replaced the vague "Model
  Evaluation" and "Project Limitations" sections with the actual
  measured numbers above.

### Known limitation carried forward, not fixed here
- The readmission model's weak discriminative power (ROC-AUC ~0.56–0.57)
  is a **finding**, not a bug this pass fixed — the threshold-search fix
  made the pipeline report it correctly instead of masking it. Improving
  it is a separate, open-ended modeling task (see README → Project
  Limitations → Future Enhancements).

# Changelog

## Unreleased — bug fixes, honest re-evaluation, and repo cleanup

### Fixed — readmission model (`training_models/train_readmission_model.py`)
- **Threshold search was silently broken.** The precision/recall
  evaluation block was indented one level too shallow, so it only ever
  evaluated the last threshold in the search range (t≈0.98) instead of
  the intended full grid search. Fixed the indentation, and fixed a
  second logic issue underneath it: even correctly indented, the "best
  threshold" tracking wasn't actually constrained to the stated
  precision target. It now only updates among thresholds that meet
  **both** the precision and recall targets, as the code's own comments
  said it should.
- **SHAP section crashed with `NotFittedError`.** `calibrated_xgb.estimator`
  (and the deprecated `.base_estimator`) is the *unfitted* template
  originally passed into `CalibratedClassifierCV`, not a fitted pipeline.
  The fitted per-fold pipeline lives at `calibrated_classifiers_[0].estimator`
  — this is the same pattern `app/helper/explainability.py` already used
  correctly; the training script now matches it.
- **SHAP `DataFrame` construction crashed.** Modern pandas no longer
  auto-densifies a scipy sparse matrix passed to `pd.DataFrame(...)`.
  The preprocessor's sparse output is now explicitly densified first.
- **`mlflow.sklearn.log_model()` crashed on newer mlflow.** mlflow ≥3.x
  defaults to a stricter `skops` serialization format that rejects
  `CalibratedClassifierCV`/numpy dtypes as "untrusted types." All model
  logging calls now explicitly pass `serialization_format="cloudpickle"`
  so behavior doesn't depend on the ambient mlflow version's default.
- Removed a debug leftover: `logger.info(Pipeline.named_steps)` logged
  the *class's* property object, not any actual pipeline's steps.

### Fixed — app helpers
- `app/helper/prediction.py` and `app/helper/explainability.py` checked
  for a column named `readmitted_within_30day` (singular) to drop it as
  the target column, but the real column is `readmitted_within_30days`
  (plural) — the check silently never fired. Fixed in both files.

### Rebuilt — ED demand forecasting
- The dashboard's "7-day ED demand forecast" previously fed the model an
  **all-zero placeholder row** for every forecast day (`build_forecast_input()`
  in the old `app/helper/forecasting.py`), so it produced the same
  output regardless of actual recent demand.
- Investigating the fix surfaced a deeper issue: several of the original
  training features leaked information that isn't knowable in advance.
  `avg_wait_time`/`avg_los` were confirmed byte-for-byte identical to
  the already-excluded `wait_time_minutes`/`ed_los_minutes`, and
  `trend_7`/`trend_28` were confirmed to equal `ed_arrivals.diff(7)`/
  `.diff(28)` — i.e. they used the **current day's own** arrivals count.
- Added `app/helper/forecast_features.py`: a single shared feature-build
  function (calendar features + lag/rolling stats of historical arrivals
  only, every window strictly excluding the current day) used by
  **both** `training_models/train_ed_forecast.py` and the live app, so
  training-time and inference-time features can't drift apart.
- Rewrote `generate_ed_forecast()` to do genuine recursive multi-day-ahead
  forecasting: seeds from real recent arrivals history, predicts one day
  at a time, and feeds each prediction into the next day's features.

### Removed — misplaced file
- `training_models/train_drc_model.py` referenced a `utils.helpers`
  module that doesn't exist anywhere in this repo, and its variables
  (`incidentType`, `declarationType`, FEMA disaster-cost terminology)
  belong to a different project entirely. Archived under
  `archive/training_scripts/` rather than this repo's active code.

### Repo cleanup
- Removed `training_models/Project/` — a full accidental duplicate of
  `app/`, `datasets/`, and `models/` that had been committed to git,
  roughly doubling the tracked repo size for no reason.
- Removed committed `mlruns/`, `training_pipeline.log`, `report.txt`
  (the latter also leaked a local Windows file path), and all
  `__pycache__/` directories. Added `.gitignore` to keep them out going
  forward.
- Consolidated three near-duplicate training scripts
  (`train_readmission_model.py`, `_1.py`, `_v0.py`) down to one
  canonical script; the other two are preserved under
  `archive/training_scripts/`.
- Consolidated seven overlapping EDA notebooks down to two canonical,
  topic-labeled notebooks in `notebooks/` (`readmission_eda.ipynb`,
  `ed_forecasting_eda.ipynb`); the rest are preserved under
  `archive/notebooks/`.
- Archived several orphaned dataset CSVs at repo root and in `datasets/`
  that weren't referenced by any code (`read_ml.csv`, `read_ml_with_age.csv`,
  `df_ml.csv`, `readmission_feature_store.csv`, `readmission_ml_dataset.csv`)
  under `archive/datasets/`. Confirmed via `grep` that only
  `datasets/processed/read_ml.csv` is actually used by the training
  script and the app.
- Added a single pinned `requirements.txt` (verified in a clean venv —
  install, import, and a real headless `streamlit run` all succeed) and
  archived the old unpinned `requirements_app.txt`.
- Moved `WBS1.docx` into `docs/`.

### Documentation
- README: fixed the clone URL (was a placeholder pointing to a
  nonexistent repo), fixed the install instructions to match the new
  `requirements.txt`, added a "Reproducing the Models" section
  (previously undocumented anywhere but a stray log file), added an
  explicit synthetic-data disclosure, and replaced the vague "Model
  Evaluation" and "Project Limitations" sections with the actual
  measured numbers above.

### Known limitation carried forward, not fixed here
- The readmission model's weak discriminative power (ROC-AUC ~0.56–0.57)
  is a **finding**, not a bug this pass fixed — the threshold-search fix
  made the pipeline report it correctly instead of masking it. Improving
  it is a separate, open-ended modeling task (see README → Project
  Limitations → Future Enhancements).

### Changed — dashboard risk categories (`app/helper/prediction.py`)
- `risk_category` was previously assigned with fixed absolute-probability
  cutoffs (`>70% = "High Risk"`). Given the limitation above, this
  model's calibrated probabilities never actually reach 70% on this
  dataset — the "High Risk" bucket was silently always empty, which
  looked like a dashboard bug rather than an accurate reflection of the
  model's real output range.
- Switched to **percentile-based** categories (top 10% of scores =
  "High Risk", next 25% = "Moderate Risk", remaining 65% = "Low Risk")
  — the same population risk-stratification approach used in practice
  for prioritizing care management outreach. This guarantees all three
  categories are populated regardless of how compressed the raw scores
  are. It reflects *relative* risk within the current patient set, not
  an absolute clinical risk level — worth keeping in mind when
  presenting this dashboard, since the underlying prediction quality
  hasn't changed.

  ### Fixed dasheboard test leakage
  Fixed by extracting the patient-grouped temporal split into a shared helper (app/helper/data_split.py) 
  that both training_models/train_readmission_model.py and app/streamlit_app.py now call — the same pattern already used for app/helper/forecast_features.py to keep train-time and inference-time logic from silently drifting apart. Verified the shared function produces a bit-for-bit identical split to the original inline logic before switching training over to it.
Consequence: the dashboard now shows only genuinely held-out patients (2,384 admission records across 728 patients, down from 8,500). The honest separation between categories is far more modest: 35.7% actual readmission rate for High Risk vs. 20.6% for Low Risk (23.5% overall) — small but real, consistent with the model's documented weak-but-nonzero ROC-AUC. The earlier 98%/4.7% split was a measurement artifact of the leakage, not a finding about the model.

### dded — Model Validation panel (app/streamlit_app.py)
New "Model Validation: Actual vs. Predicted" table on the Readmission Dashboard tab, directly under the KPI cards. For whichever patients are currently shown after filters, it groups by predicted risk_category and shows the real historical readmitted_within_30days rate for that group.
Exists so the model's actual accuracy is checkable in the dashboard itself — previously, confirming whether the risk categories meant anything real required a separate analysis script; now it's visible live, for any filter combination. Only possible because this is held-out evaluation data with known outcomes, not live prediction on current patients whose outcome isn't known yet.
Fixed — Hospital/Admission Type Analytics using a near-degenerate metric (app/streamlit_app.py)
Found while checking why the Hospital Analytics chart showed readmissions at only 1-2 of 8 hospitals. Both that chart and Admission Type Analytics grouped by predicted_readmission — the model's binary classification at a ~50% probability cutoff. After the leakage fix above, the model almost never crosses that threshold (1-3 patients out of 2,384 total), so nearly every hospital and admission type averaged to a flat 0%. That looked like "only a couple of hospitals have readmissions," but was purely an artifact of the metric choice, not a real pattern.
Fixed by switching both charts to group by the actual historical outcome (readmitted_within_30days) instead, matching the Model Validation panel above. Real rates now show consistently across all 8 hospitals (18.5%–27.4%) and all 4 admission types (23.1%–24.7%) — a broadly even spread, as expected from this synthetic data, with no dramatic outliers.

### Documentation — Docker deployment & project structure
Added a "🐳 Docker Deployment" section
 documenting orchestrate.py and the underlying docker compose setup — previously undocumented anywhere despite being fully built and verified. Updated "Running the Dashboard" to recommend run_pipeline.py (trains any missing model, then launches) over calling streamlit run directly, with a link forward to the new Docker section.
#### Marked "Docker containerisation" as done in Future Enhancements, linking to the new section, matching the existing pattern used for the diabetes companion project item.
Project Structure tree was stale — missing app/helper/data_split.py (added the same session it was fixing), and every root-level deployment file added since (run_pipeline.py, Dockerfile, .dockerignore, docker-compose.yml, orchestrate.py), plus CHANGELOG.md alongside README.md. Also added the root __init__.py for documentation completeness, with a note that it isn't actually required for imports to resolve (python -m adds the working directory to sys.path regardless) — verified by removing it and re-running the training invocation before writing that claim down.