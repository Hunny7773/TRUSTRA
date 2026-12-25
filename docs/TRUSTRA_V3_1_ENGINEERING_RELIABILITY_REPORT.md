# TRUSTRA V3.1 — Engineering Reliability, Baseline Intelligence & Sequence Integration Report

> **Safety & Preservation Guarantee**: Active model `artifacts/trustra_model.joblib`, legacy candidate `artifacts/trustra_model-candidate.joblib`, v2 candidate `artifacts/experiments/trustra_model_v2_candidate.joblib`, all v1/v2 datasets, and the `trustra` application database (`d15a6b4c92e1`) remain completely unmodified. All automated database and migration tests ran strictly against `trustra_test`.

---

## 1. Actual Repository State & 2. Git Changes / Untracked Files
- **Repository**: `C:\Users\Jayvardhan\Desktop\Projects\trustra`
- **Branch / HEAD**: `main` at `3dcc15510c7d72518a24d520b3c0d44b7391354c` (`Verified behavior`).
- **Modified tracked files (21)**: `.gitignore`, `apps/dashboard/package.json`, `apps/dashboard/src/App.tsx`, `apps/dashboard/src/api/trustra.ts`, `pyproject.toml`, `requirements.txt`, `scripts/evaluate_hybrid_risk.py`, `src/api/routes/baselines.py`, `src/api/routes/events.py`, `src/api/routes/operations.py`, `src/api/routes/users.py`, `src/dataset/feature_builder.py`, `src/db/models/__init__.py`, `src/db/repositories/user_repository.py`, `src/db/services/analysis_service.py`, `src/db/services/baseline_service.py`, `src/db/services/user_service.py`, `src/features/baseline.py`, `src/features/extractor.py`, `src/ml/hybrid_training.py`, `tests/test_database_api.py`.
- **Untracked files/directories**: `artifacts/experiments/`, `data/`, `docs/`, `migrations/versions/c7e2a8f41d09_add_event_sequence_evidence.py`, `scripts/generate_dataset_v2.py`, `scripts/run_ml_experiments_v2.py`, `scripts/run_v3_1_distribution_audit.py`, `scripts/run_v3_deep_audit.py`, `src/dataset/generator_v2.py`, `src/db/models/sequence_evidence.py`, `src/detection/`, `src/ingestion/adapters/`, `src/ml/evaluation_tracks.py`, `src/trustra.egg-info/`, and tests (`test_baseline_eligibility.py`, `test_feature_parity.py`, `test_ml_v2_pipeline.py`, `test_sequence_engine.py`, `test_sequence_integration.py`, `test_telemetry_adapters.py`, `test_v3_1_packaging_and_audit.py`, `test_v3_reliability.py`). No commit or push performed.

## 3. Original & Candidate Artifact Inventory
| Artifact | SHA-256 | Created At | Features | Thresholds & Fusion | Provenance |
| --- | --- | --- | ---: | --- | --- |
| `artifacts/trustra_model.joblib` (**Active**) | `ebe4cbfad298adf30245e8e230605fac24436549a2c15f95883e833a8b7a0546` | `2026-09-30T12:31:47Z` | 15 (v1) | RF `0.43`, Fusion `0.95/0.05 t=0.90` | v1 synthetic (10 users); schema `1.0`; **not promoted**. |
| `artifacts/trustra_model-candidate.joblib` (**Candidate B**) | `b428749cb8924f5ae2089217252bc9054e8d4418a7a9a8a3015e4af90b6814ee` | `2026-12-24T11:39:06Z` | 15 (v1) | RF `0.43`, Fusion `0.95/0.05 t=0.90` | Dec 24 v1 rebuild (`max_abs_diff = 2.22e-16` vs Active on v1 test). |
| `artifacts/experiments/trustra_model_v2_candidate.joblib` (**Candidate A**) | `c2b062c9dddebdec38c73ef9ede5af5907ec4729bfd0240553abe585193a9fc6` | `2026-12-25T10:07:41Z` | 17 (v2) | RF `0.47`, Fusion `1.00/0.00 t=0.89` | Manifest `experiment_manifest_v2.json` (60 users); **not interchangeable** with B. |

All three artifacts load cleanly through `load_trustra_artifact()` (`Verified behavior`).

## 4. Dataset Integrity & Row-Alignment Validation
All protected dataset SHA-256 hashes verified identical before and after V3.1 work:
- `data/raw/behavioral_events.json`: `e4e4cae6a69aa95b1973e78ee0364d350dee50d6e23f4ed15d44d791364afddb` (2,000 rows, 10 users)
- `data/processed/train.csv`: `60e4f2ca74a526aece361528e01df4c6afc0daa9aa0b8b2337027b4d3b294073` (1,359 rows)
- `data/processed/validation.csv`: `9bb0681ed31caf3dfb366f6076a481fc54e7e6dcb3eb1c1dac0461253b7a22b8` (316 rows)
- `data/processed/test.csv`: `61a95c2c456f56bca948013535135aaa4ae31af0f497463fdccfe279d13b6d18` (325 rows)
- `data/experiments/v2_synthetic/features_v2_baseline_aware.csv`: `592ea41d7a2a3ed765c60f999a71bf9f7bd8dacb7b80141fbdf4fd112b6d9e59` (10,800 rows, 60 users, `0` raw-to-feature mismatches).

## 5. Reproduced v2 Benchmark & 6. Reconciliation of All Evaluation Tracks
- **Active v1 on v1 test**: F1 `0.5714` (Hybrid) / `0.5538` (RF), ROC-AUC `0.9177`, PR-AUC `0.6175`.
- **Known-User-Temporal (v2, 60 users)**: Train `< Aug 6` (`6,415`, `322` pos), Val `Aug 6–17` (`2,186`, `241` pos), Test `>= Aug 18` (`2,199`, `284` pos). Candidate v2 RF F1 `0.8642`, ROC `0.9857`, PR `0.9410`; Active v1 RF on v2 test F1 `0.7632` (`Verified behavior`).
- **Unseen-User (v2, 5-fold user-disjoint)**: 36 train / 12 val / 12 test users per fold; enrollment `< Jul 22` excluded from scoring; synthetic `is_anomalous == 0` proxy used for enrollment. Macro RF F1 `0.8358 ± 0.0262`, Hybrid tuned F1 `0.8334 ± 0.0246`, User-cluster bootstrap 95% CI F1 `[0.8105, 0.8528]`, ROC `[0.9650, 0.9809]`, PR `[0.8910, 0.9261]`.
- **LOSO-Scenario Reconciliation**: Earlier v2 Track C held out 2 scenarios together (`account_takeover` + `suspicious_session_logout`: F1 `0.5042`, logout R=`0.0000`). Full 8-way `LOSO-Scenario` in [v3_1_distribution_audit.json](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/artifacts/experiments/v3_1_distribution_audit.json) adds Wilson 95% CIs and flags low-support (<30 pos) scenarios:

| Held-Out Scenario | Pos | TP / FP / FN | Recall [Wilson 95% CI] | Precision | F1 | ROC-AUC | PR-AUC | Statistical Status |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `account_takeover` | 36 | 31 / 24 / 5 | 0.8611 [0.7134, 0.9392] | 0.5636 | 0.6813 | 0.9932 | 0.5817 | Adequate support |
| `repeated_auth_failure` | 52 | 43 / 31 / 9 | 0.8269 [0.7027, 0.9062] | 0.5811 | 0.6825 | 0.9289 | 0.7689 | Adequate support |
| `privilege_account_change` | 31 | 17 / 36 / 14 | 0.5484 [0.3777, 0.7084] | 0.3208 | 0.4048 | 0.8663 | 0.3322 | Adequate support |
| `activity_burst` | 69 | 7 / 26 / 62 | **0.1014** [0.0500, 0.1949] | 0.2121 | 0.1373 | 0.8795 | 0.1951 | Adequate support |
| `unusual_device_sequence` | 27 | 20 / 35 / 7 | 0.7407 [0.5532, 0.8683] | 0.3636 | 0.4878 | 0.9871 | 0.4832 | **Limited (<30 pos)** |
| `unexpected_location` | 26 | 1 / 15 / 25 | **0.0385** [0.0068, 0.1889] | 0.0625 | 0.0476 | 0.8839 | 0.1216 | **Limited (<30 pos)** |
| `suspicious_session_logout` | 22 | 0 / 25 / 22 | **0.0000** [0.0000, 0.1487] | 0.0000 | 0.0000 | 0.8441 | 0.0875 | **Limited (<30 pos)** |
| `sensitive_access_anomaly` | 21 | 10 / 18 / 11 | 0.4762 [0.2834, 0.6763] | 0.3571 | 0.4082 | 0.9830 | 0.2918 | **Limited (<30 pos)** |

## 7. Evaluation Leakage Audit
Verified no future-event, scenario-ID, event-ID, user-ID, threshold, or preprocessing leakage in v2 pipelines (`Verified behavior`). Explicitly documented that Unseen-User enrollment uses synthetic `is_anomalous == 0` as an idealized proxy for human analyst approval (`Unresolved risk` in real deployments).

## 8. Adversarial-Validation Methodology & 9. Explanation of 0.7901 AUC
- **V3 defect (`Confirmed defect`)**: Earlier row-level StratifiedKFold (`AUC 0.7901 ± 0.0146`) did not balance class prevalence (`11% vs 13%`) or group correlated user events (`GroupKFold`).
- **Controlled V3.1 adversarial validation** (`2,199` balanced events per domain, `284` pos per side, 5-fold `GroupKFold` by `user_id`, no IDs/labels): `A_cumulative` Domain AUC = **`0.7075 ± 0.0794`**.
- **Root cause (`Verified behavior` — temporal covariate shift, NOT concept drift)**: Top domain separators were **`failed_login_ratio` (imp `0.4394`, KS `0.2929`, mean `0.0786 → 0.1038`)**, **`device_frequency` (imp `0.2679`, KS `0.1182`)**, and **`location_frequency` (imp `0.1908`, KS `0.1287`)**. Because Days 0–20 had zero injected attacks, cumulative `failed_login_ratio` climbs monotonically over time while cumulative denominator grows from ~60 to ~180 events.

## 10. Cumulative-vs-Rolling Feature Experiments (V2 Synthetic)
Tested in [run_v3_1_distribution_audit.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/scripts/run_v3_1_distribution_audit.py) without modifying active features or artifacts:

| Variant | Controlled Domain AUC (GroupKFold) | Known-User-Temporal F1 / PR-AUC | Unseen-User 5-Fold F1 / PR-AUC |
| --- | --- | --- | --- |
| `A_cumulative` (baseline) | `0.7075 ± 0.0794` | `0.8673` / `0.9394` | `0.8312 ± 0.0211` / `0.9098` |
| `B_rolling_14d` | **`0.5773 ± 0.0838`** | `0.8328` / `0.9234` | **`0.8379 ± 0.0119`** / `0.9063` |
| `C_time_normalized_rates` | `0.6854 ± 0.0505` | `0.8613` / `0.9256` | `0.8316 ± 0.0105` / `0.9036` |
| `D_exp_decay_7d` | `0.6052 ± 0.0860` | `0.8629` / `0.9360` | `0.8357 ± 0.0177` / **`0.9135`** |
| `E_log_counts` | `0.7075 ± 0.0794` | `0.8673` / `0.9393` | `0.8283 ± 0.0250` / `0.9097` |

**Finding**: `D_exp_decay_7d` cuts covariate shift (`0.7075 → 0.6052`), preserves Known-User-Temporal F1 (`0.8629`), and achieves the highest Unseen-User PR-AUC (`0.9135`) (`Proposed improvement`).

## 11. Baseline Eligibility & 12. Confirmed Benign Authentication Failures
- **Fixed defect (`Fixed defect`)**: `BaselineService.enroll()` previously rejected all unsuccessful events (`not row.success`), forcing `average_failed_login_ratio = 0.0`.
- **Implemented solution** ([baseline_service.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/src/db/services/baseline_service.py), [baselines.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/src/api/routes/baselines.py)):
  - Added optional `confirmed_benign_failure_ids` with explicit `reviewed_as_normal=True` and non-anomalous validation.
  - **Successful devices/locations**: populated **only** from confirmed-normal `success=True` events.
  - **Failed-login statistics**: separated into `login_failure_stats` (`status`: `"no_login_attempts"` | `"insufficient_observations"` (<5 logins) | `"measured"`, with `measured_rate=None` when insufficient instead of silent `0.0`).
  - **Non-login operation failures**: tracked separately in `operation_failure_stats` so failed file operations never inflate login failure ratios.
  - Verified by 100% passing [test_baseline_eligibility.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/tests/test_baseline_eligibility.py).

## 13. Sequence Integration Architecture, 14. Informational Evidence & 15. Event-Time/Concurrency
- **Fixed gap (`Fixed defect`)**: [analysis_service.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/src/db/services/analysis_service.py) now invokes `BehavioralSequenceEngine` (`seq_mvp_v1`, 4h lookback / 60m observation window) during `POST /events/{id}/analyze` and `AnalysisWorker` processing, and [events.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/src/api/routes/events.py) returns `sequence_evidence` in `GET /events`.
- **Persistence & Schema Safety**: Added [EventSequenceEvidence](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/src/db/models/sequence_evidence.py) and Alembic migration `c7e2a8f41d09` (tested upgrade → downgrade → re-upgrade on `trustra_test` only). Guarded by `has_sequence_evidence_table(db)` so unmigrated `trustra` schemas gracefully disable writes without errors.
- **Zero-impact invariant verified**: [test_sequence_integration.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/tests/test_sequence_integration.py) proves `hybrid_score`, `ml_score`, `behavioral_score`, `decision`, `RiskFactor`, and `Alert` remain byte-for-byte identical, future events are excluded, missing `session_id` never fabricates session rules, and concurrent `ThreadPoolExecutor` workers produce deterministic, non-corrupted evidence.

## 16. MITRE ATT&CK Coverage & 17. OCSF Compatibility
Documented in [OCSF_AND_ATTACK_MAPPING.md](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/docs/OCSF_AND_ATTACK_MAPPING.md):
- Verified **MITRE ATT&CK v20.2** (`DET0079` unsupported without `session_id` / partially supported with it; `DET0096` and `DET0560` partially supported).
- Verified **OCSF v1.10.0** (Nov 20, 2026); avoided adding `ocsf-lib` because upstream targets Python `^3.11` and warns against Python `3.14` (`Verified behavior`).

## 18. Dependency Synchronization & Clean-Install Verification
- Synchronized [pyproject.toml](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/pyproject.toml) (`project.dependencies` for all core web, DB, ML, and `tzdata` packages + `[project.optional-dependencies]` for `analysis`, `test`, `dev`) and [requirements.txt](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/requirements.txt).
- **Clean-venv test (`Blocked external validation` on host Windows policy)**: `pip install -e ".[test]"` in an isolated venv resolved and installed all 53 packages cleanly (including `fastapi`, `uvicorn`, `sqlalchemy`, `alembic`, `psycopg`, `numpy`, `pandas`, `scikit-learn 1.10.0`, `scipy`, `joblib`, `tzdata`), and top-level imports passed in `5.79s`, but loading newly downloaded `scikit-learn` `.pyd` binaries outside the approved repo `.venv` was blocked by **Windows Application Control** (`ImportError: DLL load failed while importing _online_lda_fast: An Application Control policy has blocked this file`). All runtime imports pass in `.venv` via [test_v3_1_packaging_and_audit.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/tests/test_v3_1_packaging_and_audit.py).

## 19. Database Migration Differences & Safety Plan
- `trustra` remains untouched at `d15a6b4c92e1` (5 migrations behind head `c7e2a8f41d09`: `f4b91d8e2c77`, `e83c0d91a642`, `9f3a6c2d8b41`, `b4e7c1a9d602`, `c7e2a8f41d09`). Full lock, backfill, downgrade risk, and backup/restore-verification procedure documented in [OPERATIONS_AND_DEPLOYMENT.md](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/docs/OPERATIONS_AND_DEPLOYMENT.md).

## 20. Ingestion API Key, 21. Docker & Windows Collector, 22. Dashboard Status
- `INGESTION_API_KEY`: Unset in `.env` (`degraded` health fail-closed; `Verified behavior`). Key generation, rotation, and `401` monitoring documented.
- Docker daemon unavailable (`//./pipe/docker_engine` not found) (`Blocked external validation`).
- Windows Security collector live `Get-WinEvent -LogName Security` blocked by `UnauthorizedAccessException` (`Blocked external validation`; fixture tests pass).
- Dashboard: `oxlint src` (**0 warnings, 0 errors**), `tsc -b && vite build` (**731ms**); live Chrome responsive viewports (`1440x900`, `1366x768`, `768x1024`, `390x844`) remain **unverified** (`Blocked external validation` — Chrome DevTools not enabled).

## 23. LANL External-Data Suitability
Documented in [LANL_FEASIBILITY_AND_MAPPING.md](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/docs/LANL_FEASIBILITY_AND_MAPPING.md) (`Proposed improvement` — streaming partitioned auth-only evaluation sample preserving record IDs, failed auths, and red-team label caveats).

## 24. Remaining Limitations & 25. Reproduction Commands
- **Complete test suite (`trustra_test` only)**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.pytest-tmp-v3-1-final-20261225 -q
  ```
  Result: **`369 passed` in `75.54s`**.
- **Dashboard lint & build**: `cd apps\dashboard; npm run lint; npm run build` (`0` errors; built in `731ms`).
- **Distribution audit**: `.\.venv\Scripts\python.exe scripts\run_v3_1_distribution_audit.py`.

## 26. Recommended Next Milestone
1. Operator approval for `trustra` backup, restore test, `alembic upgrade head` (`c7e2a8f41d09`), and `INGESTION_API_KEY` configuration.
2. Collect an authorized real-world pilot dataset (or streaming LANL `auth.txt` sample) and evaluate `D_exp_decay_7d` vs cumulative features on real telemetry before proposing any candidate model replacement.
3. Run live Chrome responsive viewport inspection (`1440x900`, `1366x768`, `768x1024`, `390x844`) and test-only `docker compose up --build` once host Chrome debugging and Docker Desktop are started.
