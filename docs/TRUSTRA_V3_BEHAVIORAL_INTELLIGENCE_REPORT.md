# TRUSTRA V3 — Behavioral Intelligence, Sequence Detection & ML Reliability Report

> **Active production artifact preserved**: `artifacts/trustra_model.joblib` (SHA-256 `ebe4cbfad298adf30245e8e230605fac24436549a2c15f95883e833a8b7a0546`) was **not** modified or replaced. Original v1 datasets, v2 experimental datasets, and the `trustra` application database remain untouched. All automated database tests ran strictly on `trustra_test`.

---

## 1. Actual Repository & Git State
- **Branch**: `main` (`origin/main`)
- **HEAD**: `3dcc15510c7d72518a24d520b3c0d44b7391354c`
- **Modified tracked files**: `.gitignore`, `apps/dashboard/package.json`, `apps/dashboard/src/App.tsx`, `apps/dashboard/src/api/trustra.ts`, `scripts/evaluate_hybrid_risk.py`, `src/api/routes/operations.py`, `src/api/routes/users.py`, `src/dataset/feature_builder.py`, `src/db/repositories/user_repository.py`, `src/db/services/analysis_service.py`, `src/db/services/user_service.py`, `src/features/baseline.py`, `src/features/extractor.py`, `src/ml/hybrid_training.py`, `tests/test_database_api.py`.
- **New/Untracked V3 files**:
  - `src/detection/__init__.py`, `src/detection/evidence.py`, `src/detection/sequence_engine.py`
  - `scripts/run_v3_deep_audit.py`
  - `artifacts/experiments/v3_audit_results.json`
  - `docs/OCSF_AND_ATTACK_MAPPING.md`, `docs/TRUSTRA_V3_BEHAVIORAL_INTELLIGENCE_REPORT.md`
  - `docs/REAL_WORLD_DATA_PILOT.md` (updated)
  - `tests/test_sequence_engine.py`, `tests/test_v3_reliability.py`

## 2. Original Artifact & Dataset Integrity (Verified SHA-256)
| Path | Size (B) | SHA-256 |
| --- | ---: | --- |
| `artifacts/trustra_model.joblib` (active) | 1,664,237 | `ebe4cbfad298adf30245e8e230605fac24436549a2c15f95883e833a8b7a0546` |
| `artifacts/trustra_model-candidate.joblib` (legacy) | 1,664,246 | `b428749cb8924f5ae2089217252bc9054e8d4418a7a9a8a3015e4af90b6814ee` |
| `artifacts/experiments/trustra_model_v2_candidate.joblib` | 2,422,796 | `c2b062c9dddebdec38c73ef9ede5af5907ec4729bfd0240553abe585193a9fc6` |
| `artifacts/experiments/experiment_manifest_v2.json` | 25,596 | `0560913d66a0d057180d6019164d48c206e5d1e5d1eb6a8fecb4dccbb334047f` |
| `data/raw/behavioral_events.json` | 464,949 | `e4e4cae6a69aa95b1973e78ee0364d350dee50d6e23f4ed15d44d791364afddb` |
| `data/processed/training_features.csv` | 287,977 | `d52d61eac01a86f734ed11f2d41fe598f675db65b84b4bd868a4784ecd149ddf` |
| `data/processed/train.csv` | 190,478 | `60e4f2ca74a526aece361528e01df4c6afc0daa9aa0b8b2337027b4d3b294073` |
| `data/processed/validation.csv` | 47,097 | `9bb0681ed31caf3dfb366f6076a481fc54e7e6dcb3eb1c1dac0461253b7a22b8` |
| `data/processed/test.csv` | 48,842 | `61a95c2c456f56bca948013535135aaa4ae31af0f497463fdccfe279d13b6d18` |
| `data/experiments/v2_synthetic/behavioral_events_v2.json` | 4,908,653 | `afaaa7e4600b5b753b38cda09460eece12722a891385f3eb71d7a1ccb3c02e81` |
| `data/experiments/v2_synthetic/features_v2_baseline_aware.csv` | 2,622,404 | `592ea41d7a2a3ed765c60f999a71bf9f7bd8dacb7b80141fbdf4fd112b6d9e59` |
| `data/experiments/v2_synthetic/manifest.json` | 596 | `903b21b509d9a02bbfbaf92048e437ed33b5daae19eb5bb62652b3f4eb96f08d` |

## 3. Reproduced v2 Results & Baseline Test Suite
Baseline pytest prior to V3 edits: **352 passed** in `58.16s` (`trustra_test` only). Final V3 pytest suite (including `test_sequence_engine.py` and `test_v3_reliability.py`): **362 passed** in `40.50s`. V2 metrics reproduced identically from `experiment_manifest_v2.json`.

## 4. Data Leakage & Adversarial Validation Audit (Part B #5)
- **Adversarial validation (`train` post-enrollment vs `test`)**: RF ROC-AUC = **`0.7901 ± 0.0146`** — **CONFIRMED COVARIATE SHIFT**. History-accumulating features (`device_frequency`, `location_frequency`, prior event counts) drift monotonically over time, making early post-enrollment rows distinguishable from late-month rows.
- **Nuisance metadata test (`user_id`, `role`, `user_timezone`, `utc_hour` alone)**: Logistic Regression ROC-AUC = **`0.5354 ± 0.0204`** — near chance; generator does not leak labels through user/role/timezone identity shortcuts.

## 5. Baseline Enrollment & Poisoning Audit (Part C #6–7)
- **Confirmed gap**: Blanket `label == 0 and success == True` enrollment excludes analyst-confirmed benign failed logins from baseline statistics, forcing `average_failed_login_ratio = 0.0` in `BaselineService`.
- **Policy defined** in [REAL_WORLD_DATA_PILOT.md](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/docs/REAL_WORLD_DATA_PILOT.md): feature-specific eligibility separating `confirmed_normal`, `suspicious`, `confirmed_malicious`, `unresolved`, and `alert_false_positive` dispositions.
- **Poisoning safeguards verified** in [test_v3_reliability.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/tests/test_v3_reliability.py): unreviewed enrollment rejected (`422`), failed events rejected, late-arriving events at/before baseline `last_event_at` marked `excluded`.

## 6. Active-vs-Candidate Comparison Fairness (Part B #3)
Schema difference: v1 has 15 OHE+numeric features (5 event types); v2 has 17 (adds `api_call`, `privilege_escalation`; v1 safely ignores unseen types via `handle_unknown="ignore"`).

| Evaluation Pair | n | Pos | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: v1 RF on v1 test (`t=0.43`) | 325 | 37 | 0.6429 | 0.4865 | 0.5538 | 0.9173 | 0.6019 |
| B: v1 RF on v2 test (`t=0.43`) | 2,199 | 284 | 0.8185 | 0.7148 | 0.7632 | 0.9526 | 0.8263 |
| C: v2 RF on v2 test (`t=0.47`) | 2,199 | 284 | 0.8657 | 0.8627 | 0.8642 | 0.9857 | 0.9410 |
| Cross: v2 RF on v1 test (`t=0.47`) | 325 | 37 | 0.6667 | 0.2162 | **0.3265** | 0.8146 | 0.4800 |

**Conclusion**: Gains cannot be attributed to "a better model" alone; pipeline parity (`baseline_aware` vs all-history) strongly shifts predictions (negative transfer `v2 → v1`: F1 `0.3265`).

## 7. User-Disjoint (Track B) & Scenario-Disjoint (LOSO) Reliability
- **Track B user-cluster bootstrap 95% CI** (60 users, 400 bootstraps, out-of-fold RF):
  - F1 95% CI: **`[0.8105, 0.8528]`**; Macro-user F1: **`0.8150 ± 0.1187`** (**0 zero-F1 users**).
  - ROC-AUC 95% CI: **`[0.9650, 0.9809]`**; PR-AUC 95% CI: **`[0.8910, 0.9261]`**.
- **Full Leave-One-Scenario-Family-Out (LOSO) across ALL 8 scenarios** (Track A test, target scenario excluded from both train & val):

| Held-Out Scenario | Pos | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `account_takeover` | 36 | 0.8611 | 0.6813 | 0.9932 | 0.5817 |
| `repeated_auth_failure` | 52 | 0.8269 | 0.6825 | 0.9289 | 0.7689 |
| `unusual_device_sequence` | 27 | 0.7407 | 0.4878 | 0.9871 | 0.4832 |
| `privilege_account_change` | 31 | 0.5484 | 0.4048 | 0.8663 | 0.3322 |
| `sensitive_access_anomaly` | 21 | 0.4762 | 0.4082 | 0.9830 | 0.2918 |
| `activity_burst` | 69 | **0.1014** | 0.1373 | 0.8795 | 0.1951 |
| `unexpected_location` | 26 | **0.0385** | 0.0476 | 0.8839 | 0.1216 |
| `suspicious_session_logout` | 22 | **0.0000** | 0.0000 | 0.8441 | 0.0875 |

**Key negative result**: Supervised RF generalizes well to unseen composite attacks sharing familiar signals (`account_takeover`), poorly to unseen burst/location-only attacks, and **zero recall (`0/22`)** on unseen `suspicious_session_logout`.

## 8. Per-User Performance & Zero-F1 Users (Track A)
Four Track A test users had `F1 = 0.0` solely due to tiny test positive counts (`pos = 1..2`):
- `synth_u016` (support, `n=34, pos=2`): missed 2 `unexpected_location`.
- `synth_u017` (admin, `n=31, pos=2`): missed 2 `suspicious_session_logout`.
- `synth_u057` (finance, `n=33, pos=1`): missed 1 `privilege_account_change`.
- `synth_u058` (support, `n=31, pos=1`): missed 1 `unexpected_location`.

## 9. Suspicious Logout Investigation (22 Test Events vs 474 Normal Logouts)
- **19/22 (86.4%)** have `new_device == 1` or `location_anomaly == 1` (`new_device` mean `0.7727` vs normal `0.0021`).
- **3/22 (13.6%)** occurred on a **normal device, normal location, AND normal hour** — **unobservable telemetry gap** without source-supplied `session_id` or host context.
- `has_prior_login_4h`: `0.0909` (suspicious) vs `0.2300` (normal).

## 10. Benign Travel Investigation
- `benign_travel` accounted for **24/38 (63.2%)** of Track A FPs (`total=69`, mean score `0.5691`). All 24 occurred with `new_device=0` and `unusual_hour=0` (known device, normal hours, novel city).
- Naive suppression (`known_device, success=True, recent_event_count=0, rf_score<0.85`):
  - `benign_travel` FPs: **`24 → 10`** (−58.3%)
  - Overall FPs: **`38 → 24`** (−36.8%)
  - **Trade-off**: Overall TPs dropped **`245 → 237`** (−8 missed attacks). Thus automatic location suppression is **not** recommended without trusted travel/calendar/VPN context.

## 11. Feature & Context Reliability
Implemented `UNKNOWN_CONTEXT_VALUES` sentinel guard (`extractor.py`, `baseline.py`), DST-aware `resolve_local_hour()`, and `ContextualEvidence` (`data_confidence`: `high` / `medium` / `low`).

## 12. Event-Time & Concurrency Audit
- `analysis_service.py` locks `Event` + `BehaviorBaseline` (`with_for_update()`), queries strictly `Event.timestamp < event.timestamp`, and rejects `event.timestamp <= last_event_at`.
- `AnalysisWorker` uses `FOR UPDATE SKIP LOCKED` + lease expiration (`LEASE_SECONDS=300`).
- `BehavioralSequenceEngine` is stateless per call and orders strictly by `(_to_utc(timestamp), event_id)` with `< current_ts`. Verified in [test_v3_reliability.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/tests/test_v3_reliability.py).

## 13. OCSF v1.10.0 & 14. MITRE ATT&CK v20.2 Mapping
Documented in [OCSF_AND_ATTACK_MAPPING.md](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/docs/OCSF_AND_ATTACK_MAPPING.md) (verified OCSF v1.10.0 released Nov 20, 2026; ATT&CK v20.2 released Dec 2026; `DET0079`, `DET0096`, `DET0560`).

## 15. Sequence Engine Design & 16. Implemented Rules
Implemented as an independent layer in [sequence_engine.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/src/detection/sequence_engine.py) and [evidence.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/src/detection/evidence.py):
- `SEQ_AUTH_FAIL_THEN_SUCCESS`, `SEQ_AUTH_METHOD_CHANGE` (`DET0560`)
- `SEQ_SESSION_USER_MISMATCH`, `SEQ_SESSION_DEVICE_MISMATCH`, `SEQ_ACTIVITY_AFTER_LOGOUT`, `SEQ_ORPHAN_LOGOUT_NOVEL_CONTEXT` (`DET0079`)
- `SEQ_CONCURRENT_LOCATIONS`, `SEQ_NOVEL_DEVICE_AND_LOCATION` (`DET0560`)
- `SEQ_PRIV_CHANGE_THEN_ACCESS` (`DET0096`)
- `build_evidence_report()` guarantees zero-weight components are labeled `informational only` and **never** claimed as numeric score contributors.
- Tested in [test_sequence_engine.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/tests/test_sequence_engine.py) (routine logouts suppressed, missing `session_id` skipped, benign travel on known device suppressed from co-occurrence rule).

## 17. Event-Level & Incident-Level Metrics & 18. Alert-Budget Analysis (Track A Test)
`n=2,199` events, `60` users, `12.19` days (`731.28` user-days):
- **At RF `t=0.47`**: `283` total alerts, **`17.28` FP / 1,000 events**, **`0.052` FP / user-day**, **`0.387` alerts / user-day**.
- **Precision@K**: `P@50 = 1.0000`, `P@100 = 0.9900`, `P@200 = 0.9700`, `P@300 = 0.8433`.
- **Recall at Fixed FPR Budgets**:
  - `0.5% FPR` (`t=0.7508`): R=`0.7324`, `4.09` FP/1k, `0.2967` alerts/user-day
  - `1.0% FPR` (`t=0.5970`): R=`0.8028`, `8.64` FP/1k, `0.3378` alerts/user-day
  - `2.0% FPR` (`t=0.4394`): R=`0.8697`, `17.28` FP/1k, `0.3897` alerts/user-day
  - `5.0% FPR` (`t=0.2152`): R=`0.9472`, `43.20` FP/1k, `0.4978` alerts/user-day
- **Incident-level (15m user grouping)**: `1,960` incidents (`186` positive), `TP=154, FP=35, FN=32`, Precision `0.8148`, Recall `0.8280`, F1 `0.8213`.

## 19. Probability Calibration (RF Probabilities Only; Validation-Fitted)
| Method | Brier Score | Log Loss | ECE (10-bin) |
| --- | ---: | ---: | ---: |
| Raw RF | 0.0260 | 0.1099 | 0.0345 |
| Platt (sigmoid on val) | **0.0248** | **0.0911** | 0.0094 |
| Isotonic (on val) | 0.0252 | 0.0965 | **0.0065** |

`ScoreFusion` empirical percentile scores are **not** probabilities and are excluded from probability calibration metrics.

## 20. External Dataset Suitability & 21. Real-World Pilot Readiness
Documented in [REAL_WORLD_DATA_PILOT.md](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/docs/REAL_WORLD_DATA_PILOT.md):
- **LANL** (`auth.txt.gz` ~7.2 GB / ~1.05B lines, `redteam.txt.gz` 749 lines, CC0, Kent 2015): real de-identified enterprise auth; missing GeoIP/session_id/real calendar date; streaming/partitioned sampling required.
- **CERT (r4.2 / r6.2)** (CC BY 4.0, DOI `10.1184/R1/12841247`): **synthetic**, useful only as secondary insider-sequence benchmark.
- **Real-world validation status**: **0 real labeled organizational events evaluated**.

## 22. Candidate Artifact Details & Promotion Status
- `artifacts/experiments/trustra_model_v2_candidate.joblib` (`c2b062c9dddebdec38c73ef9ede5af5907ec4729bfd0240553abe585193a9fc6`).
- **Status**: Candidate only; active model (`trustra_model.joblib`) remains unchanged pending real-world telemetry evaluation.

## 23. Status Separation (Defects, Risks, Proposals)
- **Fixed defects**: training/serving baseline-parity mismatch; artificial novelty on `"unknown"` device/location; UTC-only hour calculation; zero-weight attribution risk (`build_evidence_report`); `oxlint` scoping; server-side `/users` search/sort.
- **Confirmed unresolved defects/risks**: `BaselineService` forces `average_failed_login_ratio = 0.0` (excludes confirmed benign failed logins); adversarial validation covariate shift (`AUC=0.7901`); LOSO zero recall on `suspicious_session_logout` (`0/22`); `benign_travel` accounts for 63.2% of FPs; 0 real-world labeled events; missing `session_id` in current adapters.
- **Proposed improvements**: feature-specific baseline eligibility in `BaselineService`; streaming LANL sample adapter; wire `BehavioralSequenceEngine` into `analysis_service.py` as informational `RiskFactor` evidence; Platt-calibrated probability output for RF; drift monitoring dashboard panel.
- **Exploratory experiments**: `context_suppression_test` (showed −36.8% FP at cost of −8 TP); `v2_synthetic` Track A/B/C/LOSO.

## 24. Exact Reproduction Commands
```powershell
.\.venv\Scripts\python.exe scripts\run_v3_deep_audit.py
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.pytest-tmp-v3-full-20261225 -q
```

## 25. Recommended Next Development Milestone
1. Collect an authorized pilot cohort (or streaming LANL `auth.txt` sample) with explicit `confirmed_normal` / `suspicious` / `confirmed_malicious` / `unresolved` labeling.
2. Integrate `BehavioralSequenceEngine` findings as informational `RiskFactor` evidence alongside `RiskAssessment` (preserving active scorer).
3. Add rolling-window frequency normalization to mitigate the `0.7901` temporal covariate shift identified by adversarial validation.
