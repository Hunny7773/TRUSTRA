"""Run Track A (temporal), Track B (unseen-user 5-fold), Track C (scenario-disjoint),
feature ablation, calibration, and candidate artifact training on synthetic v2 data.

NEVER modifies data/raw, data/processed, or artifacts/trustra_model.joblib.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.artifacts import load_trustra_artifact, save_trustra_artifact
from src.ml.evaluation_tracks import (
    build_normal_enrollment_baselines,
    build_user_disjoint_folds,
    compute_detailed_metrics,
    fit_score_fusion_variant,
    per_group_breakdown,
    select_validation_threshold,
)
from src.ml.hybrid_training import calculate_behavioral_scores
from src.ml.model_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_model_data
from src.ml.random_forest_baseline import RandomForestBaseline


V2_DIR = PROJECT_ROOT / "data" / "experiments" / "v2_synthetic"
EXP_OUT_DIR = PROJECT_ROOT / "artifacts" / "experiments"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_ablation(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    """Controlled validation-only feature & preprocessing ablation."""
    y_train = train_df["is_anomalous"].astype(int).to_numpy()
    y_val = val_df["is_anomalous"].astype(int).to_numpy()
    X_train_full = prepare_model_data(train_df).X
    X_val_full = prepare_model_data(val_df).X

    variants = {
        "full_scaled": (list(NUMERIC_FEATURES), True),
        "drop_new_device": ([c for c in NUMERIC_FEATURES if c != "new_device"], True),
        "drop_location_anomaly": ([c for c in NUMERIC_FEATURES if c != "location_anomaly"], True),
        "drop_sensitive_resource_access": ([c for c in NUMERIC_FEATURES if c != "sensitive_resource_access"], True),
        "drop_all_redundant_proxies": (
            [c for c in NUMERIC_FEATURES if c not in {"new_device", "location_anomaly", "sensitive_resource_access"}],
            True,
        ),
        "full_unscaled": (list(NUMERIC_FEATURES), False),
    }

    results: dict[str, dict[str, float | int | None]] = {}
    for name, (num_cols, scale) in variants.items():
        num_transformer = StandardScaler() if scale else "passthrough"
        pre = ColumnTransformer(
            transformers=[
                ("numeric", num_transformer, num_cols),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_FEATURES)),
            ],
            remainder="drop",
        )
        pipe = Pipeline([
            ("pre", pre),
            ("clf", RandomForestClassifier(
                n_estimators=400,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )),
        ])
        pipe.fit(X_train_full[num_cols + list(CATEGORICAL_FEATURES)], y_train)
        scores = pipe.predict_proba(X_val_full[num_cols + list(CATEGORICAL_FEATURES)])[:, 1]
        t = select_validation_threshold(y_val, scores, metric="f1")
        results[name] = compute_detailed_metrics(y_val, scores, t)
    return results


def main() -> None:
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat_path = V2_DIR / "features_v2_baseline_aware.csv"
    raw_path = V2_DIR / "behavioral_events_v2.json"
    df = pd.read_csv(feat_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Sanity check: ensure no duplicate event IDs or missing values in features
    assert df["event_id"].nunique() == len(df), "Duplicate event_id found!"
    assert not df[list(NUMERIC_FEATURES[:-1]) + ["event_type", "success", "is_anomalous"]].isna().any().any()

    # Check scenario metadata never enters prepare_model_data().X
    model_x_cols = set(prepare_model_data(df).X.columns)
    for forbidden in ("scenario", "event_id", "user_id", "device_id", "location", "timestamp", "user_timezone", "role", "is_anomalous", "generator_version"):
        assert forbidden not in model_x_cols, f"Forbidden column leaked into model X: {forbidden}"

    # ---------------------------------------------------------
    # TRACK A: Known-user temporal evaluation (60 users)
    # ---------------------------------------------------------
    train_end = pd.Timestamp("2026-08-06T00:00:00Z")
    val_end = pd.Timestamp("2026-08-18T00:00:00Z")
    a_train = df[df["timestamp"] < train_end].sort_values("timestamp").reset_index(drop=True)
    a_val = df[(df["timestamp"] >= train_end) & (df["timestamp"] < val_end)].sort_values("timestamp").reset_index(drop=True)
    a_test = df[df["timestamp"] >= val_end].sort_values("timestamp").reset_index(drop=True)

    rf_a = RandomForestBaseline(random_state=42)
    rf_a.fit(a_train)
    rf_a.select_validation_threshold(a_val, metric="f1")
    rf_a_val_scores = rf_a.predict_scores(a_val)
    rf_a_test_scores = rf_a.predict_scores(a_test)

    baselines_a = build_normal_enrollment_baselines(a_train, include_event_type_rates=True)
    beh_a_val_scores = calculate_behavioral_scores(a_val, baselines_a)
    beh_a_test_scores = calculate_behavioral_scores(a_test, baselines_a)

    val_y_a = a_val["is_anomalous"].astype(int).to_numpy()
    test_y_a = a_test["is_anomalous"].astype(int).to_numpy()

    beh_t_a = select_validation_threshold(val_y_a, beh_a_val_scores, metric="f1")
    fusion_fixed_a, fixed_val_m = fit_score_fusion_variant(
        rf_a_val_scores, beh_a_val_scores, val_y_a, fixed_weights={"random_forest": 0.95, "behavioral_risk": 0.05}
    )
    fusion_tuned_a, tuned_val_m = fit_score_fusion_variant(
        rf_a_val_scores, beh_a_val_scores, val_y_a, fixed_weights=None
    )

    hyb_fixed_test_a = fusion_fixed_a.predict_scores({"random_forest": rf_a_test_scores, "behavioral_risk": beh_a_test_scores})
    hyb_tuned_test_a = fusion_tuned_a.predict_scores({"random_forest": rf_a_test_scores, "behavioral_risk": beh_a_test_scores})

    # RF calibration on Track A test (do NOT compute Brier for ScoreFusion percentiles!)
    calibration_bins = []
    for lo, hi in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        mask = (rf_a_test_scores >= lo) & (rf_a_test_scores < hi)
        if mask.sum():
            calibration_bins.append({
                "bin": f"[{lo:.1f}, {min(hi, 1.0):.1f})",
                "n": int(mask.sum()),
                "mean_pred": round(float(rf_a_test_scores[mask].mean()), 4),
                "obs_rate": round(float(test_y_a[mask].mean()), 4),
            })

    track_a_report = {
        "split_sizes": {"train": len(a_train), "validation": len(a_val), "test": len(a_test)},
        "train_pos": int(a_train["is_anomalous"].sum()),
        "val_pos": int(val_y_a.sum()),
        "test_pos": int(test_y_a.sum()),
        "rf_only_test": compute_detailed_metrics(test_y_a, rf_a_test_scores, float(rf_a.threshold)),
        "risk_engine_only_test": compute_detailed_metrics(test_y_a, beh_a_test_scores, beh_t_a),
        "hybrid_fixed_95_05_test": compute_detailed_metrics(test_y_a, hyb_fixed_test_a, fusion_fixed_a.config.threshold),
        "hybrid_tuned_weights": dict(fusion_tuned_a.config.weights),
        "hybrid_tuned_val": tuned_val_m,
        "hybrid_tuned_test": compute_detailed_metrics(test_y_a, hyb_tuned_test_a, fusion_tuned_a.config.threshold),
        "rf_brier_test": round(float(brier_score_loss(test_y_a, rf_a_test_scores)), 4),
        "rf_calibration_bins_test": calibration_bins,
        "by_event_type_test": per_group_breakdown(a_test, hyb_tuned_test_a, fusion_tuned_a.config.threshold, "event_type"),
        "by_scenario_test": per_group_breakdown(a_test, hyb_tuned_test_a, fusion_tuned_a.config.threshold, "scenario"),
        "by_user_summary_test": {
            "f1_min": round(min(v["f1"] for v in per_group_breakdown(a_test, hyb_tuned_test_a, fusion_tuned_a.config.threshold, "user_id").values() if v["pos"] > 0), 4),
            "f1_median": round(float(np.median([v["f1"] for v in per_group_breakdown(a_test, hyb_tuned_test_a, fusion_tuned_a.config.threshold, "user_id").values() if v["pos"] > 0])), 4),
            "f1_max": round(max(v["f1"] for v in per_group_breakdown(a_test, hyb_tuned_test_a, fusion_tuned_a.config.threshold, "user_id").values() if v["pos"] > 0), 4),
        },
        "rf_feature_importances": {
            name: round(float(imp), 4)
            for name, imp in sorted(zip(rf_a.feature_names, rf_a.model.feature_importances_), key=lambda x: -x[1])
        },
    }

    # ---------------------------------------------------------
    # TRACK B: Unseen-user generalization (5-fold user-disjoint)
    # ---------------------------------------------------------
    folds = build_user_disjoint_folds(df, n_folds=5, enrollment_cutoff="2026-07-22T00:00:00Z", seed=42)
    fold_metrics_rf = []
    fold_metrics_hyb_fixed = []
    fold_metrics_hyb_tuned = []
    all_test_y_b = []
    all_test_s_rf_b = []
    all_test_s_hyb_b = []
    all_test_preds_hyb_b = []
    fold_assignments = []

    for fold in folds:
        rf_f = RandomForestBaseline(random_state=42 + fold.fold_index)
        rf_f.fit(fold.train_df)
        rf_f.select_validation_threshold(fold.val_eval_df, metric="f1")

        val_bl = build_normal_enrollment_baselines(fold.val_enroll_df, include_event_type_rates=True)
        test_bl = build_normal_enrollment_baselines(fold.test_enroll_df, include_event_type_rates=True)

        # Keep only held-out users that actually have a mature baseline (mirroring production)
        val_eval = fold.val_eval_df[fold.val_eval_df["user_id"].isin(val_bl)].reset_index(drop=True)
        test_eval = fold.test_eval_df[fold.test_eval_df["user_id"].isin(test_bl)].reset_index(drop=True)

        rf_val_s = rf_f.predict_scores(val_eval)
        rf_test_s = rf_f.predict_scores(test_eval)
        beh_val_s = calculate_behavioral_scores(val_eval, val_bl)
        beh_test_s = calculate_behavioral_scores(test_eval, test_bl)

        vy = val_eval["is_anomalous"].astype(int).to_numpy()
        ty = test_eval["is_anomalous"].astype(int).to_numpy()

        f_fix, _ = fit_score_fusion_variant(rf_val_s, beh_val_s, vy, fixed_weights={"random_forest": 0.95, "behavioral_risk": 0.05})
        f_tun, _ = fit_score_fusion_variant(rf_val_s, beh_val_s, vy, fixed_weights=None)

        s_fix = f_fix.predict_scores({"random_forest": rf_test_s, "behavioral_risk": beh_test_s})
        s_tun = f_tun.predict_scores({"random_forest": rf_test_s, "behavioral_risk": beh_test_s})

        fold_metrics_rf.append(compute_detailed_metrics(ty, rf_test_s, float(rf_f.threshold)))
        fold_metrics_hyb_fixed.append(compute_detailed_metrics(ty, s_fix, f_fix.config.threshold))
        fold_metrics_hyb_tuned.append(compute_detailed_metrics(ty, s_tun, f_tun.config.threshold))

        all_test_y_b.append(ty)
        all_test_s_rf_b.append(rf_test_s)
        all_test_s_hyb_b.append(s_tun)
        all_test_preds_hyb_b.append((s_tun >= f_tun.config.threshold).astype(int))
        fold_assignments.append({
            "fold": fold.fold_index,
            "train_users_count": len(fold.train_users),
            "val_users": list(fold.val_users),
            "test_users": list(fold.test_users),
            "hyb_tuned_weights": dict(f_tun.config.weights),
            "hyb_tuned_threshold": f_tun.config.threshold,
        })

    def _agg(rows: list[dict[str, float | int | None]]) -> dict[str, dict[str, float]]:
        out = {}
        for k in ("precision", "recall", "f1", "f2", "specificity", "roc_auc", "pr_auc"):
            vals = [float(r[k]) for r in rows if r[k] is not None]
            out[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}
        return out

    concat_y_b = np.concatenate(all_test_y_b)
    concat_rf_b = np.concatenate(all_test_s_rf_b)
    concat_hyb_b = np.concatenate(all_test_s_hyb_b)
    concat_pred_b = np.concatenate(all_test_preds_hyb_b)

    track_b_report = {
        "n_folds": 5,
        "enrollment_cutoff_utc": "2026-07-22T00:00:00Z",
        "proxy_note": "Enrollment uses synthetic is_anomalous==0 labels as proxy for analyst review.",
        "rf_only_macro": _agg(fold_metrics_rf),
        "hybrid_fixed_95_05_macro": _agg(fold_metrics_hyb_fixed),
        "hybrid_tuned_macro": _agg(fold_metrics_hyb_tuned),
        "hybrid_tuned_micro_roc_auc": round(float(roc_auc_score(concat_y_b, concat_hyb_b)), 4),
        "hybrid_tuned_micro_pr_auc": round(float(average_precision_score(concat_y_b, concat_hyb_b)), 4),
        "rf_only_micro_roc_auc": round(float(roc_auc_score(concat_y_b, concat_rf_b)), 4),
        "rf_only_micro_pr_auc": round(float(average_precision_score(concat_y_b, concat_rf_b)), 4),
        "total_eval_events": int(len(concat_y_b)),
        "total_eval_positives": int(concat_y_b.sum()),
        "total_eval_tp": int(((concat_pred_b == 1) & (concat_y_b == 1)).sum()),
        "total_eval_fp": int(((concat_pred_b == 1) & (concat_y_b == 0)).sum()),
        "total_eval_fn": int(((concat_pred_b == 0) & (concat_y_b == 1)).sum()),
        "fold_details": fold_metrics_hyb_tuned,
        "fold_assignments": fold_assignments,
    }

    # ---------------------------------------------------------
    # TRACK C: Scenario-disjoint generalization
    # ---------------------------------------------------------
    heldout_scenarios = ["account_takeover", "suspicious_session_logout"]
    c_train = a_train[~a_train["scenario"].isin(heldout_scenarios)].reset_index(drop=True)
    c_val = a_val[~a_val["scenario"].isin(heldout_scenarios)].reset_index(drop=True)
    c_test = a_test[(a_test["is_anomalous"] == 0) | (a_test["scenario"].isin(heldout_scenarios))].reset_index(drop=True)

    rf_c = RandomForestBaseline(random_state=42)
    rf_c.fit(c_train)
    rf_c.select_validation_threshold(c_val, metric="f1")
    rf_c_test_s = rf_c.predict_scores(c_test)
    beh_c_val_s = calculate_behavioral_scores(c_val, baselines_a)
    beh_c_test_s = calculate_behavioral_scores(c_test, baselines_a)
    fusion_c, _ = fit_score_fusion_variant(
        rf_c.predict_scores(c_val), beh_c_val_s, c_val["is_anomalous"].astype(int).to_numpy()
    )
    hyb_c_test_s = fusion_c.predict_scores({"random_forest": rf_c_test_s, "behavioral_risk": beh_c_test_s})
    track_c_report = {
        "heldout_scenarios": heldout_scenarios,
        "rf_only_test": compute_detailed_metrics(c_test["is_anomalous"].astype(int).to_numpy(), rf_c_test_s, float(rf_c.threshold)),
        "hybrid_tuned_test": compute_detailed_metrics(c_test["is_anomalous"].astype(int).to_numpy(), hyb_c_test_s, fusion_c.config.threshold),
        "by_scenario_test": per_group_breakdown(c_test, hyb_c_test_s, fusion_c.config.threshold, "scenario"),
    }

    # ---------------------------------------------------------
    # Feature ablation on Track A validation
    # ---------------------------------------------------------
    ablation_report = run_ablation(a_train, a_val)

    # ---------------------------------------------------------
    # Cross-check ACTIVE v1 artifact on v2 Track A test (ranking only; event types unseen handled by ignore)
    # ---------------------------------------------------------
    active_art_path = PROJECT_ROOT / "artifacts" / "trustra_model.joblib"
    active_art = load_trustra_artifact(active_art_path)
    active_rf_on_v2 = active_art["random_forest"].predict_scores(a_test)
    active_on_v2_metrics = compute_detailed_metrics(test_y_a, active_rf_on_v2, float(active_art["random_forest"].threshold))

    # ---------------------------------------------------------
    # Save candidate artifact to experiments path ONLY (never overwrite active!)
    # ---------------------------------------------------------
    candidate_path = EXP_OUT_DIR / "trustra_model_v2_candidate.joblib"
    save_trustra_artifact(
        candidate_path,
        random_forest=rf_a,
        score_fusion=fusion_tuned_a,
        baselines=baselines_a,
    )

    manifest = {
        "experiment_id": "trustra_v2_parity_and_multitrack_20261225",
        "dataset_type": "SYNTHETIC_ONLY",
        "dataset_raw_sha256": sha256_file(raw_path),
        "dataset_features_sha256": sha256_file(feat_path),
        "active_artifact_path": str(active_art_path.relative_to(PROJECT_ROOT)),
        "active_artifact_sha256": sha256_file(active_art_path),
        "candidate_artifact_path": str(candidate_path.relative_to(PROJECT_ROOT)),
        "candidate_artifact_sha256": sha256_file(candidate_path),
        "candidate_artifact_size_bytes": candidate_path.stat().st_size,
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
        "active_v1_rf_on_v2_track_a_test": active_on_v2_metrics,
        "track_a_known_user_temporal": track_a_report,
        "track_b_unseen_user_5fold": track_b_report,
        "track_c_scenario_disjoint": track_c_report,
        "feature_ablation_track_a_val": ablation_report,
    }

    manifest_path = EXP_OUT_DIR / "experiment_manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved candidate artifact: {candidate_path}")
    print(f"Saved manifest: {manifest_path}")
    print(json.dumps({
        "active_v1_rf_on_v2_test": active_on_v2_metrics,
        "track_a_rf_test": track_a_report["rf_only_test"],
        "track_a_risk_engine_test": track_a_report["risk_engine_only_test"],
        "track_a_hybrid_fixed_test": track_a_report["hybrid_fixed_95_05_test"],
        "track_a_hybrid_tuned_test": track_a_report["hybrid_tuned_test"],
        "track_a_hybrid_tuned_weights": track_a_report["hybrid_tuned_weights"],
        "track_b_rf_macro": track_b_report["rf_only_macro"],
        "track_b_hybrid_fixed_macro": track_b_report["hybrid_fixed_95_05_macro"],
        "track_b_hybrid_tuned_macro": track_b_report["hybrid_tuned_macro"],
        "track_c_hybrid_test": track_c_report["hybrid_tuned_test"],
        "candidate_sha256": manifest["candidate_artifact_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
