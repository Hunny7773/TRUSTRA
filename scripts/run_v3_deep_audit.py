"""TRUSTRA V3 — Read-only scientific audit, LOSO, adversarial validation,
logout/travel diagnostics, alert-budget metrics, and calibration analysis.

NEVER modifies data/raw, data/processed, data/experiments/v2_synthetic,
artifacts/trustra_model.joblib, or any PostgreSQL database.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.artifacts import load_trustra_artifact
from src.ml.evaluation_tracks import (
    build_normal_enrollment_baselines,
    build_user_disjoint_folds,
    compute_detailed_metrics,
    fit_score_fusion_variant,
    select_validation_threshold,
)
from src.ml.hybrid_training import calculate_behavioral_scores
from src.ml.model_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_model_data
from src.ml.random_forest_baseline import RandomForestBaseline


V2_CSV = PROJECT_ROOT / "data" / "experiments" / "v2_synthetic" / "features_v2_baseline_aware.csv"
OUT_JSON = PROJECT_ROOT / "artifacts" / "experiments" / "v3_audit_results.json"
ACTIVE_PATH = PROJECT_ROOT / "artifacts" / "trustra_model.joblib"
CAND_V2_PATH = PROJECT_ROOT / "artifacts" / "experiments" / "trustra_model_v2_candidate.joblib"


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y_true)
    ece = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"bin": f"[{lo:.1f},{hi:.1f}]", "n": 0, "mean_pred": None, "obs_rate": None})
            continue
        mp = float(probs[mask].mean())
        obs = float(y_true[mask].mean())
        ece += (cnt / total) * abs(mp - obs)
        bins.append({"bin": f"[{lo:.1f},{hi:.1f}]", "n": cnt, "mean_pred": round(mp, 4), "obs_rate": round(obs, 4)})
    return round(float(ece), 4), bins


def user_cluster_bootstrap_ci(
    df: pd.DataFrame,
    scores: np.ndarray,
    preds: np.ndarray,
    *,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    users = df["user_id"].unique()
    user_indices = {u: np.where(df["user_id"].to_numpy() == u)[0] for u in users}
    y = df["is_anomalous"].astype(int).to_numpy()
    f1s, rocs, prs = [], [], []
    for _ in range(n_boot):
        sampled_u = rng.choice(users, size=len(users), replace=True)
        idx = np.concatenate([user_indices[u] for u in sampled_u])
        yb = y[idx]
        sb = scores[idx]
        pb = preds[idx]
        if len(set(yb.tolist())) < 2:
            continue
        tp = int(((pb == 1) & (yb == 1)).sum())
        fp = int(((pb == 1) & (yb == 0)).sum())
        fn = int(((pb == 0) & (yb == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
        rocs.append(float(roc_auc_score(yb, sb)))
        prs.append(float(average_precision_score(yb, sb)))
    return {
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
        "roc_auc_ci95": [round(float(np.percentile(rocs, 2.5)), 4), round(float(np.percentile(rocs, 97.5)), 4)],
        "pr_auc_ci95": [round(float(np.percentile(prs, 2.5)), 4), round(float(np.percentile(prs, 97.5)), 4)],
        "n_users": int(len(users)),
        "n_boot": int(n_boot),
    }


def alert_budget_and_incident_metrics(
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    *,
    incident_gap_minutes: int = 15,
) -> dict[str, object]:
    y = df["is_anomalous"].astype(int).to_numpy()
    preds = (scores >= threshold).astype(int)
    n_events = len(df)
    n_users = df["user_id"].nunique()
    ts = pd.to_datetime(df["timestamp"], utc=True)
    n_days = max(1.0, (ts.max() - ts.min()).total_seconds() / 86400.0)
    user_days = n_users * n_days

    fp = int(((preds == 1) & (y == 0)).sum())
    alerts = int(preds.sum())

    # Precision at top K
    order = np.argsort(-scores)
    p_at_k = {}
    for k in (50, 100, 200, 300):
        kk = min(k, n_events)
        p_at_k[f"p@{kk}"] = round(float(y[order[:kk]].mean()), 4)

    # Recall at fixed FPR budgets
    neg_scores = np.sort(scores[y == 0])[::-1]
    recall_at_fpr = {}
    for budget in (0.005, 0.01, 0.02, 0.05):
        idx = min(len(neg_scores) - 1, max(0, int(np.floor(budget * len(neg_scores)))))
        thr = float(neg_scores[idx]) + 1e-12
        bp = (scores >= thr).astype(int)
        tp_b = int(((bp == 1) & (y == 1)).sum())
        fp_b = int(((bp == 1) & (y == 0)).sum())
        recall_at_fpr[f"fpr_{budget*100:.1f}pct"] = {
            "threshold": round(thr, 4),
            "recall": round(tp_b / max(1, int(y.sum())), 4),
            "fp_per_1k": round(1000.0 * fp_b / n_events, 2),
            "alerts_per_user_day": round(float(bp.sum()) / user_days, 4),
        }

    # Incident/burst grouping (per user, consecutive events within incident_gap_minutes)
    work = df[["user_id", "timestamp", "is_anomalous"]].copy()
    work["pred"] = preds
    work["ts"] = ts
    work = work.sort_values(["user_id", "ts"]).reset_index(drop=True)
    inc_id = 0
    inc_ids = []
    prev_u, prev_t = None, None
    for _, row in work.iterrows():
        if row["user_id"] != prev_u or (row["ts"] - prev_t).total_seconds() > incident_gap_minutes * 60:
            inc_id += 1
        inc_ids.append(inc_id)
        prev_u, prev_t = row["user_id"], row["ts"]
    work["incident_id"] = inc_ids
    grp = work.groupby("incident_id").agg(y=("is_anomalous", "max"), pred=("pred", "max"), size=("pred", "size"))
    inc_tp = int(((grp["pred"] == 1) & (grp["y"] == 1)).sum())
    inc_fp = int(((grp["pred"] == 1) & (grp["y"] == 0)).sum())
    inc_fn = int(((grp["pred"] == 0) & (grp["y"] == 1)).sum())
    inc_p = inc_tp / max(1, inc_tp + inc_fp)
    inc_r = inc_tp / max(1, inc_tp + inc_fn)

    return {
        "n_events": n_events,
        "n_users": int(n_users),
        "span_days": round(n_days, 2),
        "user_days": round(user_days, 2),
        "fp_per_1k_events": round(1000.0 * fp / n_events, 2),
        "fp_per_user_day": round(fp / user_days, 4),
        "alerts_per_user_day": round(alerts / user_days, 4),
        "total_alerts": alerts,
        "precision_at_k": p_at_k,
        "recall_at_fpr": recall_at_fpr,
        "incident_level_15m": {
            "total_incidents": int(len(grp)),
            "positive_incidents": int(grp["y"].sum()),
            "tp": inc_tp,
            "fp": inc_fp,
            "fn": inc_fn,
            "precision": round(inc_p, 4),
            "recall": round(inc_r, 4),
            "f1": round(2 * inc_p * inc_r / max(1e-12, inc_p + inc_r), 4),
        },
    }


def main() -> None:
    df = pd.read_csv(V2_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    train_end = pd.Timestamp("2026-08-06T00:00:00Z")
    val_end = pd.Timestamp("2026-08-18T00:00:00Z")
    a_train = df[df["timestamp"] < train_end].sort_values("timestamp").reset_index(drop=True)
    a_val = df[(df["timestamp"] >= train_end) & (df["timestamp"] < val_end)].sort_values("timestamp").reset_index(drop=True)
    a_test = df[df["timestamp"] >= val_end].sort_values("timestamp").reset_index(drop=True)

    # 1. Model comparison fairness (A/B/C/D schema & interface audit)
    active_art = load_trustra_artifact(ACTIVE_PATH)
    cand_art = load_trustra_artifact(CAND_V2_PATH)
    v1_test = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
    v1_rf_cols = list(active_art["random_forest"].feature_names)
    v2_rf_cols = list(cand_art["random_forest"].feature_names)

    fairness = {
        "v1_feature_names": v1_rf_cols,
        "v2_feature_names": v2_rf_cols,
        "v2_unseen_event_types_vs_v1": sorted(set(v2_rf_cols) - set(v1_rf_cols)),
        "v1_on_v1_test_rf": compute_detailed_metrics(
            v1_test["is_anomalous"].astype(int).to_numpy(),
            active_art["random_forest"].predict_scores(v1_test),
            float(active_art["random_forest"].threshold),
        ),
        "v1_on_v2_test_rf": compute_detailed_metrics(
            a_test["is_anomalous"].astype(int).to_numpy(),
            active_art["random_forest"].predict_scores(a_test),
            float(active_art["random_forest"].threshold),
        ),
        "v2_on_v2_test_rf": compute_detailed_metrics(
            a_test["is_anomalous"].astype(int).to_numpy(),
            cand_art["random_forest"].predict_scores(a_test),
            float(cand_art["random_forest"].threshold),
        ),
        "v2_on_v1_test_rf": compute_detailed_metrics(
            v1_test["is_anomalous"].astype(int).to_numpy(),
            cand_art["random_forest"].predict_scores(v1_test),
            float(cand_art["random_forest"].threshold),
        ),
        "note": "v1 was trained with all-history known_devices/locations and 5 event_types; v2 with baseline-aware normal-only context and 7 event_types (api_call, privilege_escalation handled by handle_unknown='ignore' in v1).",
    }

    # 2. Adversarial validation (a_train post-enrollment vs a_test) & nuisance metadata leakage
    adv_train = a_train[a_train["timestamp"] >= pd.Timestamp("2026-07-22T00:00:00Z")].copy()
    adv_df = pd.concat([adv_train.assign(_is_test=0), a_test.assign(_is_test=1)], ignore_index=True)
    X_adv = prepare_model_data(adv_df).X
    y_adv = adv_df["_is_test"].to_numpy()
    ohe_adv = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_adv_mat = np.hstack([
        X_adv[list(NUMERIC_FEATURES)].to_numpy(dtype=float),
        ohe_adv.fit_transform(X_adv[list(CATEGORICAL_FEATURES)]),
    ])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    adv_aucs = []
    for tr, te in skf.split(X_adv_mat, y_adv):
        clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
        clf.fit(X_adv_mat[tr], y_adv[tr])
        adv_aucs.append(float(roc_auc_score(y_adv[te], clf.predict_proba(X_adv_mat[te])[:, 1])))

    # Nuisance metadata predictiveness (excluded from ML features)
    post_df = df[df["timestamp"] >= pd.Timestamp("2026-07-22T00:00:00Z")].copy()
    post_df["utc_hour"] = post_df["timestamp"].dt.hour
    nuisance_cols = ["user_id", "role", "user_timezone", "utc_hour"]
    ohe_n = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_n = ohe_n.fit_transform(post_df[nuisance_cols].astype(str))
    y_n = post_df["is_anomalous"].astype(int).to_numpy()
    nuis_aucs = []
    for tr, te in skf.split(X_n, y_n):
        lr = LogisticRegression(max_iter=500)
        lr.fit(X_n[tr], y_n[tr])
        nuis_aucs.append(float(roc_auc_score(y_n[te], lr.predict_proba(X_n[te])[:, 1])))

    role_prev = post_df.groupby("role")["is_anomalous"].agg(["count", "sum", "mean"]).round(4).to_dict("index")
    user_prev = post_df.groupby("user_id")["is_anomalous"].mean()
    novelty_table = post_df.groupby("is_anomalous")[["new_device", "location_anomaly", "unusual_hour", "recent_event_count", "time_since_previous_event"]].mean().round(4).to_dict("index")

    generator_audit = {
        "adversarial_val_train_post_enroll_vs_test_roc_auc_mean": round(float(np.mean(adv_aucs)), 4),
        "adversarial_val_std": round(float(np.std(adv_aucs)), 4),
        "nuisance_metadata_roc_auc_mean": round(float(np.mean(nuis_aucs)), 4),
        "nuisance_metadata_std": round(float(np.std(nuis_aucs)), 4),
        "role_anomaly_prevalence_post_enroll": role_prev,
        "user_anomaly_prevalence_min_median_max": [
            round(float(user_prev.min()), 4),
            round(float(user_prev.median()), 4),
            round(float(user_prev.max()), 4),
        ],
        "feature_means_by_label_post_enroll": {str(k): v for k, v in novelty_table.items()},
    }

    # 3. Full Leave-One-Scenario-Family-Out (LOSO) across ALL 8 anomaly scenarios
    scenarios = sorted(df.loc[df["is_anomalous"] == 1, "scenario"].unique().tolist())
    loso_results = {}
    for target_sc in scenarios:
        c_tr = a_train[a_train["scenario"] != target_sc].reset_index(drop=True)
        c_va = a_val[a_val["scenario"] != target_sc].reset_index(drop=True)
        c_te = a_test[(a_test["is_anomalous"] == 0) | (a_test["scenario"] == target_sc)].reset_index(drop=True)
        rf_l = RandomForestBaseline(random_state=42)
        rf_l.fit(c_tr)
        rf_l.select_validation_threshold(c_va, metric="f1")
        s_l = rf_l.predict_scores(c_te)
        y_l = c_te["is_anomalous"].astype(int).to_numpy()
        m_l = compute_detailed_metrics(y_l, s_l, float(rf_l.threshold))
        loso_results[target_sc] = m_l

    # 4. Track B per-user & user-cluster bootstrap CI
    folds = build_user_disjoint_folds(df, n_folds=5, enrollment_cutoff="2026-07-22T00:00:00Z", seed=42)
    oof_frames = []
    oof_scores = []
    oof_preds = []
    for fold in folds:
        rf_f = RandomForestBaseline(random_state=42 + fold.fold_index)
        rf_f.fit(fold.train_df)
        rf_f.select_validation_threshold(fold.val_eval_df, metric="f1")
        test_bl = build_normal_enrollment_baselines(fold.test_enroll_df, include_event_type_rates=True)
        te_ev = fold.test_eval_df[fold.test_eval_df["user_id"].isin(test_bl)].reset_index(drop=True)
        s = rf_f.predict_scores(te_ev)
        p = (s >= float(rf_f.threshold)).astype(int)
        oof_frames.append(te_ev[["user_id", "timestamp", "is_anomalous", "event_type", "scenario"]])
        oof_scores.append(s)
        oof_preds.append(p)
    oof_df = pd.concat(oof_frames, ignore_index=True)
    oof_s = np.concatenate(oof_scores)
    oof_p = np.concatenate(oof_preds)
    per_user_f1s = []
    zero_f1_users_b = []
    for uid, g in oof_df.assign(_p=oof_p).groupby("user_id"):
        yu = g["is_anomalous"].astype(int).to_numpy()
        pu = g["_p"].to_numpy()
        tp = int(((pu == 1) & (yu == 1)).sum())
        fp = int(((pu == 1) & (yu == 0)).sum())
        fn = int(((pu == 0) & (yu == 1)).sum())
        if yu.sum() == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_user_f1s.append(f1)
        if f1 == 0.0:
            zero_f1_users_b.append({"user_id": str(uid), "n": int(len(yu)), "pos": int(yu.sum()), "fp": fp, "fn": fn})

    track_b_ci = user_cluster_bootstrap_ci(oof_df, oof_s, oof_p, n_boot=400, seed=42)
    track_b_ci["macro_user_f1_mean"] = round(float(np.mean(per_user_f1s)), 4)
    track_b_ci["macro_user_f1_std"] = round(float(np.std(per_user_f1s, ddof=1)), 4)
    track_b_ci["zero_f1_users"] = zero_f1_users_b

    # 5. Track A Zero-F1 user diagnostics
    rf_a_test_s = cand_art["random_forest"].predict_scores(a_test)
    rf_a_thr = float(cand_art["random_forest"].threshold)
    rf_a_test_p = (rf_a_test_s >= rf_a_thr).astype(int)
    zero_f1_a = []
    for uid, g in a_test.assign(_p=rf_a_test_p, _s=rf_a_test_s).groupby("user_id"):
        yu = g["is_anomalous"].astype(int).to_numpy()
        pu = g["_p"].to_numpy()
        tp = int(((pu == 1) & (yu == 1)).sum())
        fp = int(((pu == 1) & (yu == 0)).sum())
        fn = int(((pu == 0) & (yu == 1)).sum())
        if yu.sum() > 0 and tp == 0:
            missed_sc = g.loc[(g["is_anomalous"] == 1) & (g["_p"] == 0), "scenario"].value_counts().to_dict()
            zero_f1_a.append({
                "user_id": str(uid),
                "role": str(g["role"].iloc[0]),
                "n_test": int(len(g)),
                "pos": int(yu.sum()),
                "fp": fp,
                "fn": fn,
                "missed_scenarios": missed_sc,
            })

    # 6. Suspicious logout investigation (22 test events vs normal logouts)
    logouts = a_test[a_test["event_type"] == "logout"].copy()
    logouts["has_prior_login_4h"] = False
    for idx, row in logouts.iterrows():
        prior = df[(df["user_id"] == row["user_id"]) & (df["timestamp"] < row["timestamp"]) & (df["timestamp"] >= row["timestamp"] - pd.Timedelta(hours=4)) & (df["event_type"] == "login")]
        logouts.at[idx, "has_prior_login_4h"] = not prior.empty
    logout_cols = ["new_device", "location_anomaly", "unusual_hour", "device_frequency", "location_frequency", "time_since_previous_event", "recent_event_count", "failed_login_ratio", "has_prior_login_4h"]
    logout_diag = {
        "suspicious_logout_count": int((logouts["scenario"] == "suspicious_session_logout").sum()),
        "normal_logout_count": int((logouts["scenario"] != "suspicious_session_logout").sum()),
        "suspicious_means": logouts[logouts["scenario"] == "suspicious_session_logout"][logout_cols].astype(float).mean().round(4).to_dict(),
        "normal_means": logouts[logouts["scenario"] != "suspicious_session_logout"][logout_cols].astype(float).mean().round(4).to_dict(),
        "suspicious_with_new_dev_or_loc": int(((logouts["scenario"] == "suspicious_session_logout") & ((logouts["new_device"] == 1) | (logouts["location_anomaly"] == 1))).sum()),
        "suspicious_normal_dev_loc_hour": int(((logouts["scenario"] == "suspicious_session_logout") & (logouts["new_device"] == 0) & (logouts["location_anomaly"] == 0) & (logouts["unusual_hour"] == 0)).sum()),
    }

    # 7. Benign travel false-positive investigation
    bt = a_test[a_test["scenario"] == "benign_travel"].copy()
    bt["_p"] = (cand_art["random_forest"].predict_scores(bt) >= rf_a_thr).astype(int)
    bt["_s"] = cand_art["random_forest"].predict_scores(bt)
    # Check effect of a context-aware policy (e.g. downweighting single location-only anomaly with known device & successful login)
    loc_only_mask = (a_test["location_anomaly"] == 1) & (a_test["new_device"] == 0) & (a_test["current_event_failed" if "current_event_failed" in a_test.columns else "success"] == True) & (a_test["recent_event_count"] == 0)
    policy_preds = rf_a_test_p.copy()
    suppressed = loc_only_mask.to_numpy() & (rf_a_test_s < 0.85)
    policy_preds[suppressed] = 0
    bt_fp_before = int((bt["_p"] == 1).sum())
    bt_fp_after = int(policy_preds[(a_test["scenario"] == "benign_travel").to_numpy()].sum())
    y_at = a_test["is_anomalous"].astype(int).to_numpy()
    travel_diag = {
        "total_benign_travel": int(len(bt)),
        "fp_before": bt_fp_before,
        "fp_by_new_device_flag": bt.groupby("new_device")["_p"].agg(["count", "sum"]).to_dict("index"),
        "fp_by_unusual_hour_flag": bt.groupby("unusual_hour")["_p"].agg(["count", "sum"]).to_dict("index"),
        "fp_mean_score": round(float(bt.loc[bt["_p"] == 1, "_s"].mean()), 4) if bt_fp_before else None,
        "context_suppression_test": {
            "rule": "suppress location-only anomaly when known device, success=True, recent_event_count=0, rf_score<0.85",
            "benign_travel_fp_before": bt_fp_before,
            "benign_travel_fp_after": bt_fp_after,
            "overall_tp_before": int(((rf_a_test_p == 1) & (y_at == 1)).sum()),
            "overall_tp_after": int(((policy_preds == 1) & (y_at == 1)).sum()),
            "overall_fp_before": int(((rf_a_test_p == 1) & (y_at == 0)).sum()),
            "overall_fp_after": int(((policy_preds == 1) & (y_at == 0)).sum()),
        },
    }

    # 8. Operational alert budgets & incident-level metrics
    alert_budget = alert_budget_and_incident_metrics(a_test, rf_a_test_s, rf_a_thr, incident_gap_minutes=15)

    # 9. Rigorous RF Probability Calibration (raw vs sigmoid Platt vs isotonic fitted on val ONLY)
    raw_probs = cand_art["random_forest"].predict_scores(a_test)
    val_probs = cand_art["random_forest"].predict_scores(a_val)
    y_val = a_val["is_anomalous"].astype(int).to_numpy()
    # Fit Platt (logistic) on validation log-odds/probs ONLY
    eps = 1e-6
    val_logit = np.log(np.clip(val_probs, eps, 1 - eps) / (1 - np.clip(val_probs, eps, 1 - eps))).reshape(-1, 1)
    test_logit = np.log(np.clip(raw_probs, eps, 1 - eps) / (1 - np.clip(raw_probs, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression()
    platt.fit(val_logit, y_val)
    platt_probs = platt.predict_proba(test_logit)[:, 1]
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(val_probs, y_val)
    iso_probs = iso.predict(raw_probs)

    ece_raw, bins_raw = expected_calibration_error(y_at, raw_probs, n_bins=10)
    ece_platt, bins_platt = expected_calibration_error(y_at, platt_probs, n_bins=10)
    ece_iso, bins_iso = expected_calibration_error(y_at, iso_probs, n_bins=10)

    calibration = {
        "raw_rf": {
            "brier": round(float(brier_score_loss(y_at, raw_probs)), 4),
            "log_loss": round(float(log_loss(y_at, np.clip(raw_probs, eps, 1 - eps))), 4),
            "ece_10bin": ece_raw,
            "bins": bins_raw,
        },
        "platt_calibrated_on_val": {
            "brier": round(float(brier_score_loss(y_at, platt_probs)), 4),
            "log_loss": round(float(log_loss(y_at, np.clip(platt_probs, eps, 1 - eps))), 4),
            "ece_10bin": ece_platt,
            "bins": bins_platt,
        },
        "isotonic_calibrated_on_val": {
            "brier": round(float(brier_score_loss(y_at, iso_probs)), 4),
            "log_loss": round(float(log_loss(y_at, np.clip(iso_probs, eps, 1 - eps))), 4),
            "ece_10bin": ece_iso,
            "bins": bins_iso,
        },
    }

    report = {
        "fairness_comparison": fairness,
        "generator_leakage_audit": generator_audit,
        "loso_all_8_scenarios": loso_results,
        "track_b_group_uncertainty": track_b_ci,
        "track_a_zero_f1_users": zero_f1_a,
        "suspicious_logout_diagnostics": logout_diag,
        "benign_travel_diagnostics": travel_diag,
        "alert_budget_and_incidents": alert_budget,
        "rf_calibration": calibration,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved:", OUT_JSON)
    print(json.dumps({
        "adversarial_val_auc": generator_audit["adversarial_val_train_post_enroll_vs_test_roc_auc_mean"],
        "nuisance_meta_auc": generator_audit["nuisance_metadata_roc_auc_mean"],
        "loso_summary": {k: {"pos": v["positives"], "R": v["recall"], "F1": v["f1"], "ROC": v["roc_auc"], "PR": v["pr_auc"]} for k, v in loso_results.items()},
        "track_b_ci": track_b_ci,
        "zero_f1_a": zero_f1_a,
        "logout_diag": logout_diag,
        "travel_diag": travel_diag["context_suppression_test"],
        "alert_budget": {k: alert_budget[k] for k in ("fp_per_1k_events", "fp_per_user_day", "alerts_per_user_day", "precision_at_k", "incident_level_15m")},
        "calibration_summary": {k: {m: v[m] for m in ("brier", "log_loss", "ece_10bin")} for k, v in calibration.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
