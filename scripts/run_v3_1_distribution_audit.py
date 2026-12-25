"""TRUSTRA V3.1 — Controlled adversarial validation, feature distribution diagnostics,
cumulative vs rolling-window/rate/decay/log experiments, and LOSO-Scenario uncertainty.

Read-only with respect to v1/v2 datasets and active model artifacts.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.evaluation_tracks import (
    build_normal_enrollment_baselines,
    build_user_disjoint_folds,
    compute_detailed_metrics,
    select_validation_threshold,
)
from src.ml.model_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


V2_CSV = PROJECT_ROOT / "data" / "experiments" / "v2_synthetic" / "features_v2_baseline_aware.csv"
OUT_JSON = PROJECT_ROOT / "artifacts" / "experiments" / "v3_1_distribution_audit.json"


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def compute_experimental_feature_variants(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build variants A (cumulative), B (rolling 14d), C (time-normalized rates),
    D (exp-decayed 7d), and E (log-transformed counts) strictly from prior events."""
    work = df.sort_values(["user_id", "timestamp", "event_id"]).reset_index(drop=True).copy()
    ts_list = pd.to_datetime(work["timestamp"], utc=True).tolist()
    n = len(work)

    # Variant B: rolling 14-day window (1209600s) for frequencies & failure ratio + 24h count
    b_dev_freq = np.zeros(n)
    b_loc_freq = np.zeros(n)
    b_fail_ratio = np.zeros(n)
    b_24h_count = np.zeros(n)

    # Variant C: time-normalized rates (per active day up to 30d window)
    c_events_per_day = np.zeros(n)
    c_logins_per_day = np.zeros(n)

    # Variant D: exponentially decayed history (half-life = 7 days = 604800s)
    d_dev_freq = np.zeros(n)
    d_loc_freq = np.zeros(n)
    d_fail_ratio = np.zeros(n)
    lam = math.log(2.0) / (7.0 * 86400.0)

    # Variant E: log-transformed temporal counts
    e_log_dt = np.log1p(work["time_since_previous_event"].to_numpy(dtype=float))
    e_log_recent = np.log1p(work["recent_event_count"].to_numpy(dtype=float))

    for uid, idxs in work.groupby("user_id").groups.items():
        idx_arr = sorted(int(i) for i in idxs)
        win14: deque[int] = deque()
        first_ts = ts_list[idx_arr[0]]
        dev_w: Counter[str] = Counter()
        loc_w: Counter[str] = Counter()
        tot_w = 0.0
        fail_login_w = 0.0
        login_w = 0.0
        prev_t = first_ts

        for pos_k, idx in enumerate(idx_arr):
            t_cur = ts_list[idx]
            dt_prev = max(0.0, (t_cur - prev_t).total_seconds())
            decay = math.exp(-lam * dt_prev)
            if pos_k > 0:
                for k in list(dev_w):
                    dev_w[k] *= decay
                for k in list(loc_w):
                    loc_w[k] *= decay
                tot_w *= decay
                fail_login_w *= decay
                login_w *= decay

            while win14 and (t_cur - ts_list[win14[0]]).total_seconds() > 14 * 86400:
                win14.popleft()

            # Compute features using strictly earlier events
            if win14:
                devs = [str(work.at[j, "device_id"]) for j in win14]
                locs = [str(work.at[j, "location"]) for j in win14]
                logins = [j for j in win14 if str(work.at[j, "event_type"]).lower() == "login"]
                b_dev_freq[idx] = devs.count(str(work.at[idx, "device_id"])) / len(win14)
                b_loc_freq[idx] = locs.count(str(work.at[idx, "location"])) / len(win14)
                if logins:
                    b_fail_ratio[idx] = sum(1 for j in logins if not bool(work.at[j, "success"])) / len(logins)
                b_24h_count[idx] = sum(1 for j in win14 if (t_cur - ts_list[j]).total_seconds() <= 86400)

            elapsed_days = max(1.0, (t_cur - first_ts).total_seconds() / 86400.0)
            prior_n = pos_k
            prior_logins = sum(1 for j in idx_arr[:pos_k] if str(work.at[j, "event_type"]).lower() == "login")
            c_events_per_day[idx] = prior_n / elapsed_days
            c_logins_per_day[idx] = prior_logins / elapsed_days

            if tot_w > 1e-9:
                d_dev_freq[idx] = dev_w.get(str(work.at[idx, "device_id"]), 0.0) / tot_w
                d_loc_freq[idx] = loc_w.get(str(work.at[idx, "location"]), 0.0) / tot_w
            if login_w > 1e-9:
                d_fail_ratio[idx] = fail_login_w / login_w

            # Update state after feature computation
            win14.append(idx)
            dev_w[str(work.at[idx, "device_id"])] += 1.0
            loc_w[str(work.at[idx, "location"])] += 1.0
            tot_w += 1.0
            if str(work.at[idx, "event_type"]).lower() == "login":
                login_w += 1.0
                if not bool(work.at[idx, "success"]):
                    fail_login_w += 1.0
            prev_t = t_cur

    df_a = work.copy()
    df_b = work.copy()
    df_b["device_frequency"] = b_dev_freq
    df_b["location_frequency"] = b_loc_freq
    df_b["failed_login_ratio"] = b_fail_ratio
    df_b["recent_event_count"] = b_24h_count

    df_c = work.copy()
    df_c["device_frequency"] = b_dev_freq
    df_c["location_frequency"] = b_loc_freq
    df_c["recent_event_count"] = c_events_per_day
    df_c["failed_login_ratio"] = b_fail_ratio

    df_d = work.copy()
    df_d["device_frequency"] = d_dev_freq
    df_d["location_frequency"] = d_loc_freq
    df_d["failed_login_ratio"] = d_fail_ratio

    df_e = work.copy()
    df_e["time_since_previous_event"] = e_log_dt
    df_e["recent_event_count"] = e_log_recent

    return {
        "A_cumulative": df_a,
        "B_rolling_14d": df_b,
        "C_time_normalized_rates": df_c,
        "D_exp_decay_7d": df_d,
        "E_log_counts": df_e,
    }


def controlled_adversarial_validation(
    train_post: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    seed: int = 42,
) -> dict[str, object]:
    """Class-balanced, user-group-aware adversarial validation with zero IDs/labels."""
    rng = np.random.default_rng(seed)

    # Balance both domain sizes AND class prevalence (1:1 normal/anomalous cap per domain)
    def _balance_domain(d: pd.DataFrame) -> pd.DataFrame:
        pos = d[d["is_anomalous"] == 1]
        neg = d[d["is_anomalous"] == 0]
        return pd.concat([pos, neg], ignore_index=True)

    # Match domain sizes and positive prevalence by sampling negatives/positives to min common counts
    tr_pos = train_post[train_post["is_anomalous"] == 1]
    te_pos = test_df[test_df["is_anomalous"] == 1]
    tr_neg = train_post[train_post["is_anomalous"] == 0]
    te_neg = test_df[test_df["is_anomalous"] == 0]
    n_pos = min(len(tr_pos), len(te_pos))
    n_neg = min(len(tr_neg), len(te_neg))

    d_tr = pd.concat([
        tr_pos.sample(n=n_pos, random_state=seed),
        tr_neg.sample(n=n_neg, random_state=seed),
    ], ignore_index=True).assign(_domain=0)
    d_te = pd.concat([
        te_pos.sample(n=n_pos, random_state=seed),
        te_neg.sample(n=n_neg, random_state=seed),
    ], ignore_index=True).assign(_domain=1)
    comb = pd.concat([d_tr, d_te], ignore_index=True)
    comb["current_event_failed"] = (~comb["success"].astype(bool)).astype(int)

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_cat = ohe.fit_transform(comb[list(CATEGORICAL_FEATURES)])
    feat_names = list(NUMERIC_FEATURES) + list(ohe.get_feature_names_out(list(CATEGORICAL_FEATURES)))
    X = np.hstack([comb[list(NUMERIC_FEATURES)].to_numpy(dtype=float), X_cat])
    y_dom = comb["_domain"].to_numpy()
    groups = comb["user_id"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    aucs = []
    importances = np.zeros(len(feat_names))
    for tr_i, te_i in gkf.split(X, y_dom, groups=groups):
        clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=seed, n_jobs=-1)
        clf.fit(X[tr_i], y_dom[tr_i])
        probs = clf.predict_proba(X[te_i])[:, 1]
        aucs.append(float(roc_auc_score(y_dom[te_i], probs)))
        importances += clf.feature_importances_ / 5.0

    # Per-feature KS shift between train_post and test_df
    ks_diagnostics = {}
    for col in NUMERIC_FEATURES:
        s1 = d_tr[col].to_numpy(dtype=float)
        s2 = d_te[col].to_numpy(dtype=float)
        stat, pval = ks_2samp(s1, s2)
        ks_diagnostics[col] = {
            "train_mean": round(float(s1.mean()), 4),
            "test_mean": round(float(s2.mean()), 4),
            "ks_stat": round(float(stat), 4),
            "p_value": round(float(pval), 6),
        }

    top_domain_feats = {
        feat_names[i]: round(float(importances[i]), 4)
        for i in np.argsort(-importances)[:8]
    }
    return {
        "balanced_domain_n_per_side": int(len(d_tr)),
        "balanced_pos_per_side": int(n_pos),
        "group_5fold_domain_roc_auc_mean": round(float(np.mean(aucs)), 4),
        "group_5fold_domain_roc_auc_std": round(float(np.std(aucs, ddof=1)), 4),
        "top_domain_feature_importances": top_domain_feats,
        "ks_shift_diagnostics": ks_diagnostics,
    }


def eval_variant(variant_df: pd.DataFrame) -> dict[str, object]:
    work = variant_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["current_event_failed"] = (~work["success"].astype(bool)).astype(int)

    train_end = pd.Timestamp("2026-08-06T00:00:00Z")
    val_end = pd.Timestamp("2026-08-18T00:00:00Z")
    tr = work[work["timestamp"] < train_end].reset_index(drop=True)
    va = work[(work["timestamp"] >= train_end) & (work["timestamp"] < val_end)].reset_index(drop=True)
    te = work[work["timestamp"] >= val_end].reset_index(drop=True)

    tr_post = tr[tr["timestamp"] >= pd.Timestamp("2026-07-22T00:00:00Z")].reset_index(drop=True)
    adv = controlled_adversarial_validation(tr_post, te)

    # Track A Known-User-Temporal RF
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_tr = np.hstack([tr[list(NUMERIC_FEATURES)].to_numpy(float), ohe.fit_transform(tr[list(CATEGORICAL_FEATURES)])])
    X_va = np.hstack([va[list(NUMERIC_FEATURES)].to_numpy(float), ohe.transform(va[list(CATEGORICAL_FEATURES)])])
    X_te = np.hstack([te[list(NUMERIC_FEATURES)].to_numpy(float), ohe.transform(te[list(CATEGORICAL_FEATURES)])])
    y_tr = tr["is_anomalous"].astype(int).to_numpy()
    y_va = va["is_anomalous"].astype(int).to_numpy()
    y_te = te["is_anomalous"].astype(int).to_numpy()

    clf = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_split=5, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    va_s = clf.predict_proba(X_va)[:, 1]
    te_s = clf.predict_proba(X_te)[:, 1]
    thr = select_validation_threshold(y_va, va_s, metric="f1")
    track_a = compute_detailed_metrics(y_te, te_s, thr)

    # Track B Unseen-User 5-fold macro RF
    folds = build_user_disjoint_folds(work, n_folds=5, enrollment_cutoff="2026-07-22T00:00:00Z", seed=42)
    b_f1, b_pr, b_roc = [], [], []
    for f in folds:
        ohe_b = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        Xb_tr = np.hstack([f.train_df[list(NUMERIC_FEATURES)].to_numpy(float), ohe_b.fit_transform(f.train_df[list(CATEGORICAL_FEATURES)])])
        Xb_va = np.hstack([f.val_eval_df[list(NUMERIC_FEATURES)].to_numpy(float), ohe_b.transform(f.val_eval_df[list(CATEGORICAL_FEATURES)])])
        Xb_te = np.hstack([f.test_eval_df[list(NUMERIC_FEATURES)].to_numpy(float), ohe_b.transform(f.test_eval_df[list(CATEGORICAL_FEATURES)])])
        yb_tr = f.train_df["is_anomalous"].astype(int).to_numpy()
        yb_va = f.val_eval_df["is_anomalous"].astype(int).to_numpy()
        yb_te = f.test_eval_df["is_anomalous"].astype(int).to_numpy()
        clf_b = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=5, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced_subsample", random_state=42 + f.fold_index, n_jobs=-1,
        )
        clf_b.fit(Xb_tr, yb_tr)
        tb = select_validation_threshold(yb_va, clf_b.predict_proba(Xb_va)[:, 1], metric="f1")
        mb = compute_detailed_metrics(yb_te, clf_b.predict_proba(Xb_te)[:, 1], tb)
        b_f1.append(float(mb["f1"]))
        b_pr.append(float(mb["pr_auc"]))
        b_roc.append(float(mb["roc_auc"]))

    return {
        "adversarial_validation_controlled": adv,
        "track_a_known_user_temporal": track_a,
        "track_b_unseen_user_5fold_macro": {
            "f1_mean": round(float(np.mean(b_f1)), 4),
            "f1_std": round(float(np.std(b_f1, ddof=1)), 4),
            "pr_auc_mean": round(float(np.mean(b_pr)), 4),
            "roc_auc_mean": round(float(np.mean(b_roc)), 4),
        },
    }


def main() -> None:
    df = pd.read_csv(V2_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    variants = compute_experimental_feature_variants(df)
    variant_results = {name: eval_variant(vdf) for name, vdf in variants.items()}

    # Add Wilson 95% CIs & statistical limitation flags to existing v3 LOSO-Scenario metrics
    v3_audit = json.loads((PROJECT_ROOT / "artifacts" / "experiments" / "v3_audit_results.json").read_text(encoding="utf-8"))
    loso_reconciled = {}
    for scenario, m in v3_audit["loso_all_8_scenarios"].items():
        pos = int(m["positives"])
        tp = int(m["tp"])
        loso_reconciled[scenario] = {
            **m,
            "recall_wilson_95ci": wilson_ci(tp, pos),
            "statistically_limited": pos < 30,
            "limitation_note": "Inadequate positive support (<30 positives); treat as exploratory." if pos < 30 else "Adequate support (>=30 positives).",
        }

    out = {
        "controlled_feature_variants": variant_results,
        "loso_scenario_reconciled": loso_reconciled,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved:", OUT_JSON)
    for k, v in variant_results.items():
        adv = v["adversarial_validation_controlled"]
        ta = v["track_a_known_user_temporal"]
        tb = v["track_b_unseen_user_5fold_macro"]
        print(
            f"{k:24s} | DomAUC={adv['group_5fold_domain_roc_auc_mean']:.4f}±{adv['group_5fold_domain_roc_auc_std']:.4f} "
            f"| TrackA F1={ta['f1']:.4f} PR={ta['pr_auc']:.4f} "
            f"| TrackB F1={tb['f1_mean']:.4f}±{tb['f1_std']:.4f} PR={tb['pr_auc_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
