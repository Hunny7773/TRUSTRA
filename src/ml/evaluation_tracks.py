"""Multi-track ML evaluation utilities for TRUSTRA (Track A temporal, Track B unseen users, Track C unseen scenarios)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.features.baseline import UserBehaviorBaseline
from src.ml.hybrid_training import _row_to_features, calculate_behavioral_scores
from src.ml.score_fusion import ScoreFusion


def compute_detailed_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Compute threshold-dependent and ranking metrics including F2 and alert rate."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    preds = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    f2 = float(5 * precision * recall / (4 * precision + recall)) if (4 * precision + recall) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) else 0.0
    accuracy = float((tp + tn) / len(y)) if len(y) else 0.0
    prevalence = float(y.mean()) if len(y) else 0.0
    alert_rate = float(preds.mean()) if len(y) else 0.0
    has_both = len(set(y.tolist())) == 2
    roc_auc = float(roc_auc_score(y, s)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y, s)) if has_both else float("nan")
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "prevalence": round(prevalence, 4),
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
        "specificity": round(specificity, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "roc_auc": round(roc_auc, 4) if has_both else None,
        "pr_auc": round(pr_auc, 4) if has_both else None,
        "alert_rate": round(alert_rate, 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def select_validation_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    metric: str = "f1",
) -> float:
    """Select an operating threshold on validation data only."""
    best_t = 0.5
    best_val = -1.0
    for t in np.arange(0.05, 0.955, 0.01):
        t_r = float(round(t, 2))
        m = compute_detailed_metrics(y_true, scores, t_r)
        val = float(m[metric])
        if val > best_val or (np.isclose(val, best_val) and t_r < best_t):
            best_val = val
            best_t = t_r
    return best_t


def build_normal_enrollment_baselines(
    enrollment_df: pd.DataFrame,
    *,
    include_event_type_rates: bool = True,
) -> dict[str, UserBehaviorBaseline]:
    """Build per-user normal-only baselines mirroring production BaselineService semantics."""
    baselines: dict[str, UserBehaviorBaseline] = {}
    data = enrollment_df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values("timestamp", kind="mergesort")

    for uid, group in data.groupby("user_id"):
        user_id = str(uid)
        normal_rows = group[(group["is_anomalous"].astype(int) == 0) & (group["success"].astype(bool))]
        if normal_rows.empty:
            continue
        baseline = UserBehaviorBaseline(user_id=user_id)
        for _, row in normal_rows.iterrows():
            features = _row_to_features(row)
            ts = pd.Timestamp(row["timestamp"])
            baseline.update(
                features,
                device_id=str(row["device_id"]),
                location=str(row["location"]),
                hour=int(ts.hour),
            )
        if include_event_type_rates:
            counts = normal_rows["event_type"].astype(str).value_counts()
            total = float(len(normal_rows))
            baseline.event_type_rates = {str(k): float(v) / total for k, v in counts.items()}
        baselines[user_id] = baseline
    return baselines


@dataclass(frozen=True)
class UserFoldSplit:
    fold_index: int
    train_users: tuple[str, ...]
    val_users: tuple[str, ...]
    test_users: tuple[str, ...]
    train_df: pd.DataFrame
    val_enroll_df: pd.DataFrame
    val_eval_df: pd.DataFrame
    test_enroll_df: pd.DataFrame
    test_eval_df: pd.DataFrame


def build_user_disjoint_folds(
    df: pd.DataFrame,
    *,
    n_folds: int = 5,
    enrollment_cutoff: str = "2026-07-22T00:00:00Z",
    seed: int = 42,
) -> list[UserFoldSplit]:
    """Create disjoint user folds with strict pre-evaluation normal enrollment windows."""
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    cutoff = pd.Timestamp(enrollment_cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")

    users = sorted(work["user_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(users).tolist()
    buckets = [sorted(shuffled[i::n_folds]) for i in range(n_folds)]

    folds: list[UserFoldSplit] = []
    for f_idx in range(n_folds):
        test_u = buckets[f_idx]
        val_u = buckets[(f_idx + 1) % n_folds]
        train_u = sorted(set(users) - set(test_u) - set(val_u))

        train_df = work[work["user_id"].isin(train_u)].sort_values("timestamp").reset_index(drop=True)
        val_all = work[work["user_id"].isin(val_u)]
        test_all = work[work["user_id"].isin(test_u)]

        val_enroll = val_all[val_all["timestamp"] < cutoff].reset_index(drop=True)
        val_eval = val_all[val_all["timestamp"] >= cutoff].reset_index(drop=True)
        test_enroll = test_all[test_all["timestamp"] < cutoff].reset_index(drop=True)
        test_eval = test_all[test_all["timestamp"] >= cutoff].reset_index(drop=True)

        folds.append(
            UserFoldSplit(
                fold_index=f_idx,
                train_users=tuple(train_u),
                val_users=tuple(val_u),
                test_users=tuple(test_u),
                train_df=train_df,
                val_enroll_df=val_enroll,
                val_eval_df=val_eval,
                test_enroll_df=test_enroll,
                test_eval_df=test_eval,
            )
        )
    return folds


def fit_score_fusion_variant(
    rf_val_scores: np.ndarray,
    beh_val_scores: np.ndarray,
    val_y: np.ndarray,
    *,
    fixed_weights: Mapping[str, float] | None = None,
    weight_step: float = 0.05,
    threshold_metric: str = "f1",
) -> tuple[ScoreFusion, dict[str, float | int]]:
    """Fit percentile normalizers and select weights/threshold on validation data only."""
    fusion = ScoreFusion(model_names=["random_forest", "behavioral_risk"])
    val_map = {"random_forest": rf_val_scores, "behavioral_risk": beh_val_scores}
    fusion.fit_normalizers(val_map)

    if fixed_weights is not None:
        fused = fusion.fuse(val_map, weights=dict(fixed_weights))
        t = select_validation_threshold(val_y, fused, metric=threshold_metric)
        fusion.set_config(weights=dict(fixed_weights), threshold=t)
        return fusion, compute_detailed_metrics(val_y, fused, t)

    best_cfg: tuple[float, float, float] | None = None
    best_rank = (-1.0, -1.0, 1.0)
    best_metrics: dict[str, float | int] = {}
    for bw in np.arange(0.0, 1.0 + weight_step / 2.0, weight_step):
        bw_r = float(round(bw, 4))
        rw_r = float(round(1.0 - bw_r, 4))
        fused = fusion.fuse(val_map, weights={"random_forest": rw_r, "behavioral_risk": bw_r})
        t = select_validation_threshold(val_y, fused, metric=threshold_metric)
        m = compute_detailed_metrics(val_y, fused, t)
        pr = float(m["pr_auc"] or 0.0)
        rank = (float(m[threshold_metric]), pr, -t)
        if rank > best_rank:
            best_rank = rank
            best_cfg = (rw_r, bw_r, t)
            best_metrics = m
    assert best_cfg is not None
    fusion.set_config(
        weights={"random_forest": best_cfg[0], "behavioral_risk": best_cfg[1]},
        threshold=best_cfg[2],
    )
    return fusion, best_metrics


def per_group_breakdown(
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    group_col: str,
) -> dict[str, dict[str, float | int]]:
    """Compute per-user, per-event-type, or per-scenario error statistics."""
    preds = (np.asarray(scores, dtype=float) >= threshold).astype(int)
    y = df["is_anomalous"].astype(int).to_numpy()
    out: dict[str, dict[str, float | int]] = {}
    for key, idx in df.groupby(group_col).groups.items():
        pos_idx = df.index.get_indexer(idx)
        yk = y[pos_idx]
        pk = preds[pos_idx]
        tp = int(((pk == 1) & (yk == 1)).sum())
        fp = int(((pk == 1) & (yk == 0)).sum())
        fn = int(((pk == 0) & (yk == 1)).sum())
        tn = int(((pk == 0) & (yk == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        out[str(key)] = {
            "n": int(len(yk)),
            "pos": int(yk.sum()),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    return out
