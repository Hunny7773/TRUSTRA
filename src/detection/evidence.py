"""Structured separation of ML, rule, baseline, sequence, and contextual detection evidence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SequenceFinding:
    """One evidence-backed finding from BehavioralSequenceEngine."""

    rule_id: str
    title: str
    severity: str
    confidence: str
    summary: str
    mitre_detection_strategy: str
    ocsf_class_uid: int
    correlating_event_ids: tuple[str, ...]
    required_fields: tuple[str, ...]


@dataclass(frozen=True)
class ContextualEvidence:
    """Telemetry quality and provenance context for an event."""

    timezone_source: str
    device_present: bool
    location_present: bool
    session_id_present: bool
    auth_method_present: bool
    resource_sensitivity_present: bool
    data_confidence: str


@dataclass(frozen=True)
class EvidenceReport:
    """Complete, strictly attributed explanation separating every detection signal."""

    ml_score: float
    ml_weight: float
    ml_contributed_to_score: bool
    rule_score: float
    rule_level: str
    rule_weight: float
    rule_contributed_to_score: bool
    baseline_deviation: float
    baseline_version: int | None
    sequence_findings: tuple[SequenceFinding, ...]
    contextual_evidence: ContextualEvidence
    final_score: float
    threshold: float
    decision: str
    score_contributors: tuple[str, ...]
    informational_signals: tuple[str, ...]
    reasons: tuple[str, ...]


def compute_data_confidence(
    *,
    device_present: bool,
    location_present: bool,
    timezone_source: str,
    session_id_present: bool,
) -> str:
    """Classify telemetry completeness without inventing missing values."""
    score = int(device_present) + int(location_present) + int(timezone_source == "trusted_iana_timezone") + int(session_id_present)
    if score >= 3:
        return "high"
    if score >= 2:
        return "medium"
    return "low"


def build_evidence_report(
    *,
    ml_score: float,
    ml_weight: float,
    rule_score: float,
    rule_level: str,
    rule_reasons: tuple[str, ...],
    rule_weight: float,
    baseline_deviation: float,
    baseline_version: int | None,
    sequence_findings: tuple[SequenceFinding, ...],
    contextual_evidence: ContextualEvidence,
    final_score: float,
    threshold: float,
    decision: str,
) -> EvidenceReport:
    """Build an auditable report that NEVER claims zero-weight components altered the score."""
    ml_used = ml_weight > 0.0
    rule_used = rule_weight > 0.0

    contributors: list[str] = []
    informational: list[str] = []
    reasons: list[str] = []

    if ml_used:
        contributors.append(f"random_forest (weight={ml_weight:.2f}, score={ml_score:.4f})")
        reasons.append(f"Random Forest anomaly score {ml_score:.4f} contributed weight {ml_weight:.2f} to the final score.")
    else:
        informational.append(f"random_forest (weight=0.00, score={ml_score:.4f}, informational only)")

    if rule_used:
        contributors.append(f"behavioral_risk (weight={rule_weight:.2f}, score={rule_score:.4f})")
        reasons.extend(rule_reasons)
    else:
        informational.append(f"behavioral_risk (weight=0.00, score={rule_score:.4f}, informational only)")

    if sequence_findings:
        informational.extend(f"sequence:{f.rule_id} ({f.severity})" for f in sequence_findings)
        for finding in sequence_findings:
            reasons.append(f"[Sequence {finding.rule_id}] {finding.summary}")

    if contextual_evidence.data_confidence == "low":
        reasons.append("Telemetry confidence is low due to missing device, location, session, or timezone context.")

    return EvidenceReport(
        ml_score=ml_score,
        ml_weight=ml_weight,
        ml_contributed_to_score=ml_used,
        rule_score=rule_score,
        rule_level=rule_level,
        rule_weight=rule_weight,
        rule_contributed_to_score=rule_used,
        baseline_deviation=baseline_deviation,
        baseline_version=baseline_version,
        sequence_findings=sequence_findings,
        contextual_evidence=contextual_evidence,
        final_score=final_score,
        threshold=threshold,
        decision=decision,
        score_contributors=tuple(contributors),
        informational_signals=tuple(informational),
        reasons=tuple(reasons),
    )
