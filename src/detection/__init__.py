"""Independent behavioral sequence detection and evidence attribution layer for TRUSTRA."""

from src.detection.evidence import (
    ContextualEvidence,
    EvidenceReport,
    SequenceFinding,
    build_evidence_report,
)
from src.detection.sequence_engine import BehavioralSequenceEngine, SequenceEvent

__all__ = [
    "BehavioralSequenceEngine",
    "ContextualEvidence",
    "EvidenceReport",
    "SequenceEvent",
    "SequenceFinding",
    "build_evidence_report",
]
