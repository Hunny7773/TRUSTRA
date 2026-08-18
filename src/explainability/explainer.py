from dataclasses import dataclass

from src.models.risk_engine import RiskAssessment


@dataclass(frozen=True)
class RiskExplanation:
    """Human-readable explanation of a TRUSTRA risk assessment."""

    summary: str
    factors: tuple[str, ...]


def explain_assessment(
    assessment: RiskAssessment,
) -> RiskExplanation:
    """Convert a risk assessment into an understandable explanation."""

    summary = (
        f"TRUSTRA classified this activity as "
        f"{assessment.level} risk with a score of {assessment.score:.2f}."
    )

    return RiskExplanation(
        summary=summary,
        factors=assessment.reasons,
    )