from dataclasses import dataclass

from src.features.behavioral_features import BehavioralFeatures


@dataclass(frozen=True)
class RiskAssessment:
    """Final TRUSTRA risk assessment."""

    score: float
    level: str
    reasons: tuple[str, ...]


class RiskEngine:
    """
    Calculates a normalized behavioral risk score.

    The first version uses transparent weighted scoring.
    """

    WEIGHTS = {
        "failed_login_ratio": 0.25,
        "new_device": 0.20,
        "unusual_hour": 0.15,
        "location_anomaly": 0.20,
        "sensitive_resource_access": 0.20,
    }

    def assess(
        self,
        features: BehavioralFeatures,
        deviation_score: float = 0.0,
    ) -> RiskAssessment:
        """Calculate the overall risk assessment."""

        score = (
            features.failed_login_ratio
            * self.WEIGHTS["failed_login_ratio"]
        )

        score += (
            features.new_device
            * self.WEIGHTS["new_device"]
        )

        score += (
            features.unusual_hour
            * self.WEIGHTS["unusual_hour"]
        )

        score += (
            features.location_anomaly
            * self.WEIGHTS["location_anomaly"]
        )

        score += (
            features.sensitive_resource_access
            * self.WEIGHTS["sensitive_resource_access"]
        )

        # Behavioral deviation contributes 15% to the final score.
        score = (score * 0.85) + (deviation_score * 0.15)

        score = min(max(score, 0.0), 1.0)

        reasons = self._generate_reasons(features, deviation_score)

        return RiskAssessment(
            score=round(score, 4),
            level=self._classify(score),
            reasons=tuple(reasons),
        )

    @staticmethod
    def _classify(score: float) -> str:
        """Convert a numeric score into a threat level."""

        if score >= 0.85:
            return "CRITICAL"

        if score >= 0.60:
            return "HIGH"

        if score >= 0.30:
            return "MEDIUM"

        return "LOW"

    @staticmethod
    def _generate_reasons(
        features: BehavioralFeatures,
        deviation_score: float,
    ) -> list[str]:
        """Generate human-readable reasons for the assessment."""

        reasons: list[str] = []

        if features.failed_login_ratio > 0:
            reasons.append("Failed authentication activity detected.")

        if features.new_device:
            reasons.append("Activity detected from a new device.")

        if features.unusual_hour:
            reasons.append("Activity occurred during an unusual hour.")

        if features.location_anomaly > 0:
            reasons.append("Activity originated from an unusual location.")

        if features.sensitive_resource_access:
            reasons.append("Sensitive resource access detected.")

        if deviation_score > 0:
            reasons.append("Behavior deviates from the user's baseline.")

        if not reasons:
            reasons.append("No significant behavioral risk indicators detected.")

        return reasons