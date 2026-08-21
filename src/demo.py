from datetime import datetime

from src.core.pipeline import TrustraPipeline
from src.data.event import BehavioralEvent
from src.features.baseline import UserBehaviorBaseline
from src.features.behavioral_features import BehavioralFeatures


def main() -> None:
    user_id = "user_001"

    # Establish the user's normal behavior.
    baseline = UserBehaviorBaseline(user_id=user_id)

    baseline.update(
        BehavioralFeatures(),
        device_id="device_known",
        location="Ahmedabad",
        hour=10,
    )


    # Simulate a suspicious event check behaviour
    events = [
        BehavioralEvent(
            user_id=user_id,
            event_type="login",
            timestamp=datetime(2026, 8, 19, 23, 30),
            device_id="device_new",
            location="Mumbai",
            success=False,
        )
    ]

    result = TrustraPipeline().analyze(
        events,
        baseline,
    )


    print("\n" + "=" * 50)
    print("              TRUSTRA")
    print(" Behavioral Threat & Identity Risk Engine")
    print("=" * 50)

    print(f"\nRisk Score : {result.assessment.score:.2f}")
    print(f"Threat     : {result.assessment.level}")

    print("\nWhy?")
    for reason in result.explanation.factors:
        print(f"  • {reason}")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()