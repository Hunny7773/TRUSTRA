from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from apps.api.schemas import (
    RiskAnalysisRequest,
    RiskAnalysisResponse,
)

from src.ml.artifacts import load_trustra_artifact
from src.ml.hybrid_inference import HybridRiskInference
from src.ml.inference import RandomForestInference


APP_VERSION = "0.1.0"

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

ARTIFACT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "trustra_model.joblib"
)


@asynccontextmanager
async def lifespan(
    app: FastAPI,
):
    """
    Load the frozen TRUSTRA artifact once
    when the API starts.
    """

    artifact = load_trustra_artifact(
        ARTIFACT_PATH
    )

    ml_inference = RandomForestInference(
        artifact["random_forest"]
    )

    hybrid_inference = HybridRiskInference(
        ml_inference=ml_inference,
        fusion=artifact["score_fusion"],
        baselines=artifact["baselines"],
    )

    app.state.artifact = artifact
    app.state.ml_inference = ml_inference
    app.state.hybrid_inference = hybrid_inference
    app.state.ready = True

    yield

    app.state.ready = False


app = FastAPI(
    title="TRUSTRA API",
    description=(
        "Behavioral Threat & Identity Risk Engine API"
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)


# ------------------------------------------------------------------
# Development CORS configuration
# ------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health(
    request: Request,
) -> dict[str, object]:
    """Return TRUSTRA API health information."""

    ready = bool(
        getattr(
            request.app.state,
            "ready",
            False,
        )
    )

    return {
        "status": (
            "ok"
            if ready
            else "starting"
        ),
        "service": "trustra-api",
        "version": APP_VERSION,
        "model_loaded": ready,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }


@app.get("/model")
def model_info(
    request: Request,
) -> dict[str, object]:
    """Return metadata about the loaded TRUSTRA model."""

    if not getattr(
        request.app.state,
        "ready",
        False,
    ):
        return {
            "status": "not_ready",
            "model_loaded": False,
        }

    artifact = request.app.state.artifact

    ml_inference = (
        request.app.state.ml_inference
    )

    hybrid_inference = (
        request.app.state.hybrid_inference
    )

    fusion_config = (
        hybrid_inference
        .fusion
        .config
    )

    return {
        "status": "ready",
        "model_loaded": True,
        "artifact_schema_version": (
            artifact["schema_version"]
        ),
        "artifact_created_at": (
            artifact["created_at"]
        ),
        "random_forest": {
            "threshold": (
                ml_inference
                .model
                .threshold
            ),
            "n_estimators": (
                ml_inference
                .model
                .model
                .n_estimators
            ),
            "max_depth": (
                ml_inference
                .model
                .model
                .max_depth
            ),
        },
        "fusion": {
            "weights": dict(
                fusion_config.weights
            ),
            "threshold": (
                fusion_config.threshold
            ),
        },
        "baseline_users": len(
            hybrid_inference
            .baselines
        ),
    }


@app.post(
    "/risk/analyze",
    response_model=RiskAnalysisResponse,
)
def analyze_risk(
    payload: RiskAnalysisRequest,
    request: Request,
) -> RiskAnalysisResponse:
    """
    Analyze one behavioral event using
    the saved TRUSTRA hybrid inference engine.
    """

    if not getattr(
        request.app.state,
        "ready",
        False,
    ):
        raise HTTPException(
            status_code=503,
            detail="TRUSTRA model is not ready.",
        )

    current_event, history = (
        payload.to_domain_objects()
    )

    inference: HybridRiskInference = (
        request.app.state.hybrid_inference
    )

    try:
        result = inference.predict_event(
            current_event,
            history,
        )

    except RuntimeError as exc:
        message = str(exc)

        if "No baseline exists" in message:
            raise HTTPException(
                status_code=404,
                detail=message,
            ) from exc

        raise HTTPException(
            status_code=400,
            detail=message,
        ) from exc

    return RiskAnalysisResponse(
        user_id=current_event.user_id,
        event_type=current_event.event_type,
        timestamp=current_event.timestamp,
        ml_anomaly_score=result.ml_anomaly_score,
        ml_anomalous=result.ml_anomalous,
        behavioral_score=result.behavioral_score,
        behavioral_deviation=result.behavioral_deviation,
        behavioral_level=result.behavioral_level,
        hybrid_score=result.fused_score,
        threshold=result.threshold,
        is_anomalous=result.is_anomalous,
        decision=(
            "ANOMALOUS"
            if result.is_anomalous
            else "NORMAL"
        ),
        reasons=result.reasons,
    )