from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import select
from sqlalchemy.exc import InterfaceError, OperationalError, TimeoutError as SQLAlchemyTimeoutError
import psycopg

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes.events import router as events_router
from src.api.routes.alerts import router as alerts_router
from src.api.routes.baselines import router as baselines_router
from src.api.routes.user_events import router as user_events_router
from src.api.routes.users import router as users_router
from src.api.routes.auth import router as auth_router
from src.api.routes.audit import router as audit_router
from src.api.routes.operations import router as operations_router
from apps.api.schemas import RiskAnalysisRequest, RiskAnalysisResponse
from src.ml.artifacts import load_trustra_artifact
from src.ml.hybrid_inference import HybridRiskInference
from src.ml.inference import RandomForestInference
from src.security.auth import require_roles
from src.db.database import engine, get_db
from src.core.config import settings
from src.db.models.audit_log import AuditLog
from src.db.models.user_account import UserAccount
from src.db.models.user import User
from src.db.models.baseline import BehaviorBaseline
from src.features.baseline import UserBehaviorBaseline
from sqlalchemy.orm import Session


APP_VERSION = "0.1.0"

ARTIFACT_PATH = settings.model_artifact_path
MIGRATION_HEAD = ScriptDirectory.from_config(
    Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
).get_current_head()


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifact = load_trustra_artifact(ARTIFACT_PATH)
    artifact_fingerprint = hashlib.sha256(ARTIFACT_PATH.read_bytes()).hexdigest()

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
    hybrid_inference.artifact_fingerprint = artifact_fingerprint
    app.state.ready = True

    yield

    app.state.ready = False


app = FastAPI(
    title="TRUSTRA API",
    description="Behavioral Threat & Identity Risk Engine API",
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["Content-Type", "Authorization", "X-TRUSTRA-Ingestion-Key"],
)

DATABASE_UNAVAILABLE_MESSAGE = "TRUSTRA is temporarily unable to connect to its database. Please try again shortly."


def _database_unavailable_response(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": DATABASE_UNAVAILABLE_MESSAGE},
        headers={"Retry-After": "5"},
    )


for _exc_type in (
    OperationalError,
    InterfaceError,
    SQLAlchemyTimeoutError,
    psycopg.OperationalError,
    psycopg.InterfaceError,
):
    app.add_exception_handler(_exc_type, _database_unavailable_response)

app.include_router(users_router)
app.include_router(auth_router)
app.include_router(audit_router)
app.include_router(operations_router)
app.include_router(events_router)
app.include_router(user_events_router)
app.include_router(alerts_router)
app.include_router(baselines_router)


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    ready = bool(
        getattr(
            request.app.state,
            "ready",
            False,
        )
    )

    migration_revision = None
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")
            database_ready = True
            migration_revision = MigrationContext.configure(connection).get_current_revision()
    except Exception:
        database_ready = False
    schema_ready = database_ready and migration_revision == MIGRATION_HEAD
    ingestion_ready = bool(settings.ingestion_api_key.get_secret_value())
    status = "ok" if ready and schema_ready and ingestion_ready else ("starting" if not ready else "degraded")

    return {
        "status": status,
        "service": "trustra-api",
        "version": APP_VERSION,
        "environment": settings.environment,
        "analysis_mode": settings.analysis_mode,
        "model_loaded": ready,
        "database_ready": database_ready,
        "schema_ready": schema_ready,
        "migration_revision": migration_revision,
        "ingestion_ready": ingestion_ready,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }


@app.get("/model")
def model_info(request: Request) -> dict[str, object]:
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
    ml_inference = request.app.state.ml_inference
    hybrid_inference = request.app.state.hybrid_inference

    fusion_config = hybrid_inference.fusion.config

    return {
        "status": "ready",
        "model_loaded": True,
        "artifact_schema_version": artifact["schema_version"],
        "artifact_created_at": artifact["created_at"],
        "artifact_fingerprint": getattr(hybrid_inference, "artifact_fingerprint", None),
        "random_forest": {
            "threshold": ml_inference.model.threshold,
            "n_estimators": ml_inference.model.model.n_estimators,
            "max_depth": ml_inference.model.model.max_depth,
        },
        "fusion": {
            "weights": dict(fusion_config.weights),
            "threshold": fusion_config.threshold,
        },
        "baseline_users": len(
            hybrid_inference.baselines
        ),
    }


@app.post(
    "/risk/analyze",
    response_model=RiskAnalysisResponse,
)
def analyze_risk(
    payload: RiskAnalysisRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: UserAccount = Depends(require_roles("admin", "analyst")),
) -> RiskAnalysisResponse:
    if not getattr(
        request.app.state,
        "ready",
        False,
    ):
        raise HTTPException(
            status_code=503,
            detail="TRUSTRA model is not ready.",
        )

    current_event, history = payload.to_domain_objects()

    inference: HybridRiskInference = (
        request.app.state.hybrid_inference
    )

    user = db.scalar(select(User).where(User.external_id == current_event.user_id))
    if user is None:
        raise HTTPException(status_code=404, detail="Monitored user not found.")
    database_baseline = db.scalar(select(BehaviorBaseline).where(BehaviorBaseline.user_id == user.id))
    if database_baseline is None or database_baseline.maturity != "mature":
        raise HTTPException(status_code=422, detail="A mature, confirmed database baseline is required for risk analysis.")
    source_end = datetime.fromisoformat(database_baseline.profile["last_event_at"])
    if current_event.timestamp <= source_end:
        raise HTTPException(status_code=422, detail="The event must be later than the baseline's latest source event.")
    baseline = UserBehaviorBaseline(
        user_id=current_event.user_id,
        average_failed_login_ratio=database_baseline.average_failed_login_ratio,
        average_location_anomaly=database_baseline.average_location_anomaly,
        known_devices=set(database_baseline.known_devices),
        known_locations=set(database_baseline.known_locations),
        usual_hours=set(database_baseline.usual_hours),
        event_type_rates=database_baseline.profile.get("event_type_rates", {}),
    )
    baselines = dict(inference.baselines)
    baselines[current_event.user_id] = baseline
    inference = HybridRiskInference(ml_inference=inference.ml_inference, fusion=inference.fusion, baselines=baselines, risk_engine=inference.risk_engine)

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

    db.add(AuditLog(actor_account_id=actor.id, action="analyze_risk", resource_type="monitored_user", resource_id=current_event.user_id, audit_metadata={"event_type": current_event.event_type, "decision": "ANOMALOUS" if result.is_anomalous else "NORMAL"}))
    db.commit()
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
