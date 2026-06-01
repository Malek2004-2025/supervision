"""
Monitor Router - Vue unifiée temps réel pour la démo.

Exporte trois sources existantes uniquement :
    - t_events              : dernières alarmes classifiées
    - t_predictions         : alertes prédictives modules
    - hitl_unknown_states   : états OOD + scores cache mémoire
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.core.database import get_connection
from app.prediction.base_scenario import BaseScenario
from app.ml.ood_guard import get_recent_ood_detections
from app.ml.xgboost_guard import xgboost_guard

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/monitor", tags=["monitor"])


class InjectAlertRequest(BaseModel):
    machine_id: str = Field(default="RG250", min_length=1)
    scenario: str = Field(min_length=1)
    snapshot: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None


def _normalize_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    return value


def _fetch_rows(sql: str, params: tuple) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(sql, params)
    columns = [col[0] for col in cursor.description]
    rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    cursor.close()
    conn.close()
    for row in rows:
        for key, value in list(row.items()):
            row[key] = _normalize_value(value)
    return rows


@router.get("")
def monitor_page():
    """Sert la page HTML de monitoring temps réel."""
    return FileResponse("static/monitor.html")


@router.get("/alarms")
def get_recent_classified_alarms(
    machine_id: str = Query("RG250"),
    limit: int = Query(10, ge=1, le=100),
):
    """Retourne les dernières alarmes classifiées depuis t_events."""
    try:
        sql = """
            SELECT TOP (?)
                id,
                machine_id,
                timestamp,
                tag_plc,
                event_code,
                event_type,
                valeur,
                severity,
                predicted_criticality,
                classification_method,
                shift,
                created_at
            FROM t_events
            WHERE machine_id = ?
            ORDER BY timestamp DESC
        """
        return _fetch_rows(sql, (limit, machine_id))
    except Exception as e:
        logger.error(f"[MONITOR] Erreur lecture alarmes classifiées : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.get("/predictions")
def get_predictive_alerts(
    machine_id: str = Query("RG250"),
    limit: int = Query(10, ge=1, le=100),
):
    """Retourne les dernières alertes prédictives depuis t_predictions."""
    try:
        sql = """
            SELECT TOP (?)
                id,
                machine_id,
                timestamp,
                scenario_nom,
                module,
                composant,
                panne_cible,
                niveau,
                severite,
                valeur_actuelle,
                valeur_normale,
                tendance,
                temps_restant_min,
                message,
                shift,
                created_at
            FROM t_predictions
            WHERE machine_id = ?
            ORDER BY timestamp DESC
        """
        return _fetch_rows(sql, (limit, machine_id))
    except Exception as e:
        logger.error(f"[MONITOR] Erreur lecture alertes prédictives : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.get("/ood-states")
def get_ood_states(
    limit: int = Query(10, ge=1, le=100),
):
    """Retourne les états OOD en attente de validation, enrichis avec les scores mémoire."""
    try:
        sql = """
            SELECT TOP (?)
                *
            FROM hitl_unknown_states
            WHERE validated_label IS NULL
            ORDER BY timestamp DESC
        """
        rows = _fetch_rows(sql, (limit,))

        recent_cache = {
            item.get("id"): item
            for item in get_recent_ood_detections(limit * 5)
            if item.get("id") is not None
        }

        enriched: List[Dict[str, Any]] = []
        for row in rows:
            cached = recent_cache.get(row.get("id"), {})
            mahalanobis = cached.get("mahalanobis") or {}
            isolation_forest = cached.get("isolation_forest") or {}

            row["mahalanobis_distance"] = mahalanobis.get("distance")
            row["mahalanobis_threshold"] = mahalanobis.get("threshold")
            row["mahalanobis_passed"] = mahalanobis.get("passed")
            row["isolation_forest_score"] = isolation_forest.get("anomaly_score")
            row["isolation_forest_passed"] = isolation_forest.get("passed")
            row["ood_final_status"] = cached.get("final_status")
            row["ood_confidence"] = cached.get("confidence", {}).get("confidence") if isinstance(cached.get("confidence"), dict) else None
            enriched.append(row)

        return enriched
    except Exception as e:
        logger.error(f"[MONITOR] Erreur lecture OOD states : {e}")
        fallback = get_recent_ood_detections(limit)
        if fallback:
            return fallback
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.post("/inject-alert")
def inject_alert(payload: InjectAlertRequest):
    """
    Injecte une alerte prédictive dans le garde XGBoost.

    Body JSON attendu:
        {
          "machine_id": "RG250",
          "scenario": "derive_flowmetre",
          "snapshot": { ... },
          "result": { ... }
        }
    """
    try:
        snapshot = payload.snapshot or {}
        ordered_snapshot = {
            key: snapshot.get(key)
            for key in BaseScenario.FEATURE_SNAPSHOT_KEYS
        }
        snapshot_keys = len([value for value in ordered_snapshot.values() if value is not None])

        logger.info(
            f"[XGBOOST_GUARD] inject-alert | scenario={payload.scenario} | "
            f"snapshot_keys={snapshot_keys}"
        )

        verdict = xgboost_guard.evaluate(
            machine_id=payload.machine_id,
            snapshot=ordered_snapshot,
            result=payload.result,
        )

        logger.info(
            f"[XGBOOST_GUARD] inject-alert | scenario={payload.scenario} | "
            f"verdict={'ACCEPTE' if verdict.get('allowed') else 'REJETE'} | "
            f"reason={verdict.get('reason')} | label={verdict.get('label')} | "
            f"confidence={verdict.get('confidence')}"
        )

        return {
            "scenario": payload.scenario,
            "machine_id": payload.machine_id,
            "snapshot_keys": snapshot_keys,
            **verdict,
        }
    except Exception as e:
        logger.error(f"[MONITOR] Erreur POST /inject-alert : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})