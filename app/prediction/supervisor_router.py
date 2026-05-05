"""
app/prediction/supervisor_router.py

Routes FastAPI pour l'interface superviseur de validation des pannes.

Endpoints exposés :
    GET  /supervisor/pending          → alertes en attente de validation
    GET  /supervisor/pannes-connues   → liste déroulante des pannes déjà confirmées
    POST /supervisor/confirm          → superviseur confirme une alerte prédite
    POST /supervisor/reject           → superviseur marque une alerte comme fausse
    POST /supervisor/manual           → superviseur saisit une panne non prédite
    GET  /supervisor                  → page HTML de l'interface superviseur

Pattern identique à app/oee/arrets_router.py
"""

import logging
from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional
from datetime import datetime
import os
import subprocess

from app.prediction.supervisor_manager import supervisor_manager
from app.core.database import get_connection

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/supervisor", tags=["supervisor"])


# ─── MODÈLES DE DONNÉES ──────────────────────────────────────────────────────

class ConfirmData(BaseModel):
    machine_id: str
    prediction_id: int
    panne_label: str
    module: str
    niveau_impact: str
    timestamp_panne: str        # format ISO : '2025-05-01T14:35:00'
    confirme_par: str
    notes: Optional[str] = None

class RejectData(BaseModel):
    machine_id: str
    prediction_id: int
    confirme_par: str
    notes: Optional[str] = None

class ManualData(BaseModel):
    machine_id: str
    panne_label: str
    module: str
    niveau_impact: str
    timestamp_panne: str
    confirme_par: str
    notes: Optional[str] = None


class HITLValidationRequest(BaseModel):
    id: int
    label: int
    technician: str


# ─── PAGE HTML ────────────────────────────────────────────────────────────────

@router.get("")
def supervisor_page():
    """Sert la page HTML de l'interface superviseur."""
    return FileResponse("static/superviseur_confirmation.html")


# ─── LECTURE ─────────────────────────────────────────────────────────────────

@router.get("/pending")
def get_pending(machine_id: str = "RG250"):
    """
    Retourne les alertes prédites non encore traitées par le superviseur.
    Appelé au chargement de la page et toutes les 30s pour rafraîchir.
    """
    try:
        rows = supervisor_manager.get_pending_predictions(machine_id)
        # Convertir les datetime en string pour JSON
        for row in rows:
            if row.get("timestamp"):
                row["timestamp"] = str(row["timestamp"])
        return rows
    except Exception as e:
        logger.error(f"[SUPERVISOR_ROUTER] Erreur /pending : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.get("/pannes-connues")
def get_pannes_connues(machine_id: str = "RG250"):
    """
    Retourne la liste des noms de pannes déjà confirmés.
    Utilisé pour peupler la liste déroulante de l'interface.
    """
    try:
        pannes = supervisor_manager.get_known_pannes(machine_id)
        return pannes
    except Exception as e:
        logger.error(f"[SUPERVISOR_ROUTER] Erreur /pannes-connues : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


# ─── ACTIONS SUPERVISEUR ─────────────────────────────────────────────────────

@router.post("/confirm")
def confirm_prediction(data: ConfirmData):
    """
    Superviseur confirme qu'une alerte prédite correspond à une vraie panne.
    Insère dans t_supervisor_labels ET t_training_dataset.
    """
    try:
        label_id = supervisor_manager.confirm_prediction(data.model_dump())
        if label_id:
            logger.info(
                f"[SUPERVISOR_ROUTER] Confirmation : label_id={label_id} "
                f"| panne='{data.panne_label}' | par={data.confirme_par}"
            )
            return {"label_id": label_id, "status": "confirmed"}
        return JSONResponse(status_code=500, content={"detail": "Insertion échouée"})
    except Exception as e:
        logger.error(f"[SUPERVISOR_ROUTER] Erreur /confirm : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.post("/reject")
def reject_prediction(data: RejectData):
    """
    Superviseur marque une alerte comme fausse alarme.
    Insère dans t_supervisor_labels uniquement (pas dans le dataset).
    """
    try:
        label_id = supervisor_manager.reject_prediction(data.model_dump())
        if label_id:
            logger.info(
                f"[SUPERVISOR_ROUTER] Rejet fausse alerte : label_id={label_id} "
                f"| prediction_id={data.prediction_id}"
            )
            return {"label_id": label_id, "status": "rejected"}
        return JSONResponse(status_code=500, content={"detail": "Insertion échouée"})
    except Exception as e:
        logger.error(f"[SUPERVISOR_ROUTER] Erreur /reject : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.post("/manual")
def add_manual_panne(data: ManualData):
    """
    Superviseur saisit une panne qui n'a pas été prédite par les scénarios.
    Insère dans t_supervisor_labels ET t_training_dataset avec etait_predit=0.
    """
    try:
        label_id = supervisor_manager.add_manual_panne(data.model_dump())
        if label_id:
            logger.info(
                f"[SUPERVISOR_ROUTER] Saisie manuelle : label_id={label_id} "
                f"| panne='{data.panne_label}' | par={data.confirme_par}"
            )
            return {"label_id": label_id, "status": "created"}
        return JSONResponse(status_code=500, content={"detail": "Insertion échouée"})
    except Exception as e:
        logger.error(f"[SUPERVISOR_ROUTER] Erreur /manual : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


# ─── HITL (HUMAN-IN-THE-LOOP) VALIDATION ──────────────────────────────────────

def _trigger_retrain_async():
    """Background task to trigger model retraining if script exists."""
    try:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        retrain_script = os.path.join(base, "training", "retrain_model.py")
        if os.path.exists(retrain_script):
            subprocess.Popen(["python", retrain_script], cwd=base)
            logger.info("[SUPERVISOR_ROUTER] Retrain triggered in background")
    except Exception as e:
        logger.warning(f"[SUPERVISOR_ROUTER] Failed to trigger retrain: {e}")


@router.get("/unknown-states")
def get_hitl_unknown_states():
    """
    Retourne les états inconnus flaggés par l'OOD Guard en attente de validation.
    Ces états sont ceux marqués validated_label IS NULL.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM hitl_unknown_states
            WHERE validated_label IS NULL
            ORDER BY timestamp DESC
        """)
        rows = cursor.fetchall()
        columns = [col[0] for col in cursor.description]
        cursor.close()
        conn.close()
        return [dict(zip(columns, row)) for row in rows]
    except Exception as e:
        logger.error(f"[SUPERVISOR_ROUTER] Erreur GET /unknown-states : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.post("/unknown-states/validate")
def validate_hitl_unknown_state(data: HITLValidationRequest, background_tasks: BackgroundTasks):
    """
    Superviseur valide un état inconnu flaggé par l'OOD Guard.
    Met à jour hitl_unknown_states avec la classification et la traçabilité.
    Déclenche un réentraînement en arrière-plan si le script existe.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE hitl_unknown_states
            SET validated_label = ?,
                validated_by = ?,
                validation_timestamp = ?
            WHERE id = ?
        """, (data.label, data.technician, datetime.now(), data.id))
        conn.commit()
        cursor.close()
        conn.close()

        logger.info(
            f"[SUPERVISOR_ROUTER] HITL validation : id={data.id} "
            f"| label={data.label} | validated_by={data.technician}"
        )

        # Trigger retrain in background if available
        background_tasks.add_task(_trigger_retrain_async)

        return {"status": "validated", "id": data.id, "label": data.label}
    except Exception as e:
        logger.error(f"[SUPERVISOR_ROUTER] Erreur POST /unknown-states/validate : {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})