"""
Reliability Router - Endpoints pour consulter les KPI de fiabilité (MTBF/MTTR).

Endpoints:
    GET /api/reliability/latest     → Derniers KPI
    GET /api/reliability/range      → KPI sur une plage de dates (Power BI)
    GET /api/reliability/all        → Tous les KPI (optionnel)
"""

import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.oee.reliability_calculator import reliability_calculator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/reliability", tags=["reliability"])


# ── Modèles Pydantic ──────────────────────────────────────────────────────────

class ReliabilityRecord(BaseModel):
    date: str
    nb_arrets: int
    mttr_minutes: float
    mtbf_heures: float
    total_heures_arret: float


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.get("/latest", response_model=ReliabilityRecord)
def get_latest_reliability() -> Dict[str, Any]:
    """
    Retourne les derniers KPI de fiabilité persistés.
    Utile pour afficher un résumé en temps quasi-réel.
    """
    result = reliability_calculator.get_latest()
    if not result:
        return {
            "date": datetime.now().date().isoformat(),
            "nb_arrets": 0,
            "mttr_minutes": 0.0,
            "mtbf_heures": 0.0,
            "total_heures_arret": 0.0,
        }
    return result


@router.get("/range", response_model=List[ReliabilityRecord])
def get_reliability_range(
    start_date: str = Query(..., description="Date de début (YYYY-MM-DD)"),
    end_date: str = Query(
        None,
        description="Date de fin (YYYY-MM-DD), par défaut aujourd'hui",
    ),
) -> List[Dict[str, Any]]:
    """
    Retourne les KPI de fiabilité sur une plage de dates.
    Idéal pour Power BI : brancher directement cette endpoint en source de données.

    Exemple:
        /api/reliability/range?start_date=2026-04-01&end_date=2026-05-05
    """
    if not end_date:
        end_date = datetime.now().date().isoformat()

    try:
        # Valider format dates
        datetime.strptime(start_date, "%Y-%m-%d")
        datetime.strptime(end_date, "%Y-%m-%d")
    except ValueError as e:
        logger.error(f"[RELIABILITY] Format date invalide : {e}")
        return []

    result = reliability_calculator.get_range(start_date, end_date)
    return result if result else []


@router.get("/summary")
def get_reliability_summary(
    days: int = Query(30, description="Nombre de jours à résumer"),
) -> Dict[str, Any]:
    """
    Retourne un résumé agrégé sur N jours (MTBF moyen, MTTR moyen, etc.).
    Utile pour un KPI de tableau de bord.
    """
    end_date = datetime.now().date().isoformat()
    start_date = (datetime.now() - timedelta(days=days)).date().isoformat()

    records = reliability_calculator.get_range(start_date, end_date)

    if not records:
        return {
            "period_days": days,
            "start_date": start_date,
            "end_date": end_date,
            "total_records": 0,
            "avg_mttr_minutes": 0.0,
            "avg_mtbf_heures": 0.0,
            "total_arrets": 0,
        }

    total_records = len(records)
    total_arrets = sum(r["nb_arrets"] for r in records)
    avg_mttr = sum(r["mttr_minutes"] for r in records) / total_records
    avg_mtbf = sum(r["mtbf_heures"] for r in records) / total_records

    return {
        "period_days": days,
        "start_date": start_date,
        "end_date": end_date,
        "total_records": total_records,
        "total_arrets": total_arrets,
        "avg_mttr_minutes": round(avg_mttr, 2),
        "avg_mtbf_heures": round(avg_mtbf, 2),
    }
