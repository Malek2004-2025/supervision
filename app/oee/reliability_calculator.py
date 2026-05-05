"""
Reliability Calculator - Calcul et persistance du MTBF/MTTR journaliers.

Rôle:
    Calcule les indicateurs de fiabilité (MTBF, MTTR) du jour.
    Les persiste dans t_reliability pour consultation Power BI.

Fonctionnalités principales:
    - Calcul MTBF : temps moyen entre les défaillances (vraies pannes)
    - Calcul MTTR : temps moyen de réparation (vraies pannes)
    - Filtre automatique : cause_criticality = 2 (STATE_ALARM uniquement)
    - Persistance quotidienne dans t_reliability
    - Appel depuis main.py à chaque fin de jour

Tables utilisées :
    - t_downtime : source des arrêts
    - t_machine_state : durée totale de fonctionnement
    - t_reliability : destination des KPI calculés

Points d'implémentation clés:
    - tick() appelé depuis main.py à chaque fin de journée
    - Calcul du jour précédent (pour éviter données incomplètes)
    - Singleton global pour persistance d'état
    - Logging KPI calculés
"""

import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

from app.core.database import get_connection
from app.core.config import settings

logger = logging.getLogger(__name__)

MACHINE_ID = "RG250"


class ReliabilityCalculator:
    """
    Calcule et persiste les indicateurs de fiabilité (MTBF/MTTR).
    """

    def __init__(self):
        self._last_calculated_date: Optional[str] = None

    def tick(self) -> None:
        """
        Appelé depuis main.py chaque cycle.
        Calcule et persiste MTBF/MTTR si la date a changé.
        """
        today = datetime.now().date().isoformat()

        # Éviter de recalculer plusieurs fois le même jour
        if self._last_calculated_date == today:
            return

        # Calculer pour le jour précédent (données complètes)
        yesterday = (datetime.now().date() - timedelta(days=1)).isoformat()

        try:
            result = self._calculate_daily_reliability(yesterday)
            if result:
                self._save_reliability(yesterday, result)
                self._last_calculated_date = today
                logger.info(
                    f"[RELIABILITY] {yesterday} : "
                    f"MTBF={result.get('mtbf_heures', 0):.1f}h, "
                    f"MTTR={result.get('mttr_minutes', 0):.1f}min, "
                    f"nb_arrets={result.get('nb_arrets', 0)}"
                )
        except Exception as e:
            logger.error(f"[RELIABILITY] Erreur calcul fiabilité : {e}", exc_info=True)

    def _calculate_daily_reliability(self, date_str: str) -> Optional[Dict[str, Any]]:
        """
        Calcule MTBF et MTTR pour une journée donnée.
        Filtre sur les vraies pannes (cause_criticality = 2).
        """
        conn = get_connection()
        cursor = conn.cursor()

        # Requête 1 : Nombre d'arrêts et MTBF
        cursor.execute("""
            SELECT
                COUNT(*) AS nb_arrets,
                SUM(duration_minutes) / 60.0 AS total_heures_arret,
                (
                    SELECT ISNULL(SUM(duration_seconds), 0) / 3600.0
                    FROM t_machine_state
                    WHERE machine_id = ?
                      AND state = 'STATE_RUN'
                      AND CAST(timestamp AS DATE) = ?
                ) / NULLIF(CAST(COUNT(*) AS FLOAT), 0) AS mtbf_heures
            FROM t_downtime
            WHERE machine_id = ?
              AND CAST(start_time AS DATE) = ?
              AND end_time IS NOT NULL
              AND cause_criticality = 2
        """, MACHINE_ID, date_str, MACHINE_ID, date_str)

        row = cursor.fetchone()
        if not row:
            conn.close()
            return None

        nb_arrets = row[0] or 0
        total_heures_arret = row[1] or 0.0
        mtbf_heures = row[2] or 0.0

        # Requête 2 : MTTR
        cursor.execute("""
            SELECT AVG(duration_minutes) AS mttr_minutes
            FROM t_downtime
            WHERE machine_id = ?
              AND CAST(start_time AS DATE) = ?
              AND end_time IS NOT NULL
              AND cause_criticality = 2
        """, MACHINE_ID, date_str)

        row2 = cursor.fetchone()
        mttr_minutes = row2[0] if row2 and row2[0] else 0.0

        conn.close()

        return {
            "date": date_str,
            "nb_arrets": int(nb_arrets),
            "mttr_minutes": float(mttr_minutes),
            "mtbf_heures": float(mtbf_heures),
            "total_heures_arret": float(total_heures_arret),
        }

    def _save_reliability(self, date_str: str, data: Dict[str, Any]) -> None:
        """
        Persiste les KPI dans t_reliability.
        Insère ou met à jour selon la date.
        """
        conn = get_connection()
        cursor = conn.cursor()

        # Vérifier si la date existe déjà
        cursor.execute("""
            SELECT id FROM t_reliability
            WHERE machine_id = ? AND reliability_date = ?
        """, MACHINE_ID, date_str)

        existing_id = cursor.fetchone()

        if existing_id:
            # UPDATE
            sql = """
                UPDATE t_reliability
                SET
                    nb_arrets = ?,
                    mttr_minutes = ?,
                    mtbf_heures = ?,
                    total_heures_arret = ?,
                    updated_at = GETDATE()
                WHERE id = ?
            """
            cursor.execute(sql, (
                data["nb_arrets"],
                data["mttr_minutes"],
                data["mtbf_heures"],
                data["total_heures_arret"],
                existing_id[0],
            ))
        else:
            # INSERT
            sql = """
                INSERT INTO t_reliability (
                    machine_id,
                    reliability_date,
                    nb_arrets,
                    mttr_minutes,
                    mtbf_heures,
                    total_heures_arret,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, GETDATE())
            """
            cursor.execute(sql, (
                MACHINE_ID,
                date_str,
                data["nb_arrets"],
                data["mttr_minutes"],
                data["mtbf_heures"],
                data["total_heures_arret"],
            ))

        conn.commit()
        cursor.close()
        conn.close()

    def get_latest(self) -> Optional[Dict[str, Any]]:
        """
        Retourne les derniers KPI persistés (utile pour l'API).
        """
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT TOP 1
                reliability_date,
                nb_arrets,
                mttr_minutes,
                mtbf_heures,
                total_heures_arret
            FROM t_reliability
            WHERE machine_id = ?
            ORDER BY reliability_date DESC
        """, MACHINE_ID)

        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return {
            "date": row[0],
            "nb_arrets": row[1],
            "mttr_minutes": row[2],
            "mtbf_heures": row[3],
            "total_heures_arret": row[4],
        }

    def get_range(self, start_date: str, end_date: str) -> list:
        """
        Retourne les KPI sur une plage de dates (utile pour Power BI).
        Format date : YYYY-MM-DD
        """
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                reliability_date,
                nb_arrets,
                mttr_minutes,
                mtbf_heures,
                total_heures_arret
            FROM t_reliability
            WHERE machine_id = ?
              AND reliability_date >= ?
              AND reliability_date <= ?
            ORDER BY reliability_date ASC
        """, MACHINE_ID, start_date, end_date)

        rows = cursor.fetchall()
        conn.close()

        return [
            {
                "date": row[0],
                "nb_arrets": row[1],
                "mttr_minutes": row[2],
                "mtbf_heures": row[3],
                "total_heures_arret": row[4],
            }
            for row in rows
        ]


# Singleton global
reliability_calculator = ReliabilityCalculator()
