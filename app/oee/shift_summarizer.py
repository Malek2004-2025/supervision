"""
Shift Summarizer - Génération et persistance des résumés de shift dans t_shift_summary.

Rôle:
    Génère automatiquement un résumé narratif à chaque fin de shift.
    Agrège les données depuis t_oee, t_downtime et t_events.
    Appelle Claude API pour générer le texte narratif summary_text.

Fonctionnalités principales:
    - Déclenchement automatique à 6h, 14h, 22h
    - Agrégation OEE, arrêts, alarmes du shift écoulé
    - Génération summary_text via Claude API (claude-sonnet-4-20250514)
    - INSERT dans t_shift_summary
    - Logging résumé généré avec métriques clés

Points d'implémentation clés:
    - Fenêtre temporelle : 8h avant l'heure de fin de shift
    - Shifts : MATIN (6→14), SOIR (14→22), NUIT (22→6)
    - summary_text généré en français
    - Claude reçoit les données agrégées en JSON
    - Appelé depuis main.py via tick()
    - Utilise get_connection() depuis core/database.py
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Optional

import httpx

from app.core.database import get_connection
from app.core.utils import get_shift

logger = logging.getLogger(__name__)

# Heures de fin de shift
SHIFT_END_HOURS = {6, 14, 22}

SHIFT_LABELS = {
    6:  "NUIT",
    14: "MATIN",
    22: "SOIR",
}

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL   = "claude-sonnet-4-20250514"


class ShiftSummarizer:
    """
    Génère et persiste les résumés de shift dans t_shift_summary.
    """

    def __init__(self):
        self._last_shift_hour: Optional[int] = None

    def tick(self) -> None:
        """
        Appelé à chaque cycle pipeline depuis main.py.
        Déclenche la génération du résumé à chaque fin de shift.
        """
        now = datetime.now()

        if now.hour in SHIFT_END_HOURS and now.hour != self._last_shift_hour:
            self._last_shift_hour = now.hour
            shift_label = SHIFT_LABELS[now.hour]
            shift_end = now
            shift_start = now - timedelta(hours=8)
            self._generate_summary(shift_label, shift_start, shift_end)

    def _generate_summary(
        self,
        shift: str,
        shift_start: datetime,
        shift_end: datetime,
    ) -> None:
        """
        Agrège les données du shift et génère le résumé.
        """
        logger.info(f"[SHIFT_SUMMARIZER] Génération résumé shift {shift}")

        try:
            conn = get_connection()

            # OEE du shift
            oee_data = self._get_oee_data(conn, shift_start, shift_end, shift)

            # Arrêts du shift
            downtime_data = self._get_downtime_data(conn, shift_start, shift_end)

            # Alarmes du shift
            alarm_data = self._get_alarm_data(conn, shift_start, shift_end)

            conn.close()

            # Génération summary_text via Claude API
            summary_text = self._call_claude(
                shift=shift,
                shift_date=shift_start.date(),
                oee_data=oee_data,
                downtime_data=downtime_data,
                alarm_data=alarm_data,
            )

            # INSERT dans t_shift_summary
            self._insert_summary(
                shift=shift,
                shift_date=shift_start.date(),
                shift_start=shift_start,
                shift_end=shift_end,
                oee_data=oee_data,
                downtime_data=downtime_data,
                alarm_data=alarm_data,
                summary_text=summary_text,
            )

        except Exception as e:
            logger.error(f"[SHIFT_SUMMARIZER] Erreur génération résumé {shift} : {e}")

    def _get_oee_data(
        self,
        conn,
        since: datetime,
        until: datetime,
        shift: str,
    ) -> dict:
        """
        Récupère les indicateurs OEE du shift depuis t_oee.
        """
        sql = """
            SELECT TOP 1
                oee, disponibilite, performance, qualite,
                temps_run_minutes, temps_arret_minutes,
                count_good_total, count_reject_total, speed_avg
            FROM t_oee
            WHERE machine_id = 'RG250'
              AND periode = 'SHIFT'
              AND shift = ?
              AND timestamp BETWEEN ? AND ?
            ORDER BY timestamp DESC
        """
        cursor = conn.cursor()
        cursor.execute(sql, (shift, since, until))
        row = cursor.fetchone()
        cursor.close()

        if not row:
            return {}

        return {
            "oee":                  row[0],
            "disponibilite":        row[1],
            "performance":          row[2],
            "qualite":              row[3],
            "temps_run_minutes":    row[4],
            "temps_arret_minutes":  row[5],
            "count_good_total":     row[6],
            "count_reject_total":   row[7],
            "speed_avg":            row[8],
        }

    def _get_downtime_data(
        self,
        conn,
        since: datetime,
        until: datetime,
    ) -> dict:
        """
        Agrège les arrêts du shift depuis t_downtime.
        """
        sql = """
            SELECT
                COUNT(*)                    AS nb_arrets,
                SUM(duration_minutes)       AS total_minutes,
                TOP 1 cause_event_code      AS top_cause
            FROM t_downtime
            WHERE machine_id = 'RG250'
              AND start_time BETWEEN ? AND ?
              AND end_time IS NOT NULL
        """

        # Top cause séparément
        sql_arrets = """
            SELECT COUNT(*) AS nb_arrets, SUM(duration_minutes) AS total_minutes
            FROM t_downtime
            WHERE machine_id = 'RG250'
              AND start_time BETWEEN ? AND ?
              AND end_time IS NOT NULL
        """

        sql_top_cause = """
            SELECT TOP 1 cause_event_code, COUNT(*) AS cnt
            FROM t_downtime
            WHERE machine_id = 'RG250'
              AND start_time BETWEEN ? AND ?
              AND end_time IS NOT NULL
              AND cause_event_code IS NOT NULL
            GROUP BY cause_event_code
            ORDER BY cnt DESC
        """

        cursor = conn.cursor()

        cursor.execute(sql_arrets, (since, until))
        row = cursor.fetchone()
        nb_arrets = row[0] if row else 0
        total_minutes = float(row[1]) if row and row[1] else 0.0

        cursor.execute(sql_top_cause, (since, until))
        row = cursor.fetchone()
        top_cause = row[0] if row else None

        cursor.close()

        return {
            "nb_arrets":        nb_arrets,
            "total_minutes":    total_minutes,
            "top_cause":        top_cause,
        }

    def _get_alarm_data(
        self,
        conn,
        since: datetime,
        until: datetime,
    ) -> dict:
        """
        Agrège les alarmes du shift depuis t_events.
        """
        sql_critical = """
            SELECT COUNT(*)
            FROM t_events
            WHERE machine_id = 'RG250'
              AND event_type = 'ALARM'
              AND severity = 'CRITICAL'
              AND timestamp BETWEEN ? AND ?
        """

        sql_warning = """
            SELECT COUNT(*)
            FROM t_events
            WHERE machine_id = 'RG250'
              AND event_type = 'ALARM'
              AND severity = 'WARNING'
              AND timestamp BETWEEN ? AND ?
        """

        cursor = conn.cursor()

        cursor.execute(sql_critical, (since, until))
        nb_critical = cursor.fetchone()[0]

        cursor.execute(sql_warning, (since, until))
        nb_warning = cursor.fetchone()[0]

        cursor.close()

        return {
            "nb_alarmes_critical":  nb_critical,
            "nb_alarmes_warning":   nb_warning,
        }

    def _call_claude(
        self,
        shift: str,
        shift_date,
        oee_data: dict,
        downtime_data: dict,
        alarm_data: dict,
    ) -> str:
        """
        Appelle Claude API pour générer le résumé narratif en français.
        """
        prompt = f"""
Tu es un système de supervision industrielle.
Génère un résumé concis en français du shift suivant en 3-4 phrases maximum.

Données du shift {shift} du {shift_date} :
{json.dumps({
    "oee": oee_data,
    "arrets": downtime_data,
    "alarmes": alarm_data,
}, ensure_ascii=False, indent=2)}

Le résumé doit mentionner : OEE, nombre d'arrêts, cause principale si présente,
taux de rejet, et toute anomalie notable.
Réponds uniquement avec le texte du résumé, sans titre ni formatage.
        """

        try:
            response = httpx.post(
                ANTHROPIC_API_URL,
                headers={"Content-Type": "application/json"},
                json={
                    "model": ANTHROPIC_MODEL,
                    "max_tokens": 300,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=30.0,
            )
            response.raise_for_status()
            data = response.json()
            return data["content"][0]["text"].strip()

        except Exception as e:
            logger.error(f"[SHIFT_SUMMARIZER] Erreur Claude API : {e}")
            return ""

    def _insert_summary(
        self,
        shift: str,
        shift_date,
        shift_start: datetime,
        shift_end: datetime,
        oee_data: dict,
        downtime_data: dict,
        alarm_data: dict,
        summary_text: str,
    ) -> None:
        """
        Insère le résumé dans t_shift_summary.
        """
        sql = """
            INSERT INTO t_shift_summary (
                machine_id,
                shift_date,
                shift,
                shift_start,
                shift_end,
                oee,
                disponibilite,
                performance,
                qualite,
                temps_run_minutes,
                temps_arret_minutes,
                nb_arrets,
                nb_alarmes_critical,
                nb_alarmes_warning,
                count_good_total,
                count_reject_total,
                top_cause_arret,
                summary_text,
                generated_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, GETDATE()
            )
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (
                "RG250",
                shift_date,
                shift,
                shift_start,
                shift_end,
                oee_data.get("oee"),
                oee_data.get("disponibilite"),
                oee_data.get("performance"),
                oee_data.get("qualite"),
                oee_data.get("temps_run_minutes"),
                oee_data.get("temps_arret_minutes"),
                downtime_data.get("nb_arrets"),
                alarm_data.get("nb_alarmes_critical"),
                alarm_data.get("nb_alarmes_warning"),
                oee_data.get("count_good_total"),
                oee_data.get("count_reject_total"),
                downtime_data.get("top_cause"),
                summary_text,
            ))
            conn.commit()
            cursor.close()
            conn.close()

            logger.info(
                f"[SHIFT_SUMMARIZER] Résumé shift {shift} inséré — "
                f"OEE={oee_data.get('oee', 'N/A')}"
            )

        except Exception as e:
            logger.error(f"[SHIFT_SUMMARIZER] Erreur INSERT t_shift_summary : {e}")


# Singleton global
shift_summarizer = ShiftSummarizer()