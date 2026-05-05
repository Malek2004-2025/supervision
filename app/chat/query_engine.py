"""
Query Engine - Exécution des requêtes SQL prédéfinies et fallback dynamique.

Rôle:
    Exécute la requête SQL correspondant à l'intention identifiée.
    Génère une requête SQL dynamique via Claude pour les intentions UNKNOWN.

Fonctionnalités principales:
    - Dictionnaire 61 requêtes prédéfinies indexées par intention
    - execute_predefined() : exécute requête prédéfinie avec paramètres
    - execute_dynamic() : Claude génère SQL depuis schéma + question
    - Retourne résultats sous forme de liste de dicts
    - Logging requêtes exécutées avec durée

Points d'implémentation clés:
    - Requêtes prédéfinies : paramètres dynamiques (shift, date, période)
    - SQL dynamique : Claude reçoit schéma + question → génère SELECT uniquement
    - Sécurité : rejet si SQL dynamique contient INSERT/UPDATE/DELETE
    - machine_id = 'RG250' injecté dans toutes les requêtes
    - Utilise get_connection() depuis core/database.py
"""

import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx

from app.core.database import get_connection
from app.core.utils import get_shift
from app.core.config import settings

logger = logging.getLogger(__name__)
USE_MOCK = False

# Use central settings (app.core.config.settings) for GROQ configuration

# Mots interdits dans SQL dynamique
SQL_FORBIDDEN = {"INSERT", "UPDATE", "DELETE", "DROP", "TRUNCATE", "ALTER", "CREATE"}


def _now() -> datetime:
    return datetime.now()


def _shift_start(shift: str) -> datetime:
    """Retourne le début du shift actuel."""
    now = _now()
    hour = now.hour
    if shift == "MATIN":
        start_hour = 6
    elif shift == "SOIR":
        start_hour = 14
    else:
        start_hour = 22
    start = now.replace(hour=start_hour, minute=0, second=0, microsecond=0)
    if start > now:
        start -= timedelta(days=1)
    return start


# ─── Requêtes prédéfinies ────────────────────────────────────────────────────

PREDEFINED_QUERIES: Dict[str, str] = {

    # ── Opérateur — État machine ──────────────────────────────────────────────
    "MACHINE_IS_RUNNING": """
        SELECT TOP 1 state, timestamp
        FROM t_machine_state
        WHERE machine_id = 'RG250'
        ORDER BY timestamp DESC
    """,

    "MACHINE_STATE": """
        SELECT TOP 1 state, timestamp
        FROM t_machine_state
        WHERE machine_id = 'RG250'
        ORDER BY timestamp DESC
    """,

    "MACHINE_STATE_DURATION": """
        SELECT TOP 1 state, timestamp, duration_seconds
        FROM t_machine_state
        WHERE machine_id = 'RG250'
        ORDER BY timestamp DESC
    """,

    "ALARM_ACTIVE": """
        SELECT TOP 5 event_code, severity, timestamp
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
          AND valeur = '1'
        ORDER BY timestamp DESC
    """,

    "ALARM_LAST": """
        SELECT TOP 1 event_code, severity, timestamp, predicted_criticality
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
        ORDER BY timestamp DESC
    """,

    # ── Opérateur — Production ────────────────────────────────────────────────
    "PRODUCTION_SHIFT_COUNT": """
        SELECT MAX(CAST(valeur AS FLOAT)) AS count_good
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc = 'R01502'
          AND shift = '{shift}'
          AND timestamp >= '{shift_start}'
    """,

    "REJECT_RATE_NOW": """
        SELECT
            MAX(CAST(m_good.valeur AS FLOAT))   AS count_good,
            MAX(CAST(m_bad.valeur AS FLOAT))    AS count_reject
        FROM t_measures m_good
        JOIN t_measures m_bad
          ON m_bad.machine_id = m_good.machine_id
        WHERE m_good.machine_id = 'RG250'
          AND m_good.tag_plc = 'R01502'
          AND m_bad.tag_plc  = 'R01504'
          AND m_good.timestamp >= '{shift_start}'
    """,

    "CURRENT_SPEED": """
        SELECT TOP 1 valeur, timestamp
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc = 'R00303'
        ORDER BY timestamp DESC
    """,

    "REJECT_COUNT_TODAY": """
        SELECT MAX(CAST(valeur AS FLOAT)) AS count_reject
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc = 'R01504'
          AND timestamp >= '{today_start}'
    """,

    # ── Opérateur — Réservoir ─────────────────────────────────────────────────
    "TANK_LEVEL": """
        SELECT TOP 1 valeur, timestamp
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc = 'R01018'
        ORDER BY timestamp DESC
    """,

    "TANK_TIME_REMAINING": """
        SELECT TOP 2 valeur, timestamp
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc IN ('R01018', 'R00303')
        ORDER BY timestamp DESC
    """,

    "CARTON_STOCK": """
        SELECT TOP 1 tag_plc, valeur, timestamp
        FROM t_events
        WHERE machine_id = 'RG250'
          AND tag_plc IN ('M01073', 'M01074')
          AND valeur = '1'
        ORDER BY timestamp DESC
    """,

    # ── Opérateur — Températures ──────────────────────────────────────────────
    "TEMP_STATUS": """
        SELECT tag_plc, valeur, timestamp
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc IN (
            'R00360','R00361','R00362','R00363',
            'R00364','R00365','R00366','R00367',
            'R00260','R00261'
          )
          AND timestamp >= DATEADD(MINUTE, -5, GETDATE())
        ORDER BY tag_plc, timestamp DESC
    """,

    "TEMP_STERIL_NOW": """
        SELECT tag_plc, valeur, timestamp
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc IN ('R00362', 'R00363', 'R00366', 'R00367')
          AND timestamp >= DATEADD(MINUTE, -5, GETDATE())
        ORDER BY tag_plc, timestamp DESC
    """,

    "TEMP_OUT_OF_RANGE": """
        SELECT tag_plc, valeur, timestamp
        FROM t_events
        WHERE machine_id = 'RG250'
          AND tag_plc IN ('M00820', 'M00821', 'M00902')
          AND valeur = '1'
          AND timestamp >= DATEADD(HOUR, -1, GETDATE())
        ORDER BY timestamp DESC
    """,

    # ── Opérateur — Alarmes ───────────────────────────────────────────────────
    "ALARM_EXPLAIN": """
        SELECT TOP 1 event_code, severity, predicted_criticality,
                     classification_method, timestamp
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
        ORDER BY timestamp DESC
    """,

    "ALARM_ACTION": """
        SELECT TOP 1 event_code, severity, predicted_criticality, timestamp
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
        ORDER BY timestamp DESC
    """,

    "ALARM_SEVERITY": """
        SELECT TOP 1 event_code, severity, predicted_criticality
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
        ORDER BY timestamp DESC
    """,

    "ALARM_TODAY": """
        SELECT event_code, COUNT(*) AS occurrences
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
          AND timestamp >= '{today_start}'
        GROUP BY event_code
        ORDER BY occurrences DESC
    """,

    # ── Superviseur — OEE ─────────────────────────────────────────────────────
    "OEE_SHIFT_NOW": """
        SELECT TOP 1 oee, disponibilite, performance, qualite, shift, timestamp
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'SHIFT'
          AND shift = '{shift}'
        ORDER BY timestamp DESC
    """,

    "OEE_TODAY": """
        SELECT TOP 1 oee, disponibilite, performance, qualite, timestamp
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
          AND timestamp >= '{today_start}'
        ORDER BY timestamp DESC
    """,

    "OEE_WEEK": """
        SELECT AVG(oee) AS oee_semaine, MIN(oee) AS oee_min, MAX(oee) AS oee_max
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
          AND timestamp >= '{week_start}'
    """,

    "OEE_MONTH": """
        SELECT AVG(oee) AS oee_mois
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
          AND timestamp >= '{month_start}'
    """,

    "OEE_BEST_SHIFT": """
        SELECT shift, AVG(oee) AS oee_moyen
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'SHIFT'
          AND timestamp >= '{month_start}'
        GROUP BY shift
        ORDER BY oee_moyen DESC
    """,

    "OEE_VS_LAST_WEEK": """
        SELECT
            AVG(CASE WHEN timestamp >= '{week_start}' THEN oee END) AS oee_cette_semaine,
            AVG(CASE WHEN timestamp >= '{last_week_start}'
                      AND timestamp < '{week_start}' THEN oee END) AS oee_semaine_derniere
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
    """,

    # ── Superviseur — Production ──────────────────────────────────────────────
    "PROD_COUNT_TODAY": """
        SELECT TOP 1 count_good_total, count_reject_total, timestamp
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
          AND timestamp >= '{today_start}'
        ORDER BY timestamp DESC
    """,

    "PROD_COUNT_WEEK": """
        SELECT SUM(count_good_total) AS total_bons,
               SUM(count_reject_total) AS total_rejets
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
          AND timestamp >= '{week_start}'
    """,

    "PROD_COUNT_MONTH": """
        SELECT SUM(count_good_total) AS total_bons,
               SUM(count_reject_total) AS total_rejets
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
          AND timestamp >= '{month_start}'
    """,

    "REJECT_RATE_TODAY": """
        SELECT TOP 1
            count_good_total,
            count_reject_total,
            CAST(count_reject_total AS FLOAT) /
                NULLIF(count_good_total + count_reject_total, 0) AS taux_rejet
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
          AND timestamp >= '{today_start}'
        ORDER BY timestamp DESC
    """,

    "REJECT_RATE_WEEK": """
        SELECT
            SUM(count_good_total)   AS total_bons,
            SUM(count_reject_total) AS total_rejets,
            CAST(SUM(count_reject_total) AS FLOAT) /
                NULLIF(SUM(count_good_total + count_reject_total), 0) AS taux_rejet
        FROM t_oee
        WHERE machine_id = 'RG250'
          AND periode = 'JOUR'
          AND timestamp >= '{week_start}'
    """,

    "PROD_LOST_STOPS_WEEK": """
        SELECT
            SUM(duration_minutes) AS total_arret_minutes,
            COUNT(*) AS nb_arrets
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND start_time >= '{week_start}'
          AND end_time IS NOT NULL
    """,

    # ── Superviseur — Arrêts ──────────────────────────────────────────────────
    "STOPS_COUNT_TODAY": """
        SELECT COUNT(*) AS nb_arrets, SUM(duration_minutes) AS total_minutes
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND start_time >= '{today_start}'
          AND end_time IS NOT NULL
    """,

    "STOPS_DURATION_SHIFT": """
        SELECT COUNT(*) AS nb_arrets, SUM(duration_minutes) AS total_minutes
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND shift = '{shift}'
          AND start_time >= '{shift_start}'
          AND end_time IS NOT NULL
    """,

    "STOPS_TOP_CAUSE_MONTH": """
        SELECT TOP 5 cause_event_code,
               COUNT(*) AS occurrences,
               SUM(duration_minutes) AS total_minutes
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND start_time >= '{month_start}'
          AND end_time IS NOT NULL
          AND cause_event_code IS NOT NULL
        GROUP BY cause_event_code
        ORDER BY total_minutes DESC
    """,

    "STOPS_WORST_SHIFT": """
        SELECT shift, COUNT(*) AS nb_arrets, SUM(duration_minutes) AS total_minutes
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND start_time >= '{month_start}'
          AND end_time IS NOT NULL
        GROUP BY shift
        ORDER BY nb_arrets DESC
    """,

    # ── Superviseur — Rapports ────────────────────────────────────────────────
    "REPORT_SHIFT": """
        SELECT TOP 1
            shift, shift_date, oee, disponibilite, performance, qualite,
            temps_run_minutes, temps_arret_minutes, nb_arrets,
            nb_alarmes_critical, nb_alarmes_warning,
            count_good_total, count_reject_total,
            top_cause_arret, summary_text
        FROM t_shift_summary
        WHERE machine_id = 'RG250'
          AND shift = '{shift}'
          AND shift_date = '{today}'
        ORDER BY generated_at DESC
    """,

    "REPORT_DAY": """
        SELECT
            shift, oee, disponibilite, performance, qualite,
            nb_arrets, temps_arret_minutes,
            count_good_total, count_reject_total, summary_text
        FROM t_shift_summary
        WHERE machine_id = 'RG250'
          AND shift_date = '{yesterday}'
        ORDER BY shift_start ASC
    """,

    "REPORT_WEEK": """
        SELECT
            shift_date, shift, oee, nb_arrets,
            count_good_total, count_reject_total, summary_text
        FROM t_shift_summary
        WHERE machine_id = 'RG250'
          AND shift_date >= '{week_start}'
        ORDER BY shift_date ASC, shift_start ASC
    """,

    "REPORT_MONTH": """
        SELECT
            shift_date, shift, oee, nb_arrets,
            count_good_total, count_reject_total
        FROM t_shift_summary
        WHERE machine_id = 'RG250'
          AND shift_date >= '{month_start}'
        ORDER BY shift_date ASC, shift_start ASC
    """,

    "REPORT_BETWEEN_DATES": """
        SELECT
            shift_date, shift, oee, nb_arrets,
            count_good_total, count_reject_total, summary_text
        FROM t_shift_summary
        WHERE machine_id = 'RG250'
          AND shift_date BETWEEN '{date_start}' AND '{date_end}'
        ORDER BY shift_date ASC, shift_start ASC
    """,

    "PROBLEMS_RECURRING_MONTH": """
        SELECT TOP 10 event_code, COUNT(*) AS occurrences,
               SUM(CASE WHEN severity = 'CRITICAL' THEN 1 ELSE 0 END) AS nb_critical
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
          AND timestamp >= '{month_start}'
        GROUP BY event_code
        ORDER BY occurrences DESC
    """,

    # ── Superviseur — Notifications ───────────────────────────────────────────
    "NOTIF_ALL_SENT": """
        SELECT send_status, COUNT(*) AS count
        FROM t_notifications
        WHERE machine_id = 'RG250'
          AND timestamp >= '{today_start}'
        GROUP BY send_status
    """,

    "NOTIF_LAST_CRITICAL": """
        SELECT TOP 1 recipient_email, subject, sent_at, send_status
        FROM t_notifications
        WHERE machine_id = 'RG250'
          AND trigger_type = 'ALARM_CRITICAL'
        ORDER BY created_at DESC
    """,

    # ── Maintenance — Diagnostic ──────────────────────────────────────────────
    "DIAG_BEFORE_STOP": """
        SELECT event_code, event_type, severity, valeur, timestamp
        FROM t_events
        WHERE machine_id = 'RG250'
          AND timestamp >= DATEADD(MINUTE, -{minutes}, '{stop_time}')
          AND timestamp <= '{stop_time}'
        ORDER BY timestamp ASC
    """,

    "DIAG_ALARM_ORDER": """
        SELECT event_code, severity, timestamp, predicted_criticality
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
          AND timestamp >= DATEADD(MINUTE, -30, '{stop_time}')
          AND timestamp <= '{stop_time}'
        ORDER BY timestamp ASC
    """,

    "DIAG_SPEED_AT_ALARM": """
        SELECT TOP 1 valeur AS vitesse, timestamp
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc = 'R00303'
          AND timestamp <= '{alarm_time}'
        ORDER BY timestamp DESC
    """,

    "DIAG_TEMP_AT_ALARM": """
        SELECT tag_plc, valeur, timestamp
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc IN (
            'R00360','R00361','R00362','R00363',
            'R00260','R00261'
          )
          AND timestamp <= '{alarm_time}'
          AND timestamp >= DATEADD(MINUTE, -5, '{alarm_time}')
        ORDER BY tag_plc, timestamp DESC
    """,

    "DIAG_ALARM_PROGRESSIVE": """
        SELECT event_code, timestamp, valeur
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_code = '{event_code}'
          AND timestamp >= DATEADD(HOUR, -24, GETDATE())
        ORDER BY timestamp ASC
    """,

    # ── Maintenance — Fréquence ───────────────────────────────────────────────
    "ALARM_FREQ_MONTH": """
        SELECT COUNT(*) AS occurrences
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_code = '{event_code}'
          AND timestamp >= '{month_start}'
    """,

    "ALARM_SAME_HOUR": """
        SELECT DATEPART(HOUR, timestamp) AS heure, COUNT(*) AS occurrences
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_code = '{event_code}'
          AND timestamp >= '{month_start}'
        GROUP BY DATEPART(HOUR, timestamp)
        ORDER BY occurrences DESC
    """,

    "ALARM_SAME_STATE": """
        SELECT e.event_code, ms.state, COUNT(*) AS occurrences
        FROM t_events e
        JOIN t_machine_state ms
          ON ms.machine_id = e.machine_id
         AND ms.timestamp <= e.timestamp
        WHERE e.machine_id = 'RG250'
          AND e.event_code = '{event_code}'
          AND e.timestamp >= '{month_start}'
        GROUP BY e.event_code, ms.state
        ORDER BY occurrences DESC
    """,

    "ALARM_TOGETHER": """
        SELECT e2.event_code, COUNT(*) AS co_occurrences
        FROM t_events e1
        JOIN t_events e2
          ON e2.machine_id = e1.machine_id
         AND e2.event_code != e1.event_code
         AND ABS(DATEDIFF(SECOND, e1.timestamp, e2.timestamp)) <= 60
        WHERE e1.machine_id = 'RG250'
          AND e1.event_code = '{event_code}'
          AND e1.timestamp >= '{month_start}'
        GROUP BY e2.event_code
        ORDER BY co_occurrences DESC
    """,

    "ALARM_MOST_FREQUENT": """
        SELECT TOP 10 event_code, COUNT(*) AS occurrences
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_type = 'ALARM'
          AND timestamp >= '{month_start}'
        GROUP BY event_code
        ORDER BY occurrences DESC
    """,

    "ALARM_MOST_DOWNTIME": """
        SELECT TOP 5 cause_event_code,
               SUM(duration_minutes) AS total_minutes,
               COUNT(*) AS nb_arrets
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND start_time >= '{month_start}'
          AND end_time IS NOT NULL
          AND cause_event_code IS NOT NULL
        GROUP BY cause_event_code
        ORDER BY total_minutes DESC
    """,

    # ── Maintenance — Historique ──────────────────────────────────────────────
    "ALARM_FIRST_OCCURRENCE": """
        SELECT TOP 1 event_code, timestamp
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_code = '{event_code}'
        ORDER BY timestamp ASC
    """,

    "ALARM_TOTAL_LOST_MONTH": """
        SELECT SUM(duration_minutes) AS total_minutes, COUNT(*) AS nb_arrets
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND cause_event_code = '{event_code}'
          AND start_time >= '{month_start}'
          AND end_time IS NOT NULL
    """,

    "ALARM_MTBF": """
        SELECT
            COUNT(*) AS nb_occurrences,
            DATEDIFF(HOUR,
                MIN(timestamp),
                MAX(timestamp)
            ) * 1.0 / NULLIF(COUNT(*) - 1, 0) AS mtbf_heures
        FROM t_events
        WHERE machine_id = 'RG250'
          AND event_code = '{event_code}'
          AND timestamp >= '{month_start}'
    """,

    # ── Maintenance — Fiabilité ───────────────────────────────────────────────
    "MTBF_MONTH": """
        SELECT
            COUNT(*) AS nb_arrets,
            SUM(duration_minutes) / 60.0 AS total_heures_arret,
            (
                SELECT SUM(duration_seconds) / 3600.0
                FROM t_machine_state
                WHERE machine_id = 'RG250'
                  AND state = 'STATE_RUN'
                  AND timestamp >= '{month_start}'
            ) / NULLIF(COUNT(*), 0) AS mtbf_heures
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND start_time >= '{month_start}'
          AND end_time IS NOT NULL
    """,

    "MTTR_MONTH": """
        SELECT AVG(duration_minutes) AS mttr_minutes
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND start_time >= '{month_start}'
          AND end_time IS NOT NULL
    """,

    "COMPONENT_MOST_STOPS": """
        SELECT TOP 5 cause_event_code,
               COUNT(*) AS nb_arrets,
               SUM(duration_minutes) AS total_minutes
        FROM t_downtime
        WHERE machine_id = 'RG250'
          AND start_time >= '{month_start}'
          AND end_time IS NOT NULL
          AND cause_event_code IS NOT NULL
        GROUP BY cause_event_code
        ORDER BY nb_arrets DESC
    """,

    # ── Maintenance — Températures ────────────────────────────────────────────
    "TEMP_STERIL_STABLE": """
        SELECT tag_plc, AVG(CAST(valeur AS FLOAT)) AS moy,
               STDEV(CAST(valeur AS FLOAT)) AS ecart_type
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc IN ('R00362', 'R00363')
          AND timestamp >= DATEADD(HOUR, -4, '{stop_time}')
          AND timestamp <= '{stop_time}'
        GROUP BY tag_plc
    """,

    "TEMP_RISING_TODAY": """
        SELECT tag_plc, valeur, timestamp
        FROM t_measures
        WHERE machine_id = 'RG250'
          AND tag_plc IN ('R00360','R00361','R00362','R00363','R00260','R00261')
          AND timestamp >= '{today_start}'
        ORDER BY tag_plc, timestamp ASC
    """,

    "TEMP_DEVIATION_WEEK": """
        SELECT
            m.tag_plc,
            AVG(ABS(CAST(m.valeur AS FLOAT) - CAST(s.valeur AS FLOAT))) AS deviation_moy
        FROM t_measures m
        JOIN t_measures s
          ON s.machine_id = m.machine_id
         AND s.tag_plc = REPLACE(m.tag_plc, 'TEMP_', 'SETPOINT_')
        WHERE m.machine_id = 'RG250'
          AND m.event_type = 'TEMP'
          AND m.timestamp >= '{week_start}'
        GROUP BY m.tag_plc
    """,
}


class QueryEngine:
    """
    Exécute les requêtes SQL prédéfinies et le fallback dynamique.
    """

    def execute(
        self,
        intent: str,
        params: Optional[Dict[str, Any]] = None,
        question: Optional[str] = None,
        schema: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Exécute la requête selon l'intention.

        Args:
            intent   : intention identifiée par intent_matcher
            params   : paramètres dynamiques pour la requête
            question : question originale (pour fallback dynamique)
            schema   : schéma SQL (pour fallback dynamique)

        Returns:
            Liste de dicts avec les résultats.
        """
        if intent == "UNKNOWN":
            return self.execute_dynamic(question, schema)
        return self.execute_predefined(intent, params or {})

    def execute_predefined(
        self,
        intent: str,
        params: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Exécute une requête prédéfinie avec paramètres injectés.
        """
        sql_template = PREDEFINED_QUERIES.get(intent)
        if not sql_template:
            logger.warning(f"[QUERY] Intention sans requête : {intent}")
            return []

        # Injection paramètres temporels par défaut
        now = _now()
        shift = get_shift(now.hour)
        defaults = {
            "shift":            shift,
            "shift_start":      _shift_start(shift).isoformat(),
            "today_start":      now.replace(hour=0, minute=0, second=0).isoformat(),
            "today":            now.date().isoformat(),
            "yesterday":        (now.date() - timedelta(days=1)).isoformat(),
            "week_start":       (now - timedelta(days=7)).isoformat(),
            "last_week_start":  (now - timedelta(days=14)).isoformat(),
            "month_start":      now.replace(day=1, hour=0, minute=0, second=0).isoformat(),
            "minutes":          30,
        }
        defaults.update(params)

        try:
            sql = sql_template.format(**defaults)
        except KeyError as e:
            logger.error(f"[QUERY] Paramètre manquant pour {intent} : {e}")
            return []

        return self._run_sql(sql, intent=intent)

    def execute_dynamic(
        self,
        question: str,
        schema: str,
    ) -> List[Dict[str, Any]]:
        """
        Génère une requête SQL via Claude et l'exécute.
        Fallback pour les questions hors liste des 61 intentions.
        """
        prompt = f"""
Tu es un expert SQL Server.
Génère une requête SELECT pour répondre à la question suivante.
Réponds UNIQUEMENT avec la requête SQL, sans explication ni formatage.
machine_id = 'RG250' dans toutes les requêtes.
N'utilise jamais INSERT, UPDATE, DELETE, DROP, TRUNCATE, ALTER, CREATE.

SCHÉMA :
{schema}

QUESTION : {question}
        """.strip()

        try:
            with httpx.Client(timeout=30.0) as client:
              response = client.post(
                settings.GROQ_API_URL,
                headers={
                  "Content-Type": "application/json",
                  "Authorization": f"Bearer {settings.GROQ_API_KEY}",
                },
                json={
                  "model": settings.GROQ_MODEL,
                  "max_tokens": 500,
                  "messages": [
                    {"role": "system", "content": "Tu es un expert SQL Server."},
                    {"role": "user", "content": prompt},
                  ],
                },
              )
            if response.is_error:
                logger.error(
                    f"[QUERY] Groq API HTTP {response.status_code}: {response.text}"
                )
            response.raise_for_status()
            data = response.json()
            sql = data["choices"][0]["message"]["content"].strip()

            # Sécurité — rejeter si SQL dangereux
            sql_upper = sql.upper()
            for forbidden in SQL_FORBIDDEN:
                if forbidden in sql_upper:
                    logger.warning(
                        f"[QUERY] SQL dynamique rejeté — "
                        f"mot interdit détecté : {forbidden}"
                    )
                    return []

            logger.info(f"[QUERY] SQL dynamique généré pour : {question!r}")
            return self._run_sql(sql, intent="UNKNOWN")

        except httpx.HTTPStatusError as e:
            logger.error(
                f"[QUERY] Groq HTTPStatusError {e.response.status_code}: {e.response.text}"
            )
            return []
        except httpx.RequestError as e:
            logger.error(f"[QUERY] Groq RequestError: {e}")
            return []
        except Exception as e:
            logger.error(f"[QUERY] Erreur génération SQL dynamique : {e}")
            return []

    def _run_sql(self, sql: str, intent: str = "UNKNOWN") -> List[Dict[str, Any]]:
        """
        Exécute une requête SQL et retourne les résultats en liste de dicts.
        """
        if USE_MOCK:
            from app.chat.mock_db import mock_run_sql
            return mock_run_sql(intent)
        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql)
            columns = [col[0] for col in cursor.description]
            rows = cursor.fetchall()
            cursor.close()
            conn.close()

            results = [dict(zip(columns, row)) for row in rows]
            logger.debug(f"[QUERY] {len(results)} ligne(s) retournée(s)")
            return results

        except Exception as e:
            logger.error(f"[QUERY] Erreur exécution SQL : {e}\nSQL : {sql}")
            return []


# Singleton global
query_engine = QueryEngine()