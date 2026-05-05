"""
Downtime Tracker - Persistance des arrêts machine dans t_downtime.

Rôle:
    Détecte les arrêts machine et les persiste dans t_downtime.
    Ouvre un arrêt à l'entrée en STOP/ALARM, le ferme au retour en RUN.

Fonctionnalités principales:
    - Détection arrêt : STATE_STOP ou STATE_ALARM → ouvre t_downtime
    - Détection reprise : STATE_RUN → ferme arrêt ouvert
    - Calcul duration_minutes à la fermeture
    - Association cause_event_code depuis dernier événement critique
    - Logging arrêts avec durées

Points d'implémentation clés:
    - Lit get_current_state() depuis state_manager singleton
    - _downtime_start_time gardé en interne
    - _last_open_id : id de l'arrêt ouvert pour le UPDATE de fermeture
    - cause_event_code : dernier événement ALARM depuis alarm_tracker
    - STATE_CIP et STATE_SETUP ignorés — arrêts planifiés, pas des pannes
    - Appelé depuis main.py à chaque cycle pipeline
    - Utilise get_connection() depuis core/database.py
"""

import logging
from datetime import datetime
from typing import Optional

from app.core.database import get_connection
from app.core.utils import get_shift
from app.features.state_manager import state_manager
from app.features.alarm_tracker import alarm_tracker

logger = logging.getLogger(__name__)

# États considérés comme arrêts non planifiés
DOWNTIME_STATES = {"STATE_STOP", "STATE_ALARM"}


class DowntimeTracker:
    """
    Persiste les arrêts machine dans t_downtime.
    """

    def __init__(self):
        self._in_downtime: bool = False
        self._downtime_start_time: Optional[datetime] = None
        self._last_open_id: Optional[int] = None
        self._current_state: Optional[str] = None

    def tick(self) -> None:
        """
        Appelé à chaque cycle pipeline depuis main.py.
        Détecte ouverture et fermeture d'arrêts.
        """
        resolved_state = state_manager.get_current_state()

        # Ignorer STATE_UNKNOWN
        if resolved_state == "STATE_UNKNOWN":
            return

        # Pas de changement — rien à faire
        if resolved_state == self._current_state:
            return

        self._current_state = resolved_state

        # Entrée en arrêt non planifié
        if resolved_state in DOWNTIME_STATES and not self._in_downtime:
            self._open_downtime(resolved_state)

        # Retour en production — fermer l'arrêt ouvert
        elif resolved_state == "STATE_RUN" and self._in_downtime:
            self._close_downtime()

    def _open_downtime(self, state: str) -> None:
        """
        Ouvre un nouvel arrêt dans t_downtime.
        """
        now = datetime.now()
        shift = get_shift(now.hour)

        # Récupère la cause depuis alarm_tracker
        cause_event_code = alarm_tracker.get_last_critical_event_code()

        sql = """
            INSERT INTO t_downtime (
                machine_id,
                start_time,
                end_time,
                duration_minutes,
                cause_event_code,
                cause_criticality,
                shift,
                created_at
            )
            OUTPUT INSERTED.id
            VALUES (?, ?, NULL, NULL, ?, ?, ?, GETDATE())
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (
                "RG250",
                now,
                cause_event_code,
                2 if state == "STATE_ALARM" else 1,
                shift,
            ))
            row = cursor.fetchone()
            conn.commit()
            cursor.close()
            conn.close()

            self._in_downtime = True
            self._downtime_start_time = now
            self._last_open_id = row[0] if row else None

            logger.info(
                f"[DOWNTIME] Arrêt ouvert — state={state} "
                f"cause={cause_event_code} id={self._last_open_id}"
            )

        except Exception as e:
            logger.error(f"[DOWNTIME] Erreur ouverture arrêt : {e}")

    def _close_downtime(self) -> None:
        """
        Ferme l'arrêt ouvert — remplit end_time et duration_minutes.
        """
        if self._last_open_id is None:
            logger.warning("[DOWNTIME] Fermeture arrêt sans id ouvert")
            return

        now = datetime.now()
        duration_minutes = round(
            (now - self._downtime_start_time).total_seconds() / 60, 2
        ) if self._downtime_start_time else 0.0

        sql = """
            UPDATE t_downtime
            SET end_time = ?, duration_minutes = ?
            WHERE id = ?
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (now, duration_minutes, self._last_open_id))
            conn.commit()
            cursor.close()
            conn.close()

            logger.info(
                f"[DOWNTIME] Arrêt fermé — id={self._last_open_id} "
                f"durée={duration_minutes} min"
            )

            self._in_downtime = False
            self._downtime_start_time = None
            self._last_open_id = None

        except Exception as e:
            logger.error(f"[DOWNTIME] Erreur fermeture arrêt : {e}")

    def get_stats(self) -> dict:
        return {
            "in_downtime": self._in_downtime,
            "downtime_start": (
                self._downtime_start_time.isoformat()
                if self._downtime_start_time else None
            ),
            "last_open_id": self._last_open_id,
        }


# Singleton global
downtime_tracker = DowntimeTracker()