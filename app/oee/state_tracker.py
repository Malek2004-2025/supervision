"""
State Tracker - Persistance des états machine dans t_machine_state.

Rôle:
    Détecte les transitions d'état et les persiste dans t_machine_state.
    Calcule la durée de chaque état au moment de la transition.

Fonctionnalités principales:
    - Lecture état depuis state_manager singleton
    - Détection transition via comparaison état précédent
    - INSERT nouvel état avec duration_seconds = NULL
    - UPDATE duration_seconds de l'état précédent à la transition
    - Logging transitions avec durées

Points d'implémentation clés:
    - _state_entry_time gardé en interne (tous les états, pas seulement STOP)
    - state_manager utilisé uniquement comme source d'état — pas de logique dupliquée
    - STATE_UNKNOWN ignoré — pas inséré dans t_machine_state
    - Appelé depuis main.py à chaque cycle pipeline
    - Utilise get_connection() depuis core/database.py
    - get_shift() depuis core/utils.py
"""

import logging
from datetime import datetime
from typing import Optional

from app.core.database import get_connection
from app.core.utils import get_shift
from app.features.state_manager import state_manager

logger = logging.getLogger(__name__)


class StateTracker:
    """
    Persiste les transitions d'état dans t_machine_state.
    """

    def __init__(self):
        self._current_state: Optional[str] = None
        self._state_entry_time: Optional[datetime] = None
        self._last_inserted_id: Optional[int] = None

    def tick(self) -> None:
        """
        Appelé à chaque cycle pipeline depuis main.py.
        Lit l'état actuel, détecte les transitions et persiste dans SQL.
        """
        resolved_state = state_manager.get_current_state()

        # STATE_UNKNOWN ignoré — pas de valeur métier à persister
        if resolved_state == "STATE_UNKNOWN":
            return

        # Premier appel — initialisation sans transition
        if self._current_state is None:
            self._current_state = resolved_state
            self._state_entry_time = datetime.now()
            self._last_inserted_id = self._insert_state(resolved_state)
            return

        # Pas de changement — rien à faire
        if resolved_state == self._current_state:
            return

        # Transition détectée
        now = datetime.now()
        duration_seconds = int(
            (now - self._state_entry_time).total_seconds()
        ) if self._state_entry_time else None

        logger.info(
            f"[STATE_TRACKER] Transition {self._current_state} → {resolved_state} "
            f"| durée : {duration_seconds}s"
        )

        # UPDATE duration_seconds de l'état précédent
        if self._last_inserted_id is not None and duration_seconds is not None:
            self._update_duration(self._last_inserted_id, duration_seconds)

        # INSERT nouvel état
        self._current_state = resolved_state
        self._state_entry_time = now
        self._last_inserted_id = self._insert_state(resolved_state)

    def _insert_state(self, state: str) -> Optional[int]:
        """
        Insère un nouvel état dans t_machine_state.
        Retourne l'id inséré pour le UPDATE ultérieur.
        """
        shift = get_shift(datetime.now().hour)

        sql = """
            INSERT INTO t_machine_state (
                machine_id,
                timestamp,
                state,
                previous_state,
                duration_seconds,
                shift,
                created_at
            )
            OUTPUT INSERTED.id
            VALUES (?, ?, ?, ?, NULL, ?, GETDATE())
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (
                "RG250",
                datetime.now(),
                state,
                self._current_state,
                shift,
            ))
            row = cursor.fetchone()
            conn.commit()
            cursor.close()
            conn.close()

            inserted_id = row[0] if row else None
            logger.debug(f"[STATE_TRACKER] INSERT t_machine_state id={inserted_id} state={state}")
            return inserted_id

        except Exception as e:
            logger.error(f"[STATE_TRACKER] Erreur INSERT t_machine_state : {e}")
            return None

    def _update_duration(self, record_id: int, duration_seconds: int) -> None:
        """
        Met à jour duration_seconds de l'état précédent.
        """
        sql = """
            UPDATE t_machine_state
            SET duration_seconds = ?
            WHERE id = ?
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (duration_seconds, record_id))
            conn.commit()
            cursor.close()
            conn.close()
            logger.debug(
                f"[STATE_TRACKER] UPDATE duration id={record_id} "
                f"duration={duration_seconds}s"
            )

        except Exception as e:
            logger.error(f"[STATE_TRACKER] Erreur UPDATE duration : {e}")

    def get_stats(self) -> dict:
        return {
            "current_state": self._current_state or "UNKNOWN",
            "state_entry_time": (
                self._state_entry_time.isoformat()
                if self._state_entry_time else None
            ),
            "last_inserted_id": self._last_inserted_id,
        }


# Singleton global
state_tracker = StateTracker()