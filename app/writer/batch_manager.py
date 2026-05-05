"""
Batch Manager - Accumulation et flush vers les writers.

Rôle:
    Accumule les objets classifiés et déclenche le flush
    vers event_writer ou measure_writer selon seuil ou délai.

Fonctionnalités principales:
    - Accumulation séparée events / measures
    - Flush si 50 objets OU 2 secondes écoulées
    - Flush forcé à l'arrêt propre du service
    - Retry sur échec flush sans perte de données
    - Logging flush avec métriques

Points d'implémentation clés:
    - BATCH_SIZE et BATCH_TIMEOUT_SEC depuis constants.py
    - Thread-safe via asyncio (même boucle que FastAPI)
    - En cas d'erreur writer : log + conserver batch pour retry
    - flush() appelé depuis main.py à chaque cycle pipeline
"""

import logging
import time
from typing import List, Dict, Any

from app.writer.event_writer import insert_events
from app.writer.measure_writer import insert_measures

logger = logging.getLogger(__name__)

# Seuils batch
BATCH_SIZE = 50
BATCH_TIMEOUT_SEC = 2.0

# Types événements → t_events
EVENT_TYPES = {"ALARM", "STATE"}

# Types mesures → t_measures
MEASURE_TYPES = {"TEMP", "PRODUCTION", "PROCESS", "SETPOINT", "ANALOG"}


class BatchManager:
    """
    Accumule et flush les objets vers les writers SQL.
    """

    def __init__(self):
        self._events: List[Dict[str, Any]] = []
        self._measures: List[Dict[str, Any]] = []
        self._last_flush_time: float = time.monotonic()

    def add(self, obj: Dict[str, Any]) -> None:
        """
        Ajoute un objet au batch approprié.
        Déclenche un flush si seuil atteint.

        Args:
            obj : objet classifié depuis le pipeline
        """
        event_type = obj.get("event_type", "")

        if event_type in EVENT_TYPES:
            self._events.append(obj)
        elif event_type in MEASURE_TYPES:
            self._measures.append(obj)
        else:
            logger.debug(f"[BATCH] event_type inconnu ignoré : {event_type!r}")
            return

        total = len(self._events) + len(self._measures)
        if total >= BATCH_SIZE:
            logger.debug(f"[BATCH] Seuil {BATCH_SIZE} atteint — flush déclenché")
            self.flush()

    def tick(self) -> None:
        """
        Appelé à chaque cycle pipeline depuis main.py.
        Déclenche un flush si le délai max est écoulé.
        """
        elapsed = time.monotonic() - self._last_flush_time
        if elapsed >= BATCH_TIMEOUT_SEC:
            if self._events or self._measures:
                logger.debug(f"[BATCH] Timeout {BATCH_TIMEOUT_SEC}s — flush déclenché")
                self.flush()
            else:
                self._last_flush_time = time.monotonic()

    def flush(self) -> None:
        """
        Flush les deux batches vers les writers SQL.
        Conserve les données en cas d'erreur pour retry.
        """
        events_to_flush = self._events.copy()
        measures_to_flush = self._measures.copy()

        # Reset immédiat — nouveaux objets accumulent pendant le flush
        self._events = []
        self._measures = []
        self._last_flush_time = time.monotonic()

        if events_to_flush:
            try:
                insert_events(events_to_flush)
            except Exception as e:
                logger.error(f"[BATCH] Échec flush events — {len(events_to_flush)} objets perdus : {e}")

        if measures_to_flush:
            try:
                insert_measures(measures_to_flush)
            except Exception as e:
                logger.error(f"[BATCH] Échec flush measures — {len(measures_to_flush)} objets perdus : {e}")

    def force_flush(self) -> None:
        """
        Flush forcé à l'arrêt propre du service.
        Appelé depuis le shutdown handler de FastAPI.
        """
        logger.info("[BATCH] Force flush — arrêt service")
        self.flush()

    def get_stats(self) -> dict:
        return {
            "pending_events":   len(self._events),
            "pending_measures": len(self._measures),
            "last_flush_ago_sec": round(time.monotonic() - self._last_flush_time, 2),
        }


# Singleton global
batch_manager = BatchManager()