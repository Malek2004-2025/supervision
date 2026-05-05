"""
app/features/occurrence_tracker.py

Compte occurrences event_code dans fenêtre glissante 1 heure.
- Correction bug cleanup_expired : compteur total_removed correct
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from app.core.constants import OCCURRENCE_WINDOW_HOURS

logger = logging.getLogger(__name__)


class OccurrenceTracker:
    """
    Suit occurrences alarmes par event_code.
    Fenêtre glissante 1 heure.
    """

    def __init__(self):
        self._window_hours = OCCURRENCE_WINDOW_HOURS
        self._history: Dict[str, List[datetime]] = {}
        self._total_occurrences = 0

    def add(self, event_code: str, timestamp: datetime) -> None:
        """
        Enregistre une occurrence.
        """
        if event_code not in self._history:
            self._history[event_code] = []

        self._history[event_code].append(timestamp)
        self._total_occurrences += 1

        logger.debug(f"[OCCURRENCE] Added {event_code} at {timestamp}")

    def count(self, event_code: str, reference_time: Optional[datetime] = None) -> int:
        """
        Compte occurrences dans la dernière heure.
        """
        if event_code not in self._history:
            return 0

        now = reference_time or datetime.now()
        cutoff = now - timedelta(hours=self._window_hours)

        return sum(1 for ts in self._history[event_code] if ts > cutoff)

    def cleanup_expired(self, reference_time: Optional[datetime] = None) -> None:
        """
        Supprime occurrences hors fenêtre temporelle.

        Correction : comptage des supprimées AVANT de supprimer la clé,
        pour éviter total_removed toujours faux sur event_codes expirés.
        """
        now = reference_time or datetime.now()
        cutoff = now - timedelta(hours=self._window_hours)

        total_removed = 0

        for event_code in list(self._history.keys()):
            before = len(self._history[event_code])
            recent = [ts for ts in self._history[event_code] if ts > cutoff]
            removed = before - len(recent)
            total_removed += removed  # compté AVANT suppression éventuelle

            if recent:
                self._history[event_code] = recent
            else:
                del self._history[event_code]

        if total_removed > 0:
            logger.debug(
                f"[OCCURRENCE CLEANUP] {total_removed} occurrence(s) expirée(s) supprimées"
            )

    def get_stats(self) -> dict:
        return {
            'total_occurrences':         self._total_occurrences,
            'tracked_event_codes':       len(self._history),
            'total_recent_occurrences':  sum(len(v) for v in self._history.values()),
        }


# Instance globale singleton
occurrence_tracker = OccurrenceTracker()
