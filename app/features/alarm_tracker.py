"""
app/features/alarm_tracker.py

Suit alarmes actives et résolues en temps réel.
- Cleanup alarmes résolues après ALARM_RETENTION_HOURS (évite croissance infinie)
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, Optional

from app.core.constants import ALARM_RETENTION_HOURS

logger = logging.getLogger(__name__)


class AlarmState:
    """État d'une alarme individuelle."""

    def __init__(self, event_code: str, timestamp_activation: datetime):
        self.event_code = event_code
        self.is_active = True
        self.timestamp_activation = timestamp_activation
        self.timestamp_resolution: Optional[datetime] = None
        self.duration_seconds: Optional[float] = None


class AlarmTracker:
    """
    Suit état alarmes (actives / résolues).
    Les alarmes résolues sont purgées après ALARM_RETENTION_HOURS.
    """

    def __init__(self):
        self._alarms: Dict[str, AlarmState] = {}
        self._total_activations = 0
        self._total_resolutions = 0

    def update(self, event_code: str, value: int, timestamp: datetime) -> None:
        """
        Met à jour état alarme.

        Args:
            event_code : code alarme
            value      : 1 (déclenchée) ou 0 (résolue)
            timestamp  : timestamp événement
        """
        if value == 1:
            if event_code not in self._alarms:
                self._alarms[event_code] = AlarmState(event_code, timestamp)
                self._total_activations += 1
                logger.info(f"[ALARM ACTIVATED] {event_code}")

            elif not self._alarms[event_code].is_active:
                alarm = self._alarms[event_code]
                alarm.is_active = True
                alarm.timestamp_activation = timestamp
                alarm.timestamp_resolution = None
                alarm.duration_seconds = None
                self._total_activations += 1
                logger.info(f"[ALARM REACTIVATED] {event_code}")

        elif value == 0:
            if event_code in self._alarms and self._alarms[event_code].is_active:
                alarm = self._alarms[event_code]
                alarm.is_active = False
                alarm.timestamp_resolution = timestamp
                alarm.duration_seconds = (
                    timestamp - alarm.timestamp_activation
                ).total_seconds()
                self._total_resolutions += 1
                logger.info(
                    f"[ALARM RESOLVED] {event_code}, "
                    f"duration: {alarm.duration_seconds:.1f}s"
                )

    def count_active(self) -> int:
        """Compte alarmes actuellement actives."""
        return sum(1 for a in self._alarms.values() if a.is_active)

    def get_active_alarms(self) -> list:
        """Retourne liste event_codes alarmes actives."""
        return [a.event_code for a in self._alarms.values() if a.is_active]

    def cleanup_resolved(self, reference_time: Optional[datetime] = None) -> None:
        """
        Purge les alarmes résolues depuis plus de ALARM_RETENTION_HOURS.
        Évite la croissance infinie de _alarms en prod continue.
        Appelé périodiquement depuis main.py.
        """
        now = reference_time or datetime.now()
        cutoff = now - timedelta(hours=ALARM_RETENTION_HOURS)

        to_remove = [
            code
            for code, alarm in self._alarms.items()
            if not alarm.is_active
            and alarm.timestamp_resolution is not None
            and alarm.timestamp_resolution < cutoff
        ]

        for code in to_remove:
            del self._alarms[code]

        if to_remove:
            logger.debug(
                f"[ALARM CLEANUP] {len(to_remove)} alarme(s) résolue(s) purgées "
                f"(retention: {ALARM_RETENTION_HOURS}h)"
            )

    def get_stats(self) -> dict:
        return {
            'total_activations':  self._total_activations,
            'total_resolutions':  self._total_resolutions,
            'active_alarms_count': self.count_active(),
            'tracked_alarms':     len(self._alarms),
        }


# Instance globale singleton
alarm_tracker = AlarmTracker()
