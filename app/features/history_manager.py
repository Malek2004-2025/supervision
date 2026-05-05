"""
app/features/history_manager.py

Time Series History Manager.
Maintient historique vitesse 15 minutes.
Calcule speed_trend_15min via régression linéaire.

- Régression recalculée uniquement dans add_speed() (pas à chaque appel)
- calculate_speed_trend() retourne le résultat mis en cache
"""

import logging
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LinearRegression

from app.core.constants import SPEED_HISTORY_MAX_POINTS, SPEED_HISTORY_WINDOW_MINUTES

logger = logging.getLogger(__name__)


class HistoryManager:
    """
    Gère historiques time series pour calculs statistiques.
    La régression linéaire est recalculée uniquement quand un nouveau
    point est ajouté — pas à chaque appel de calculate_speed_trend().
    """

    def __init__(self):
        self._window_minutes = SPEED_HISTORY_WINDOW_MINUTES
        self._max_points = SPEED_HISTORY_MAX_POINTS

        # Historique vitesse : [(timestamp, value), ...]
        self._speed_history: List[Tuple[datetime, float]] = []

        # Résultat régression mis en cache — recalculé dans add_speed()
        self._cached_slope: float = 0.0

    def add_speed(self, timestamp: datetime, value: float) -> None:
        """
        Ajoute une mesure vitesse et recalcule la régression.

        Args:
            timestamp : timestamp mesure
            value     : vitesse (cartons/h)
        """
        self._speed_history.append((timestamp, value))

        # Tri chronologique
        self._speed_history.sort(key=lambda x: x[0])

        # Nettoyage fenêtre temporelle
        cutoff = timestamp - timedelta(minutes=self._window_minutes)
        self._speed_history = [
            (ts, v) for ts, v in self._speed_history if ts > cutoff
        ]

        # Limite nombre de points
        if len(self._speed_history) > self._max_points:
            self._speed_history = self._speed_history[-self._max_points:]

        # Recalcul régression uniquement ici — pas dans calculate_speed_trend()
        self._cached_slope = self._compute_slope()

        logger.debug(
            f"[HISTORY] speed={value}, "
            f"history_size={len(self._speed_history)}, "
            f"slope={self._cached_slope:.6f}"
        )

    def calculate_speed_trend(self) -> float:
        """
        Retourne la pente mise en cache depuis le dernier add_speed().
        Aucun calcul ici — lecture pure.

        Returns:
            Pente (slope) de la régression linéaire.
            0.0 si pas assez de données.
        """
        return self._cached_slope

    def _compute_slope(self) -> float:
        """
        Calcule la pente de la régression linéaire sur l'historique courant.
        Appelé uniquement depuis add_speed().

        Returns:
            Pente ou 0.0 si moins de 3 points.
        """
        if len(self._speed_history) < 3:
            logger.debug(
                "[HISTORY] Pas assez de points pour régression (besoin ≥ 3)"
            )
            return 0.0

        try:
            t0 = self._speed_history[0][0]

            X = np.array([
                (ts - t0).total_seconds()
                for ts, _ in self._speed_history
            ]).reshape(-1, 1)

            Y = np.array([v for _, v in self._speed_history])

            model = LinearRegression()
            model.fit(X, Y)

            slope = float(model.coef_[0])

            logger.debug(
                f"[HISTORY] Régression : slope={slope:.6f}, "
                f"points={len(self._speed_history)}"
            )

            return slope

        except Exception as e:
            logger.error(f"[HISTORY] Régression échouée : {e}")
            return 0.0

    def cleanup_expired(self, reference_time: Optional[datetime] = None) -> None:
        """
        Nettoyage périodique — appelé depuis main.py.
        """
        now = reference_time or datetime.now()
        cutoff = now - timedelta(minutes=self._window_minutes)

        before = len(self._speed_history)
        self._speed_history = [
            (ts, v) for ts, v in self._speed_history if ts > cutoff
        ]
        removed = before - len(self._speed_history)

        if removed > 0:
            logger.debug(
                f"[HISTORY CLEANUP] {removed} point(s) expirés supprimés"
            )

    def get_stats(self) -> dict:
        return {
            'speed_history_size': len(self._speed_history),
            'max_points':         self._max_points,
            'window_minutes':     self._window_minutes,
            'cached_slope':       self._cached_slope,
        }


# Instance globale singleton
history_manager = HistoryManager()
