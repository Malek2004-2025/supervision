"""
app/features/feature_calculator.py

Calcule features dérivées depuis cache.
- Injection cache_manager dans __init__ (testabilité)
- Suppression @staticmethod — méthodes d'instance normales
"""

import logging
from typing import Optional

from app.core.constants import FEATURE_DEFAULTS, MAX_SPEED

logger = logging.getLogger(__name__)


class FeatureCalculator:
    """
    Calcule features dérivées depuis cache.
    cache_manager injecté dans __init__ pour permettre les tests unitaires
    avec un cache mock sans dépendre du singleton global.
    """

    def __init__(self, cache):
        self._cache = cache

    def calculate_speed_ratio(self) -> float:
        """
        Calcule current_speed_ratio = R00303 / MAX_SPEED.

        Returns:
            Ratio 0.0-1.0 (0.0 si tag absent)
        """
        speed = self._cache.get('R00303')

        if speed is None:
            logger.warning("[FEATURE] R00303 (PROCESS_SPEED) absent du cache")
            return FEATURE_DEFAULTS['current_speed_ratio']

        try:
            ratio = float(speed) / MAX_SPEED
            return max(0.0, min(1.0, ratio))
        except (ValueError, ZeroDivisionError):
            return 0.0

    def calculate_reject_rate(self, ligne: str) -> float:
        """
        Calcule reject_rate = bad_count / (good_count + bad_count).

        Args:
            ligne : 'L1' ou 'L2'

        Returns:
            Taux rejet 0.0-1.0 (0.0 si données absentes)
        """
        if ligne == 'L1':
            good_tag = 'R01498'
            bad_tag  = 'R01490'
        else:
            good_tag = 'R01500'
            bad_tag  = 'R01492'

        good_count = self._cache.get(good_tag)
        bad_count  = self._cache.get(bad_tag)

        if good_count is None or bad_count is None:
            logger.warning(f"[FEATURE] Tags reject rate absents pour {ligne}")
            return FEATURE_DEFAULTS['reject_rate']

        try:
            total = int(good_count) + int(bad_count)
            if total == 0:
                return 0.0
            rate = int(bad_count) / total
            return max(0.0, min(1.0, rate))
        except (ValueError, ZeroDivisionError):
            return 0.0

    def calculate_temp_top_deviation(self) -> float:
        """
        Calcule temp_top_deviation = max(R00360, R00361) - max(consignes).

        Returns:
            Écart température (0.0 si tags absents)
        """
        temp1     = self._cache.get('R00360')
        temp2     = self._cache.get('R00361')
        setpoint1 = self._cache.get('R00364')
        setpoint2 = self._cache.get('R00365')

        if None in (temp1, temp2, setpoint1, setpoint2):
            logger.warning("[FEATURE] Tags temp top absents du cache")
            return FEATURE_DEFAULTS['temp_top_deviation']

        try:
            return max(float(temp1), float(temp2)) - max(float(setpoint1), float(setpoint2))
        except (ValueError, TypeError):
            return 0.0

    def calculate_temp_bottom_deviation(self) -> float:
        """
        Calcule temp_bottom_deviation = max(R00260-R00263) - max(consignes).

        Returns:
            Écart température (0.0 si tags absents)
        """
        temp_tags     = ['R00260', 'R00261', 'R00262', 'R00263']
        setpoint_tags = ['R00264', 'R00265', 'R00266', 'R00267']

        temps     = [self._cache.get(t) for t in temp_tags]
        setpoints = [self._cache.get(t) for t in setpoint_tags]

        if None in temps or None in setpoints:
            logger.warning("[FEATURE] Tags temp bottom absents du cache")
            return FEATURE_DEFAULTS['temp_bottom_deviation']

        try:
            return (
                max(float(t) for t in temps)
                - max(float(s) for s in setpoints)
            )
        except (ValueError, TypeError):
            return 0.0

    def calculate_temp_steril_max(self) -> float:
        """
        Calcule temp_steril_max = max(R00362, R00363).

        Returns:
            Température max stérilisation (0.0 si tags absents)
        """
        steril1 = self._cache.get('R00362')
        steril2 = self._cache.get('R00363')

        if steril1 is None or steril2 is None:
            logger.warning("[FEATURE] Tags temp steril absents du cache")
            return FEATURE_DEFAULTS['temp_steril_max']

        try:
            return max(float(steril1), float(steril2))
        except (ValueError, TypeError):
            return 0.0


# Instance globale singleton avec injection du cache
from app.features.cache_manager import cache_manager
feature_calculator = FeatureCalculator(cache=cache_manager)
