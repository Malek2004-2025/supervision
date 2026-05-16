"""
app/validation/flipflop_filter.py :
Filtre flip-flop - Élimination bruit haute fréquence.

Rôle:
    Détecte et filtre les changements d'état rapides (bruit instrument ou
    oscillation). Préserve les transitions métier légitimes.

Fonctionnalités principales:
    - Détection oscillation : N changements en < T secondes → rejet
    - Seuils configurables par tag (constants.py)
    - Conservation historique des 3-5 derniers états
    - Logging des événements filtrés
    - Audit avec métrique de bruit éliminé

Points d'implémentation clés:
    - Logging via logger standard (FileHandler configuré dans main.py)
    - Logger dédié noise_events pour audit séparé
    - Analyse fenêtre temps strict sans création dossier module
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from app.core.constants import FLIPFLOP_MAX_CHANGES, FLIPFLOP_WINDOW_SECONDS

logger = logging.getLogger(__name__)

# Logger dédié noise_events — FileHandler configuré dans main.py
noise_logger = logging.getLogger("noise_events")


class FlipFlopFilter:
    """
    Détecte et filtre les tags BOOL instables (oscillations rapides).
    Conserve la dernière valeur stable si flip-flop détecté.
    """

    def __init__(self):
        self._max_changes = FLIPFLOP_MAX_CHANGES
        self._window_seconds = FLIPFLOP_WINDOW_SECONDS
        self._history: Dict[str, List[Tuple[datetime, int]]] = {}
        self._last_stable: Dict[str, int] = {}
        self._flipflops_detected = 0

    def check_and_stabilize(
        self,
        tag: str,
        timestamp_str: str,
        value: int,
        data_type: str,
    ) -> Tuple[bool, Optional[int]]:
        """
        Vérifie flip-flop et retourne la valeur stabilisée.

        Returns:
            (is_noise: bool, stable_value: int or None)
            - is_noise=True  → utiliser stable_value (dernière valeur stable)
            - is_noise=False → utiliser value (valeur actuelle valide)
        """
        # Uniquement pour BOOL
        if data_type != "BOOL":
            return False, value

        timestamp = datetime.fromisoformat(timestamp_str)

        if tag not in self._history:
            self._history[tag] = []
            self._last_stable[tag] = value

        self._history[tag].append((timestamp, value))

        # Nettoyer la fenêtre temporelle
        cutoff = timestamp - timedelta(seconds=self._window_seconds)
        self._history[tag] = [
            (ts, v) for ts, v in self._history[tag] if ts > cutoff
        ]

        changes = self._count_changes(self._history[tag])

        if changes > self._max_changes:
            self._flipflops_detected += 1
            stable = self._last_stable[tag]

            # Log principal
            logger.warning(
                f"[FLIP-FLOP] {tag} : {changes} changements en "
                f"{self._window_seconds}s → valeur stable conservée : {stable}"
            )

            # Log dédié noise_events — FileHandler configuré dans main.py
            noise_logger.warning(
                f"{timestamp_str} | {tag} | {changes} changes | stable_value={stable}"
            )

            return True, stable

        self._last_stable[tag] = value
        return False, value

    def _count_changes(self, history: List[Tuple[datetime, int]]) -> int:
        """
        Compte le nombre de changements de valeur dans l'historique.
        """
        if len(history) < 2:
            return 0
        return sum(
            1 for i in range(1, len(history))
            if history[i][1] != history[i - 1][1]
        )

    def get_stats(self) -> dict:
        return {
            "flipflops_detected": self._flipflops_detected,
            "tags_monitored": len(self._history),
        }


# Instance globale singleton
flipflop_filter = FlipFlopFilter()
