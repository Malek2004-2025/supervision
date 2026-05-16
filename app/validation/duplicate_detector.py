"""
app/validation/duplicate_detector.py :
Détecteur de doublons - Élimination duplicata identiques.

Rôle:
    Identifie et élimine les doublons exacts dans le flux, évitant
    les traitement redondants et les biais d'apprentissage ML.

Fonctionnalités principales:
    - Détection doublons par clé (tag + timestamp + valeur)
    - Cache window pour comparaison efficace
    - Logging des duplicates avec fréquence
    - Maintien ordre chronologique
    - Nettoyage périodique du cache (TTL)

Points d'implémentation clés:
    - Clé directe f-string (plus rapide que MD5)
    - Cleanup déclenché uniquement si len(seen) > BUFFER_MAX_SIZE
    - Fenêtre glissante temporal configurable
"""

import logging
from datetime import datetime, timedelta
from typing import Dict

from app.core.config import settings
from app.core.constants import DUPLICATE_WINDOW_MINUTES

logger = logging.getLogger(__name__)


class DuplicateDetector:
    """
    Détecte les doublons via clé (tag + timestamp + machine_id).
    Fenêtre glissante pour libérer la mémoire.
    Cleanup déclenché uniquement si le registre dépasse BUFFER_MAX_SIZE.
    """

    def __init__(self):
        self._window_minutes = DUPLICATE_WINDOW_MINUTES
        self._seen: Dict[str, datetime] = {}  # {clé: timestamp_détection}
        self._duplicates_detected = 0

    def is_duplicate(self, tag: str, timestamp: str, machine_id: str) -> bool:
        """
        Vérifie si la combinaison (tag, timestamp, machine_id) a déjà été vue.

        Cleanup déclenché uniquement si len(self._seen) > BUFFER_MAX_SIZE
        pour éviter 500 nettoyages par cycle.

        Returns:
            True si doublon détecté.
        """
        key = f"{tag}|{timestamp}|{machine_id}"
        now = datetime.now()

        # Cleanup conditionnel — pas à chaque appel
        if len(self._seen) > settings.BUFFER_MAX_SIZE:
            self._cleanup_expired(now)

        if key in self._seen:
            self._duplicates_detected += 1
            logger.debug(f"[DUPLICATE] Détecté : {tag} à {timestamp}")
            return True

        self._seen[key] = now
        return False

    def _cleanup_expired(self, now: datetime) -> None:
        """
        Supprime les entrées dont le timestamp dépasse la fenêtre glissante.
        """
        cutoff = now - timedelta(minutes=self._window_minutes)
        to_remove = [k for k, ts in self._seen.items() if ts < cutoff]

        for k in to_remove:
            del self._seen[k]

        if to_remove:
            logger.debug(f"[DUPLICATE] {len(to_remove)} entrée(s) expirée(s) supprimées")

    def get_stats(self) -> dict:
        return {
            "duplicates_detected": self._duplicates_detected,
            "current_registry_size": len(self._seen),
        }


# Instance globale singleton
duplicate_detector = DuplicateDetector()
