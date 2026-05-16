"""
app/validation/validator.py :
Validateur de structure et cohérence - Contrôle qualité données.

Rôle:
    Vérifie la structure, les types et les contraintes métier des objets parsés.
    Rejette les objets invalides avec logging détaillé.

Fonctionnalités principales:
    - Validation des types (boolean, integer, float, string)
    - Vérification des limites min/max valeur
    - Détection des valeurs nulles invalides
    - Contrôle de cohérence timestamps
    - Logging des rejets avec raison précise
    - Métrique de taux d'acceptation

Points d'implémentation clés:
    - machine_id pré-validé au parsing (constante RG250)
    - event_type enrichi au parsing (pas de remplacement)
    - Gestion correcte des valeurs nulles (value=0 valide)
    - Seuils timestamps au jour près vs future tolerance
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Any, Dict, Tuple

from app.core.config import settings
from app.core.constants import (
    TIMESTAMP_FUTURE_TOLERANCE_MINUTES,
    TIMESTAMP_MAX_AGE_DAYS,
    TYPE_RANGES,
)

logger = logging.getLogger(__name__)


class LogThrottler:
    """
    Limite le nombre de logs WARNING par minute.
    Évite le spam en cas de rejets massifs.
    """

    def __init__(self, max_per_minute: int = 10):
        self._max_per_minute = max_per_minute
        self._log_timestamps: list = []

    def should_log(self) -> bool:
        now = time.time()
        cutoff = now - 60
        self._log_timestamps = [ts for ts in self._log_timestamps if ts > cutoff]
        if len(self._log_timestamps) >= self._max_per_minute:
            return False
        self._log_timestamps.append(now)
        return True


class Validator:
    """
    Validateur centralisé pour objets parsés.
    Validation : structure + timestamp + cohérence type/valeur.
    """

    def __init__(self):
        self.type_ranges = TYPE_RANGES
        self.throttler = LogThrottler(settings.LOG_THROTTLE_MAX_PER_MINUTE)

        # Compteurs statistiques
        self.total_validated = 0
        self.total_rejected = 0
        self.rejection_reasons: Dict[str, int] = {}

    def validate(self, obj: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validation complète d'un objet parsé.

        Returns:
            (is_valid: bool, error_message: str)
        """
        # 1. Validation structure
        valid, error = self._validate_required_fields(obj)
        if not valid:
            self._record_rejection("STRUCT", error)
            return False, f"[STRUCT] {error}"

        # 2. Validation timestamp
        valid, error = self._validate_timestamp(obj["timestamp"])
        if not valid:
            self._record_rejection("TIMESTAMP", error)
            return False, f"[TIMESTAMP] {error}"

        # 3. Validation cohérence type/valeur
        valid, error = self._validate_type_value(obj["data_type"], obj["value"])
        if not valid:
            self._record_rejection("TYPE", error)
            return False, f"[TYPE] {error}"

        self.total_validated += 1
        return True, ""

    def _validate_required_fields(self, obj: Dict) -> Tuple[bool, str]:
        """
        Vérifie la présence des champs obligatoires.
        value=0 est une valeur valide et ne doit pas être rejeté.
        """
        required = ["tag", "value", "timestamp", "data_type", "machine_id"]

        for field in required:
            # value=0 est valide — on distingue None de 0 explicitement
            if field == "value":
                if obj.get("value") is None:
                    return False, "Missing required field: value"
                continue

            if field not in obj or obj[field] is None:
                return False, f"Missing required field: {field}"

        return True, ""

    def _validate_timestamp(self, timestamp_str: str) -> Tuple[bool, str]:
        """
        Valide format et cohérence du timestamp ISO 8601.
        Rejette si dans le futur (+tolérance) ou trop ancien.
        """
        try:
            dt = datetime.fromisoformat(timestamp_str)
            now = datetime.now()

            future_limit = now + timedelta(minutes=TIMESTAMP_FUTURE_TOLERANCE_MINUTES)
            if dt > future_limit:
                return False, f"Timestamp in future: {timestamp_str}"

            age_limit = now - timedelta(days=TIMESTAMP_MAX_AGE_DAYS)
            if dt < age_limit:
                return False, f"Timestamp too old: {timestamp_str}"

            return True, ""

        except ValueError as e:
            return False, f"Invalid timestamp format: {timestamp_str} ({e})"

    def _validate_type_value(self, data_type: str, value: Any) -> Tuple[bool, str]:
        """
        Vérifie la cohérence entre data_type et valeur numérique.
        """
        if value is None:
            return False, f"Value is None for type {data_type}"

        if data_type not in self.type_ranges:
            if self.throttler.should_log():
                logger.warning(f"[VALIDATOR] Unknown type: {data_type}, accepting anyway")
            return True, ""

        min_val, max_val = self.type_ranges[data_type]

        try:
            if data_type == "BOOL":
                if value not in (0, 1):
                    return False, f"BOOL invalid: {value} (expected 0 or 1)"

            elif data_type in ("INT", "DINT", "WORD"):
                v = int(value)
                if not (min_val <= v <= max_val):
                    return False, f"{data_type} out of range: {v} ({min_val}-{max_val})"

            elif data_type == "LREAL":
                float(value)

            return True, ""

        except (ValueError, TypeError) as e:
            return False, f"{data_type} conversion failed: {value} ({e})"

    def _record_rejection(self, category: str, error: str) -> None:
        """
        Enregistre les statistiques de rejet avec throttling sur les logs.
        """
        self.total_rejected += 1
        self.rejection_reasons[category] = self.rejection_reasons.get(category, 0) + 1

        if self.throttler.should_log():
            logger.warning(f"[VALIDATOR] [REJECT] [{category}] {error}")

    def get_stats(self) -> Dict[str, Any]:
        total = self.total_validated + self.total_rejected
        success_rate = (self.total_validated / total * 100) if total > 0 else 0
        return {
            "total_validated": self.total_validated,
            "total_rejected": self.total_rejected,
            "success_rate": f"{success_rate:.1f}%",
            "rejection_reasons": self.rejection_reasons,
        }


# Instance globale singleton
validator = Validator()
