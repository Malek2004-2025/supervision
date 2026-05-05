"""
Assembleur de features - Calcul variables métier.

Rôle:
    Orchestre les managers spécialisés pour extraire features ML
    à partir du flux validé. Fournit vecteur de prédiction complet.

Fonctionnalités principales:
    - Agrégation résultats de tous les managers (cache, state, etc.)
    - Construction vecteur features ML normalisé
    - Gestion du cycle de life (reset, cleanup)
    - Évaluation lazy features (on-demand vs systématique)
    - Logging et audit features calculées

Points d'implémentation clés:
    - 15 features ML depuis composants distincts
    - obj non muté (travail sur copie)
    - gestion propre des lignes : L1 / L2 / GL
    - defaults robustes pour valeurs manquantes
"""

import logging
from datetime import datetime
from typing import Any, Dict

from app.core.constants import FEATURE_DEFAULTS, STATE_PRIORITY
from app.core.event_codes import event_code_mapper
from app.features.cache_manager import cache_manager
from app.features.state_manager import state_manager
from app.features.occurrence_tracker import occurrence_tracker
from app.features.alarm_tracker import alarm_tracker
from app.features.history_manager import history_manager
from app.features.feature_calculator import feature_calculator

logger = logging.getLogger(__name__)


class FeatureAssembler:
    """
    Assemble les 15 features ML depuis tous les composants.
    """

    def build_features(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        """
        Construit un objet ML-ready avec 15 features.

        Args:
            obj: Objet validé (sortie validation)

        Returns:
            Nouvelle copie de l'objet enrichie avec ml_features.
            L'objet original n'est pas modifié.
        """
        # Travail sur copie — l'objet original n'est jamais muté
        result = obj.copy()

        event_code = result.get("event_code", "")
        timestamp_str = result.get("timestamp", "")
        timestamp = (
            datetime.fromisoformat(timestamp_str)
            if timestamp_str
            else datetime.now()
        )

        missing_features: list = []
        stale_features: list = []

        # ═══════════════════════════════════════════════════════════
        # CALCUL 15 FEATURES
        # ═══════════════════════════════════════════════════════════

        # Feature 1: event_code_encoded
        event_code_encoded = event_code_mapper.encode(event_code)

        # Feature 2: machine_state
        machine_state = state_manager.get_current_state()
        machine_state_encoded = STATE_PRIORITY.get(machine_state, 0)

        # Feature 3: current_speed_ratio
        current_speed_ratio = feature_calculator.calculate_speed_ratio()

        # Feature 4: occurrences_last_1h
        occurrences_last_1h = occurrence_tracker.count(event_code, timestamp)

        # Feature 5: critical_alarm_active
        # Un seul appel cache — résultat réutilisé pour missing check
        _critical_alarm_raw = cache_manager.get("M00827")
        if _critical_alarm_raw is None:
            critical_alarm_active = 0
            missing_features.append("critical_alarm_active")
        else:
            critical_alarm_active = _critical_alarm_raw

        # Feature 6: active_alarms_count
        active_alarms_count = alarm_tracker.count_active()

        # Feature 7: tank_level
        _tank_level_raw = cache_manager.get("R01018")
        if _tank_level_raw is None:
            tank_level = FEATURE_DEFAULTS["tank_level"]
            missing_features.append("tank_level")
        else:
            tank_level = _tank_level_raw

        # Feature 8: minutes_in_current_stop
        minutes_in_current_stop = state_manager.get_stop_duration_minutes()

        # Feature 9: reject_rate
        # Logique explicite L1 / L2 / GL — pas de fallback silencieux
        ligne = result.get("ligne", "GL")
        if ligne in ("L1", "L2"):
            reject_rate = feature_calculator.calculate_reject_rate(ligne)
        else:
            # GL ou valeur inconnue → reject_rate non applicable
            reject_rate = 0.0

        # Feature 10: cip_active
        # Un seul appel cache
        _cip_raw = cache_manager.get("M00554")
        if _cip_raw is None:
            cip_active = 0
            missing_features.append("cip_active")
        else:
            cip_active = _cip_raw

        # Feature 11: temp_top_deviation
        temp_top_deviation = feature_calculator.calculate_temp_top_deviation()

        # Feature 12: temp_bottom_deviation
        temp_bottom_deviation = feature_calculator.calculate_temp_bottom_deviation()

        # Feature 13: temp_steril_max
        temp_steril_max = feature_calculator.calculate_temp_steril_max()

        # Feature 14: sterilization_active
        # Un seul appel cache
        _steril_raw = cache_manager.get("M01239")
        if _steril_raw is None:
            sterilization_active = 0
            missing_features.append("sterilization_active")
        else:
            sterilization_active = _steril_raw

        # Feature 15: speed_trend_15min
        speed_trend_15min = history_manager.calculate_speed_trend()

        # ═══════════════════════════════════════════════════════════
        # VÉRIFICATION STALENESS (tags critiques > TTL)
        # ═══════════════════════════════════════════════════════════
        # Tags critiques pour vérification staleness
        critical_tags = ["R00303", "R01018", "M00827", "M01239", "M00554"]

        for tag in critical_tags:
            tag_meta = cache_manager.get_with_metadata(tag)
            if tag_meta is not None and tag_meta.is_expired():
                stale_features.append(tag)

        # ═══════════════════════════════════════════════════════════
        # CONSTRUCTION OBJET FINAL
        # ═══════════════════════════════════════════════════════════

        ml_features = {
            "event_code_encoded":      event_code_encoded,
            "machine_state":           machine_state,
            "machine_state_encoded":   machine_state_encoded,
            "current_speed_ratio":     current_speed_ratio,
            "occurrences_last_1h":     occurrences_last_1h,
            "critical_alarm_active":   critical_alarm_active,
            "active_alarms_count":     active_alarms_count,
            "tank_level":              tank_level,
            "minutes_in_current_stop": minutes_in_current_stop,
            "reject_rate":             reject_rate,
            "cip_active":              cip_active,
            "temp_top_deviation":      temp_top_deviation,
            "temp_bottom_deviation":   temp_bottom_deviation,
            "temp_steril_max":         temp_steril_max,
            "sterilization_active":    sterilization_active,
            "speed_trend_15min":       speed_trend_15min,
        }

        result["ml_features"] = ml_features
        result["features_metadata"] = {
            "calculation_timestamp": datetime.now().isoformat(),
            "features_complete":     len(missing_features) == 0,
            "missing_features":      missing_features,
            "stale_features":        stale_features,
        }

        # ═══════════════════════════════════════════════════════════
        # LOGS
        # ═══════════════════════════════════════════════════════════

        if missing_features:
            logger.warning(
                f"[FEATURES] {len(missing_features)} missing features: {missing_features}"
            )

        if stale_features:
            logger.warning(
                f"[FEATURES] {len(stale_features)} stale features: {stale_features}"
            )

        logger.debug(
            f"[FEATURES] 15 features assemblées pour {event_code} "
            f"(complet: {result['features_metadata']['features_complete']})"
        )

        return result


# Instance globale singleton
feature_assembler = FeatureAssembler()
