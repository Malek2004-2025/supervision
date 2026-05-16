"""
Classificateur de criticité - Prédiction en temps réel.

Rôle:
    Applique le modèle ML pré-entraîné au vecteur de features
    pour prédire la criticité (sévérité) en temps réel.

Fonctionnalités principales:
    - Prédiction criticité (classe + confiance probabiliste)
    - Normalisation features avant prédiction
    - Fallback si modèle absent
    - Logging prédictions (audit traçabilité)
    - Gestion erreurs inference robuste
    - Règles métier directes en cascade avec ML
"""
import logging
import numpy as np
from typing import Dict, Any, Tuple, Optional

from app.core.constants import (
    ML_MIN_CONFIDENCE,
    ML_USE_DEFAULT_ON_LOW_CONFIDENCE,
    STATE_PRIORITY,
)
from app.ml.model_loader import model_loader
from app.ml.ood_guard import ood_guard

logger = logging.getLogger(__name__)


class MLClassifier:
    """
    Classifie criticité événements
    Règles directes + Random Forest
    """

    def __init__(self):
        # Statistiques
        self._total_predictions = 0
        self._rule_direct = 0
        self._ml_predictions = 0
        self._fallback_predictions = 0
        self._low_confidence_count = 0

    def classify(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classifie un événement

        Args:
            obj: Objet ML-ready (avec ml_features)

        Returns:
            Objet enrichi avec predicted_criticality
        """
        self._total_predictions += 1

        # ═══════════════════════════════════════════════════════════
        # ÉTAPE 1 : VÉRIFICATION RÈGLES DIRECTES
        # ═══════════════════════════════════════════════════════════

        severity = obj.get('severity', '')
        action_on_trigger = obj.get('action_on_trigger', '')
        event_type = obj.get('event_type', '')

        # Règle 1 : Severity CRITICAL → Label 2 direct
        if severity == 'CRITICAL':
            obj['predicted_criticality'] = 2
            obj['prediction_confidence'] = 1.0  # 100% confiant
            obj['classification_method'] = 'RULE_DIRECT_CRITICAL'

            self._rule_direct += 1

            logger.info(
                f"[ML] RULE DIRECT: {obj.get('event_code', 'UNKNOWN')} "
                f"→ Label 2 (CRITICAL severity)"
            )

            return obj

        # Règle 2 : action_on_trigger = LABEL_DIRECT_2
        if action_on_trigger == 'LABEL_DIRECT_2':
            obj['predicted_criticality'] = 2
            obj['prediction_confidence'] = 1.0
            obj['classification_method'] = 'RULE_DIRECT_ACTION'

            self._rule_direct += 1

            logger.info(
                f"[ML] RULE DIRECT: {obj.get('event_code', 'UNKNOWN')} "
                f"→ Label 2 (LABEL_DIRECT_2)"
            )

            return obj

        # ═══════════════════════════════════════════════════════════
        # ÉTAPE 2 : CLASSIFICATION ML (si action_on_trigger = CLASSIFY_ML)
        # ═══════════════════════════════════════════════════════════

        # CORRECTION 1 : était 'v' — faute de frappe corrigée en 'CLASSIFY_ML'
        if action_on_trigger == 'CLASSIFY_ML' and event_type in ['ALARM', 'STATE']:

            # Vérifier modèle disponible
            model = model_loader.get_model()

            if model is None:
                # Fallback : utiliser label_default
                return self._fallback_prediction(obj)

            # Extraire features
            features = self._extract_feature_vector(obj)

            if features is None:
                # Features incomplètes → fallback
                return self._fallback_prediction(obj)

            # Prédiction Random Forest
            try:
                # OOD Guard check (3-layer): if it flags the vector, skip ML and mark for HITL
                try:
                    if ood_guard.is_ready():
                        ood_res = ood_guard.predict(features.flatten(), verbose=False)
                        if ood_res.get("needs_human_validation"):
                            obj['predicted_criticality'] = None
                            obj['prediction_confidence'] = None
                            obj['classification_method'] = f"OOD_{ood_res.get('final_status', 'UNKNOWN')}"
                            obj['needs_human_validation'] = True
                            logger.warning(f"[ML][OOD] OODGuard triggered: {ood_res.get('final_status')}")
                            return obj
                except Exception as e:
                    logger.warning(f"[ML][OOD] OODGuard check failed: {e}")

                prediction, confidence = self._predict_with_confidence(model, features)

                obj['predicted_criticality'] = int(prediction)
                obj['prediction_confidence'] = float(confidence)

                # Reflect the actual model type used for prediction
                _MODEL_TYPE_NAMES = {
                    'RandomForestClassifier': 'ML_RANDOM_FOREST',
                    'XGBClassifier':          'ML_XGBOOST',
                }
                model_type = type(model).__name__
                obj['classification_method'] = _MODEL_TYPE_NAMES.get(
                    model_type, f'ML_{model_type.upper()}'
                )

                self._ml_predictions += 1

                # Vérifier confiance minimale
                if confidence < ML_MIN_CONFIDENCE:
                    self._low_confidence_count += 1
                    logger.warning(
                        f"[ML] LOW CONFIDENCE: {obj.get('event_code', 'UNKNOWN')} "
                        f"predicted={prediction}, confidence={confidence:.2f}"
                    )

                    # Option : utiliser label_default si confiance trop basse
                    if ML_USE_DEFAULT_ON_LOW_CONFIDENCE:
                        obj['predicted_criticality'] = obj.get('label_default', 0)
                        obj['classification_method'] = 'ML_LOW_CONFIDENCE_FALLBACK'

                else:
                    logger.info(
                        f"[ML] PREDICTED: {obj.get('event_code', 'UNKNOWN')} "
                        f"→ Label {prediction} (confidence: {confidence:.2f})"
                    )

                return obj

            except Exception as e:
                logger.error(f"[ML] Prediction failed: {e}")
                return self._fallback_prediction(obj)

        # ═══════════════════════════════════════════════════════════
        # ÉTAPE 3 : PAS DE CLASSIFICATION (MEASURE, PRODUCTION, etc.)
        # ═══════════════════════════════════════════════════════════

        obj['predicted_criticality'] = None
        obj['prediction_confidence'] = None
        obj['classification_method'] = 'NOT_APPLICABLE'

        return obj

    def _extract_feature_vector(self, obj: Dict[str, Any]) -> Optional[np.ndarray]:
        """
        Extrait vecteur features pour Random Forest

        Returns:
            Array numpy [16 features] ou None si features manquantes
        """
        ml_features = obj.get('ml_features', {})

        if not ml_features:
            logger.warning("[ML] ml_features not found in object")
            return None

        # Vérifier features complètes
        metadata = obj.get('features_metadata', {})
        if not metadata.get('features_complete', False):
            missing = metadata.get('missing_features', [])
            logger.warning(f"[ML] Incomplete features: {missing}")
            # Continuer quand même (valeurs par défaut utilisées)

        try:
            # Ordre EXACT des features (doit correspondre au training)
            feature_vector = np.array([
                ml_features.get('event_code_encoded',      0),     # 1
                ml_features.get(
                    'machine_state_encoded',
                    self._encode_machine_state(ml_features.get('machine_state', 'STATE_UNKNOWN'))
                ),  # 2
                ml_features.get('current_speed_ratio',     0.0),   # 3
                ml_features.get('occurrences_last_1h',     0),     # 4
                ml_features.get('critical_alarm_active',   0),     # 5
                ml_features.get('active_alarms_count',     0),     # 6
                ml_features.get('tank_level',              0),     # 7
                ml_features.get('minutes_in_current_stop', 0),     # 8
                ml_features.get('reject_rate',             0.0),   # 9
                ml_features.get('cip_active',              0),     # 10
                ml_features.get('temp_top_deviation',      0.0),   # 11
                ml_features.get('temp_bottom_deviation',   0.0),   # 12
                ml_features.get('temp_steril_max',         0.0),   # 13
                ml_features.get('sterilization_active',    0),     # 14
                ml_features.get('speed_trend_15min',       0.0),   # 15
            ]).reshape(1, -1)  # Shape (1, 16) pour predict()

            return feature_vector

        except Exception as e:
            logger.error(f"[ML] Feature extraction failed: {e}")
            return None

    def _encode_machine_state(self, state: str) -> int:
        """
        Encode machine_state en entier depuis STATE_PRIORITY dans config.
        
        État inconnu → 0.
        """
        return STATE_PRIORITY.get(state, 0)

    def _predict_with_confidence(
        self,
        model,
        features: np.ndarray
    ) -> Tuple[int, float]:
        """
        Prédiction avec probabilités

        Returns:
            (prediction, confidence)
        """
        # Probabilités pour chaque classe
        probabilities = model.predict_proba(features)[0]
        # [0.05, 0.15, 0.80] pour classes [0, 1, 2]

        # Classe prédite (argmax)
        prediction = probabilities.argmax()

        # Confiance = probabilité de la classe prédite
        confidence = probabilities[prediction]

        return prediction, confidence

    def _fallback_prediction(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prédiction fallback si modèle indisponible.
        Utilise label_default depuis event_codes.
        """
        label_default = obj.get('label_default', 0)

        obj['predicted_criticality'] = label_default
        obj['prediction_confidence'] = None
        obj['classification_method'] = 'FALLBACK_DEFAULT'

        self._fallback_predictions += 1

        logger.info(
            f"[ML] FALLBACK: {obj.get('event_code', 'UNKNOWN')} "
            f"→ Label {label_default} (model unavailable, using default)"
        )

        return obj

    def get_stats(self) -> dict:
        """
        Retourne statistiques classification.
        """
        return {
            'total_predictions': self._total_predictions,
            'rule_direct': self._rule_direct,
            'ml_predictions': self._ml_predictions,
            'fallback_predictions': self._fallback_predictions,
            'low_confidence_count': self._low_confidence_count,
            'ml_usage_rate': (
                f"{self._ml_predictions / max(1, self._total_predictions) * 100:.1f}%"
            )
        }


# Instance globale singleton
ml_classifier = MLClassifier()
