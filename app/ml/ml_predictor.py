"""
app/ml/ml_predictor.py

Prédicateur XGBoost pour maintenance prédictive.

Rôle :
    Charge le modèle XGBoost entraîné et son encodeur de labels.
    Expose predict(features_dict) pour obtenir la prédiction + explainabilité SHAP.

Pattern :
    Singleton global — initialisation une seule fois au démarrage.
    Chargement du modèle et SHAP explainer au __init__.
    Si chargement échoue : available=False, predict() retourne None.

Retour de predict() :
    dict avec :
        label_predit     : label prédit (str)
        score_confiance  : proba du label (float, 2 décimales)
        score_normal     : proba classe "normal" (float, 2 décimales)
        score_global     : 1 - score_normal (float, 2 décimales)
        scores_tous_labels : {label: proba} pour tous les labels
        shap_top3        : [3 dicts] features les plus importantes avec contributions
    
    Retourne None si erreur ou modèle indisponible.
"""

import logging
import pickle
import json
from pathlib import Path
from typing import Optional, Dict, List, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Table de traduction features techniques → noms lisibles superviseur
FEATURE_TRANSLATIONS = {
    "sommet_top1_slope_30min": "Température Top1 sommet",
    "sommet_top2_slope_30min": "Température Top2 sommet",
    "sommet_top1_pid_avg_15pts": "Régulateur Top1 sommet",
    "sommet_top2_pid_avg_15pts": "Régulateur Top2 sommet",
    "sommet_top1_zscore": "Anomalie Top1 sommet",
    "sommet_top2_zscore": "Anomalie Top2 sommet",
    "sommet_pid_top1_std_30min": "Variabilité régulateur Top1",
    "sommet_pid_top2_std_30min": "Variabilité régulateur Top2",
    "sommet_temp_minus_setpoint_top1": "Écart consigne Top1 sommet",
    "sommet_temp_minus_setpoint_top2": "Écart consigne Top2 sommet",
    "sommet_pression_warning_active": "Alarme pression sommet",
    "sommet_overtemp_top1_active": "Surchauffe Top1 détectée",
    "sommet_overtemp_top2_active": "Surchauffe Top2 détectée",
    "sonotrode_energy_l1_slope": "Énergie sonotrode L1",
    "sonotrode_energy_l2_slope": "Énergie sonotrode L2",
    "sonotrode_power_l1_mean": "Puissance moyenne sonotrode",
    "fond_bottom1_slope_30min": "Température Top1 fond",
    "fond_bottom2_slope_30min": "Température Top2 fond",
    "fond_bottom1_pid_avg_15pts": "Régulateur Top1 fond",
    "fond_bottom2_pid_avg_15pts": "Régulateur Top2 fond",
    "fond_bottom1_zscore": "Anomalie Top1 fond",
    "fond_bottom2_zscore": "Anomalie Top2 fond",
    "fond_pid_bottom1_std_30min": "Variabilité régulateur Top1 fond",
    "fond_pid_bottom2_std_30min": "Variabilité régulateur Top2 fond",
    "fond_temp_minus_setpoint_bottom1": "Écart consigne Top1 fond",
    "fond_temp_minus_setpoint_bottom2": "Écart consigne Top2 fond",
    "steril_zone_n_slope_30min": "Température zone stérilisation",
    "steril_zone_n_zscore": "Anomalie zone stérilisation",
    "steril_stabilisation_active": "Phase stabilisation active",
    "steril_zone1_pid_avg_15pts": "Régulateur zone 1 stérilisation",
    "steril_zone2_pid_avg_15pts": "Régulateur zone 2 stérilisation",
    "steril_zone1_pid_zscore": "Anomalie régulateur zone 1",
    "steril_zone2_pid_zscore": "Anomalie régulateur zone 2",
    "steril_pid_zone1_std_30min": "Variabilité zone 1",
    "steril_pid_zone2_std_30min": "Variabilité zone 2",
    "h2o2_pump_cmd_feedback_delta": "Retard démarrage pompe H2O2",
    "h2o2_alarm_active": "Alarme H2O2 active",
    "h2o2_pression_slope": "Perte de pression H2O2",
    "h2o2_pression_zscore": "Anomalie pression H2O2",
    "ddf_vide_slope": "Perte de vide DDF",
    "ddf_cip_active": "Mode CIP actif",
    "flowmetre_d_delta_std": "Instabilité débit doseur",
    "flowmetre_d_trend_slope": "Dérive débit doseur",
    "flowmetre_interline_variance_ratio": "Déséquilibre inter-doseurs",
    "dosage_reject_rate_l1": "Taux rejet dosage L1",
    "dosage_reject_rate_l2": "Taux rejet dosage L2",
    "dosage_weight_error_l1": "Erreur poids L1",
    "dosage_weight_error_l2": "Erreur poids L2",
    "dosage_correction_l1": "Correction doseur L1",
    "dosage_correction_l2": "Correction doseur L2",
    "vanne_d_feedback_latency_mean": "Latence retour vanne doseur",
    "vanne_d_feedback_latency_trend": "Dégradation latence vanne",
    "cuve_level_current": "Niveau courant cuve",
    "cuve_level_slope": "Vitesse descente cuve",
    "doseur_compensation_l1": "Compensation doseur L1",
    "doseur_compensation_l2": "Compensation doseur L2",
    "doseur_compensation_delta_l1l2": "Déséquilibre compensation L1/L2",
    "conv_speed_vs_cycle_ratio": "Ratio vitesse/cycle convoyeur",
    "conv_lube_alarm_active": "Alarme lubrification active",
    "conv_hours_since_last_lube": "Heures depuis lubrification",
    "rail_position_vs_setpoint": "Écart position rail",
    "rail_position_slope": "Dérive position rail",
    "vent_run_ratio": "Ratio ventilateurs en marche",
    "mandrin_fail_rate_l1": "Taux échec mandrin L1",
    "mandrin_fail_rate_l2": "Taux échec mandrin L2",
    "embrayage_trip_rate_trend": "Fréquence déclenchements embrayage",
}


class MLPredictor:
    """
    Prédicteur XGBoost singleton.
    Charge modèle et SHAP explainer une seule fois.
    """

    def __init__(self):
        """
        Initialise le modèle XGBoost et SHAP explainer.
        Si erreur : available = False.
        """
        self.model = None
        self.label_encoder = None
        self.explainer = None
        self.feature_names: List[str] = []
        self.available = False

        try:
            # Importer les dépendances ML
            import xgboost as xgb
            import shap

            # Charger modèle XGBoost depuis models/
            model_path = Path(__file__).resolve().parents[2] / "models" / "model_xgboost.json"
            if not model_path.exists():
                raise FileNotFoundError(f"Modèle non trouvé : {model_path}")

            self.model = xgb.XGBClassifier()
            self.model.load_model(str(model_path))
            logger.info(f"[ML_PREDICTOR] Modèle XGBoost chargé : {model_path}")

            # Charger label encoder depuis models/
            encoder_path = Path(__file__).resolve().parents[2] / "models" / "label_encoder.pkl"
            if not encoder_path.exists():
                raise FileNotFoundError(f"Encodeur non trouvé : {encoder_path}")

            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)

            logger.info(
                f"[ML_PREDICTOR] Label encoder chargé : "
                f"{len(self.label_encoder.classes_)} classes"
            )

            # Charger les noms de features depuis BaseScenario
            from app.prediction.base_scenario import BaseScenario
            self.feature_names = BaseScenario.FEATURE_SNAPSHOT_KEYS
            logger.info(f"[ML_PREDICTOR] {len(self.feature_names)} features configurées")

            # Créer SHAP explainer
            self.explainer = shap.TreeExplainer(self.model)
            logger.info("[ML_PREDICTOR] SHAP TreeExplainer créé")

            self.available = True
            logger.info("[ML_PREDICTOR] Initialisation réussie — système ML opérationnel")

        except ImportError as e:
            logger.error(f"[ML_PREDICTOR] Dépendance ML manquante : {e}")
        except Exception as e:
            logger.error(f"[ML_PREDICTOR] Erreur initialisation : {e}", exc_info=True)

    def predict(self, features_dict: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """
        Prédiction XGBoost sur un dictionnaire de 54 features.

        Args:
            features_dict : {feature_name: value} pour les 54 features

        Returns:
            dict avec clés :
                label_predit     : str
                score_confiance  : float (2 décimales)
                score_normal     : float (2 décimales)
                score_global     : float (2 décimales)
                scores_tous_labels : {label: proba}
                shap_top3        : [{feature_humain, contribution}, ...]
            
            None si erreur ou modèle indisponible.
        """
        if not self.available or self.model is None:
            logger.warning("[ML_PREDICTOR] Modèle non disponible — prédiction impossible")
            return None

        try:
            # Construire le vecteur de features dans l'ordre exact
            # Les valeurs manquantes restent NaN — XGBoost les gère
            row_dict = {
                feature_name: features_dict.get(feature_name, np.nan)
                for feature_name in self.feature_names
            }
            X = pd.DataFrame([row_dict])

            # Prédiction probabiliste
            proba = self.model.predict_proba(X)  # shape: (1, n_classes)
            proba = proba[0]  # shape: (n_classes,)

            # Label prédit (indice de probabilité max)
            predicted_class_idx = int(np.argmax(proba))
            label_predit = self.label_encoder.inverse_transform([predicted_class_idx])[0]
            score_confiance = round(float(np.max(proba)), 2)

            # Score de la classe "normal"
            try:
                normal_idx = list(self.label_encoder.classes_).index("normal")
                score_normal = round(float(proba[normal_idx]), 2)
            except (ValueError, IndexError):
                logger.warning("[ML_PREDICTOR] Classe 'normal' non trouvée")
                score_normal = 0.0

            # Score global = 1 - proba(normal)
            score_global = round(1.0 - score_normal, 2)

            # Scores pour tous les labels
            scores_tous_labels = {
                str(label): round(float(prob_val), 4)
                for label, prob_val in zip(self.label_encoder.classes_, proba)
            }

            # SHAP explainability — top 3 features
            shap_values = self.explainer.shap_values(X)  # list of arrays

            # Pour multi-class, on veut les SHAP de la classe prédite
            if isinstance(shap_values, list):
                shap_vals_for_class = shap_values[predicted_class_idx]
            else:
                shap_vals_for_class = shap_values

            shap_vals_for_sample = shap_vals_for_class[0]  # première (unique) ligne

            # Top 3 features par contribution absolue
            abs_shap = np.abs(shap_vals_for_sample)
            top_3_indices = np.argsort(abs_shap)[-3:][::-1]  # décroissant

            shap_top3 = []
            for idx in top_3_indices:
                feature_name = self.feature_names[idx]
                contribution = round(float(shap_vals_for_sample[idx]), 4)
                feature_humain = FEATURE_TRANSLATIONS.get(feature_name, feature_name)

                shap_top3.append({
                    "feature_humain": feature_humain,
                    "contribution": contribution,
                })

            logger.debug(
                f"[ML_PREDICTOR] Prédiction : {label_predit} "
                f"(confiance={score_confiance}, normal={score_normal})"
            )

            return {
                "label_predit": label_predit,
                "score_confiance": score_confiance,
                "score_normal": score_normal,
                "score_global": score_global,
                "scores_tous_labels": scores_tous_labels,
                "shap_top3": shap_top3,
            }

        except Exception as e:
            logger.error(f"[ML_PREDICTOR] Erreur prédiction : {e}", exc_info=True)
            return None


# Singleton global — créé une seule fois au démarrage
_ml_predictor_instance: Optional[MLPredictor] = None


def get_ml_predictor() -> MLPredictor:
    """
    Retourne l'instance singleton du MLPredictor.
    Initialise à la première utilisation.
    """
    global _ml_predictor_instance
    if _ml_predictor_instance is None:
        _ml_predictor_instance = MLPredictor()
    return _ml_predictor_instance
