"""
app/ml/ml_independent_runner.py

Runner ML indépendant.

Rôle :
    Exécute une prédiction ML à intervalle régulier, indépendamment des scénarios.
    Sauvegarde le score global.
    Déclenche une alerte synthétique si le score est suffisamment élevé et
    qu'aucun doublon récent n'existe déjà dans t_predictions.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

from app.core.config import settings
from app.core.database import get_connection
from app.prediction.alert_manager import AlertManager
from app.prediction.base_scenario import PredictionResult
from app.ml.ml_predictor import MLPredictor

logger = logging.getLogger(__name__)


MODULE_BY_LABEL = {
    "derive_thermique_sommet": "soudure_sommet",
    "pid_anormal_sommet": "soudure_sommet",
    "pression_air_insuffisante": "soudure_sommet",
    "derive_thermique_fond": "soudure_fond",
    "pid_anormal_fond": "soudure_fond",
    "derive_thermique_steril": "sterilisation",
    "pid_anormal_steril": "sterilisation",
    "defaut_vide_ddf": "sterilisation",
    "defaillance_pompe_h2o2": "sterilisation",
    "derive_pression_h2o2": "sterilisation",
    "derive_debimetre": "dosage",
    "niveau_bas_cuve": "dosage",
    "echec_chargement_mandrin": "chargement",
    "embrayage_mandrin": "chargement",
    "lubrification_convoyeur": "convoyeur",
    "usure_embrayage_chaine": "convoyeur",
    "derive_rail_inferieur": "convoyeur",
    "surcharge_ventilateurs": "convoyeur",
}


def traduire_score(score_confiance: float) -> str:
    """Traduction métier simple du score de confiance."""
    if score_confiance >= 0.85:
        return "Signal fort"
    if score_confiance >= 0.70:
        return "Signal modéré"
    if score_confiance >= 0.60:
        return "Signal faible"
    return "Signal très faible"


class MLIndependentRunner:
    """
    Runner indépendant qui génère une alerte ML synthétique si nécessaire.
    """

    def __init__(self):
        self._last_run_at: Optional[datetime] = None

    def _insert_score_global(self, machine_id: str, score_global: float) -> None:
        """Sauvegarde le score global ML dans t_ml_scores_global."""
        sql = """
            INSERT INTO t_ml_scores_global (
                timestamp, machine_id, score_global, created_at
            )
            VALUES (?, ?, ?, GETDATE())
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (datetime.now(), machine_id, score_global))
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            logger.error(f"[ML_INDEPENDENT_RUNNER] Erreur insertion t_ml_scores_global : {e}")

    def _label_already_seen_recently(self, machine_id: str, label_predit: str) -> bool:
        """
        Vérifie si un label identique a déjà été enregistré dans t_predictions
        durant les 30 dernières minutes pour la machine donnée.
        """
        sql = """
            SELECT TOP 1 id
            FROM t_predictions
            WHERE machine_id = ?
              AND timestamp >= DATEADD(MINUTE, -30, GETDATE())
              AND (scenario_nom = ? OR panne_cible = ?)
            ORDER BY timestamp DESC
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (machine_id, label_predit, label_predit))
            row = cursor.fetchone()
            cursor.close()
            conn.close()
            return row is not None
        except Exception as e:
            logger.error(f"[ML_INDEPENDENT_RUNNER] Erreur vérification doublon : {e}")
            return False

    def _build_prediction_result(
        self,
        label_predit: str,
        score_confiance: float,
        score_global: float,
        shap_top3: list,
        features_dict: dict,
        machine_id: str,
    ) -> PredictionResult:
        """Construit un PredictionResult synthétique pour l'alerte ML."""
        module = MODULE_BY_LABEL.get(label_predit, "inconnu")
        message = (
            f"Le modèle ML détecte une anomalie probable '{label_predit}' "
            f"(confiance {int(score_confiance * 100)}%, {traduire_score(score_confiance)}), "
            f"sans seuil critique dépassé pour le moment."
        )

        return PredictionResult(
            scenario_nom=f"ml_{label_predit}",
            module=module,
            composant="",
            panne_cible=label_predit,
            niveau="Niv2",
            severite="WARNING",
            valeur_actuelle=score_confiance,
            valeur_normale=0.60,
            tendance=0.0,
            temps_restant_min=None,
            message=message,
            timestamp=datetime.now(),
            meta={
                "source": "ML",
                "score_confiance": score_confiance,
                "score_global": score_global,
                "module_declenche": False,
                "shap_top3": shap_top3,
                "features_snapshot": features_dict,
                "machine_id": machine_id,
            },
        )

    async def run(
        self,
        features_dict: dict,
        machine_id: str,
        predictor: MLPredictor,
        alert_manager: AlertManager,
    ) -> None:
        """
        Exécute la prédiction ML indépendante (sans scénario préalable).
        
        RÈGLE MÉTIER:
        Si confidence_score >= ML_INDEPENDENT_CONFIDENCE_THRESHOLD ET anomalie détectée:
            → Construire PredictionResult synthétique
            → Envoyer via alert_manager.process()
        Sinon:
            → Ne rien faire
        
        Les features proviennent du snapshot global (tous les scénarios compilés).
        """
        ml_result = predictor.predict(features_dict)
        if ml_result is None:
            return

        score_global = float(ml_result.get("score_global", 0.0))
        score_confiance = float(ml_result.get("score_confiance", 0.0))
        label_predit = str(ml_result.get("label_predit", ""))
        shap_top3 = ml_result.get("shap_top3", [])
        score_normal = float(ml_result.get("score_normal", 0.0))

        # Persister le score global pour monitoring
        self._insert_score_global(machine_id, score_global)

        # Seuil depuis config
        confidence_threshold = settings.ML_INDEPENDENT_CONFIDENCE_THRESHOLD
        
        # Rejet si confiance insuffisante OU trop de normalité
        if score_confiance < confidence_threshold:
            logger.debug(
                f"[ML_INDEPENDENT_RUNNER] Confiance insuffisante : {label_predit} "
                f"| confiance={score_confiance:.3f} < {confidence_threshold}"
            )
            return
        
        if score_normal >= settings.ML_SCORE_NORMAL_THRESHOLD:
            logger.debug(
                f"[ML_INDEPENDENT_RUNNER] Trop de normalité détectée : {label_predit} "
                f"| score_normal={score_normal:.3f} >= {settings.ML_SCORE_NORMAL_THRESHOLD}"
            )
            return

        # Vérifier doublon récent (même label dans t_predictions)
        if self._label_already_seen_recently(machine_id, label_predit):
            logger.debug(
                f"[ML_INDEPENDENT_RUNNER] Doublon récent ignoré : {label_predit} pour {machine_id}"
            )
            return

        # Construire PredictionResult synthétique (sans scénario préalable)
        result = self._build_prediction_result(
            label_predit=label_predit,
            score_confiance=score_confiance,
            score_global=score_global,
            shap_top3=shap_top3,
            features_dict=features_dict,
            machine_id=machine_id,
        )

        # Traçabilité: marquer que c'est une détection indépendante
        result.meta["module_declenche"] = False
        result.meta["ml_independent"] = True

        logger.info(
            f"[ML_INDEPENDENT_RUNNER] Alerte indépendante détectée : {label_predit} "
            f"| confiance={score_confiance:.3f}"
        )
        
        # Persister via alert_manager (même flux que scénarios)
        alert_manager.process(result, machine_id)


# Singleton global
ml_independent_runner = MLIndependentRunner()
