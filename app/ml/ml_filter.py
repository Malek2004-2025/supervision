"""
app/ml/ml_filter.py

Validateur ML pour anomalies détectées par les scénarios.

Rôle :
    Reçoit un PredictionResult produit par un scénario et les features actuelles.
    Interroge le prédicteur ML XGBoost (source de vérité finale).
    Applique les règles métier:
        1. Si score_normal >= threshold: bloquer comme fausse alerte
        2. Si label_scenario ≠ label_ml:
           - Si confidence < threshold: garder label_scenario + envoyer
           - Si confidence >= threshold: utiliser label_ml + envoyer
        3. Enrichit le résultat avec scores et explainabilité SHAP

Architecture :
    Les scénarios produisent une anomalie candidate.
    Le filtre ML valide cette anomalie avec le modèle XGBoost.
    Le résultat validé passe à alert_manager pour persistance.
"""

import json
import logging
from typing import Optional

from app.core.config import settings
from app.core.database import get_connection
from app.prediction.base_scenario import PredictionResult
from app.ml.ml_predictor import MLPredictor

logger = logging.getLogger(__name__)


def _insert_ml_blocked(
    timestamp,
    scenario_nom_module: str,
    label_ml_predit: str,
    score_normal: float,
    features_snapshot: dict,
    machine_id: Optional[str],
) -> None:
    """
    Enregistre une alerte bloquée par le filtre ML dans t_ml_blocked.
    Les erreurs sont loggées silencieusement sans casser le flux principal.
    """
    sql = """
        INSERT INTO t_ml_blocked (
            timestamp, machine_id, scenario_nom_module,
            label_ml_predit, score_normal, features_snapshot, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, GETDATE())
    """

    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            sql,
            (
                timestamp,
                machine_id,
                scenario_nom_module,
                label_ml_predit,
                score_normal,
                json.dumps(features_snapshot, ensure_ascii=False),
            ),
        )
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        logger.error(f"[ML_FILTER] Erreur insertion t_ml_blocked : {e}")


def filter_and_enrich(
    result: PredictionResult,
    features_dict: dict,
    predictor: MLPredictor,
) -> Optional[PredictionResult]:
    """
    Valide et enrichit une alerte scénario avec le modèle ML XGBoost.

    RÈGLES MÉTIER APPLIQUÉES (PAR ORDRE):

    1. Si modèle ML indisponible:
       → Garder l'alerte du scénario (fallback sûr)

    2. Si score_normal >= ML_SCORE_NORMAL_THRESHOLD:
       → REJETER comme fausse alerte (le modèle voit trop de normalité)
       → Audit dans t_ml_blocked

    3. Si label_scenario ≠ label_ml:
       - Si confidence_score < ML_CONFIDENCE_THRESHOLD:
         → Garder label_scenario (modèle pas assez confiant)
         → Flag dans meta: "ml_label_suggested" (information mais non appliquée)
       - Si confidence_score >= ML_CONFIDENCE_THRESHOLD:
         → Corriger vers label_ml (modèle fait autorité)
         → Flag dans meta: "ml_label_applied"

    4. ENRICHIR le résultat avec scores ML et explainabilité

    Args:
        result: PredictionResult du scénario (label_scenario + features_metadata)
        features_dict: Dictionnaire de 62 features depuis scénarios
        predictor: Instance MLPredictor (XGBoost)

    Returns:
        PredictionResult validé + enrichi, ou None si rejeté par ML
    """
    
    # Étape 1: Appel modèle ML
    ml_result = predictor.predict(features_dict)
    if ml_result is None:
        logger.warning(
            f"[ML_FILTER] Modèle ML indisponible — alerte scénario conservée : {result.scenario_nom}"
        )
        return result

    # Extraction des résultats ML
    score_normal = float(ml_result.get("score_normal", 0.0))
    label_predit = str(ml_result.get("label_predit", ""))
    score_confiance = float(ml_result.get("score_confiance", 0.0))
    score_global = float(ml_result.get("score_global", 0.0))
    shap_top3 = ml_result.get("shap_top3", [])

    machine_id = result.meta.get("machine_id") if result.meta else None
    
    # Seuils depuis config
    score_normal_threshold = settings.ML_SCORE_NORMAL_THRESHOLD
    confidence_threshold = settings.ML_CONFIDENCE_THRESHOLD

    # Étape 2: REJET si trop de normalité détectée
    if score_normal >= score_normal_threshold:
        logger.info(
            f"[ML_FILTER] ❌ REJET (normalité détectée) : {result.scenario_nom} "
            f"| score_normal={score_normal:.3f} >= {score_normal_threshold}"
        )
        _insert_ml_blocked(
            timestamp=result.timestamp,
            scenario_nom_module=result.scenario_nom,
            label_ml_predit=label_predit,
            score_normal=score_normal,
            features_snapshot=features_dict,
            machine_id=machine_id,
        )
        return None

    # Étape 3: DÉCISION si label diffère
    label_corrected = False
    ml_suggestion = None

    if label_predit != result.scenario_nom:
        if score_confiance < confidence_threshold:
            # Modèle pas assez confiant: garder scénario
            logger.info(
                f"[ML_FILTER] ⚠️  LABEL DIVERGENT (confiance faible) : {result.scenario_nom} vs {label_predit} "
                f"| confidence={score_confiance:.3f} < {confidence_threshold}"
            )
            ml_suggestion = label_predit  # Pour info dans meta
        else:
            # Modèle suffisamment confiant: appliquer sa correction
            logger.info(
                f"[ML_FILTER] ✅ CORRECTION APPLIQUÉE : {result.scenario_nom} → {label_predit} "
                f"| confidence={score_confiance:.3f} >= {confidence_threshold}"
            )
            original_label = result.scenario_nom
            result.scenario_nom = label_predit
            result.panne_cible = label_predit
            label_corrected = True

    # Étape 4: ENRICHISSEMENT du résultat
    if result.meta is None:
        result.meta = {}

    result.meta["source"] = "module"
    result.meta["score_confiance"] = score_confiance
    result.meta["score_normal"] = score_normal
    result.meta["score_global"] = score_global
    result.meta["shap_top3"] = shap_top3
    result.meta["features_snapshot"] = features_dict
    
    # Traçabilité des décisions ML
    if ml_suggestion is not None:
        result.meta["ml_label_suggested"] = ml_suggestion
    if label_corrected:
        result.meta["ml_label_original"] = original_label
        result.meta["ml_label_applied"] = label_predit

    logger.debug(
        f"[ML_FILTER] ✓ ALERTE VALIDÉE : {result.scenario_nom} "
        f"| severite={result.severite} | confiance={score_confiance:.3f}"
    )

    return result
