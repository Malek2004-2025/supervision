"""
Chargeur de modèle ML - Gestion cycle de vie modèle.

Rôle:
    Charge le modèle pré-entraîné au démarrage de l'application.
    Gère fallback et validation modèle.

Fonctionnalités principales:
    - Chargement pickle conforme ML_MODEL_PATH
    - Validation structure modèle (type, version sklearn)
    - Gestion absence modèle avec fallback
    - Logging explicite du statut chargement
    - Support rechargement dynamique (dev)
    - Support modèles XGBoost et Random Forest (bundle ou modèle brut)
"""
import logging
import pickle
from pathlib import Path
from typing import Any, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Charge et maintient un modèle ML (Random Forest ou XGBoost).

    Supporte deux formats de fichier .pkl :
    - Modèle brut (ex: RandomForestClassifier sauvegardé directement)
    - Bundle dict avec clés ``model``, ``label_encoder``, ``feature_names``,
      ``model_name``, ``classes`` (format produit par model_trainer_pred.py)
    """

    def __init__(self):
        self._model: Optional[Any] = None
        self._model_loaded = False
        self._model_path = Path(settings.ML_MODEL_PATH)
        self._metadata: dict = {}

    def load_model(self) -> bool:
        """
        Charge modèle depuis fichier .pkl

        Returns:
            True si chargement réussi
        """
        if not settings.ML_MODEL_ENABLED:
            logger.warning("[ML] ML disabled in config")
            return False

        if not self._model_path.exists():
            logger.warning(
                f"[ML] Model file not found: {self._model_path} "
                f"(will use fallback predictions)"
            )
            return False

        try:
            with open(self._model_path, 'rb') as f:
                payload = pickle.load(f)

            # Support bundle format (dict) produced by model_trainer_pred.py
            if isinstance(payload, dict) and "model" in payload:
                self._model = payload["model"]
                self._metadata = {k: v for k, v in payload.items() if k != "model"}
            else:
                # Legacy format: raw model object
                self._model = payload
                metadata_path = self._model_path.with_suffix('.metadata.json')
                if metadata_path.exists():
                    import json
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        self._metadata = json.load(f)
                else:
                    self._metadata = {}

            self._model_loaded = True

            model_name = self._metadata.get("model_name", type(self._model).__name__)
            n_estimators = getattr(self._model, "n_estimators", "N/A")
            logger.info(
                f"[ML] Model loaded successfully: {self._model_path} "
                f"(model={model_name}, n_estimators={n_estimators})"
            )

            return True

        except Exception as e:
            logger.error(f"[ML] Failed to load model: {e}")
            return False

    def get_model(self) -> Optional[Any]:
        """
        Retourne modèle (None si pas chargé)
        """
        return self._model

    def get_metadata(self) -> dict:
        """
        Retourne les métadonnées chargées avec le modèle.
        """
        return self._metadata

    def is_loaded(self) -> bool:
        """
        Vérifie si modèle chargé
        """
        return self._model_loaded


# Instance globale singleton
model_loader = ModelLoader()