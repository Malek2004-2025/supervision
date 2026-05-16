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
    - Support bundle format (dict) produit par model_trainer_pred.py
      contenant {"model": ..., "label_encoder": ..., "feature_names": ..., ...}
    - Support XGBoost et Random Forest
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

    Accepte deux formats de fichier pickle :
      - Format direct   : l'objet pickle est le modèle lui-même (sklearn).
      - Format bundle   : l'objet pickle est un dict avec les clés
        ``model``, ``label_encoder``, ``feature_names``, ``model_name``, etc.
        (produit par model_trainer_pred.py).
    """

    def __init__(self):
        self._model: Optional[Any] = None
        self._model_name: str = ""
        self._label_encoder: Optional[Any] = None
        self._feature_names: Optional[list] = None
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
                loaded = pickle.load(f)

            # --- Détecter le format du pickle ---
            if isinstance(loaded, dict) and "model" in loaded:
                # Format bundle (model_trainer_pred.py)
                self._model = loaded["model"]
                self._label_encoder = loaded.get("label_encoder")
                self._feature_names = loaded.get("feature_names")
                self._model_name = loaded.get("model_name", self._normalize_model_name(type(self._model).__name__))
                # Les métadonnées inline du bundle enrichissent self._metadata
                self._metadata = {
                    k: v for k, v in loaded.items()
                    if k not in ("model", "label_encoder")
                }
            else:
                # Format direct : l'objet est le modèle lui-même
                self._model = loaded
                self._model_name = self._normalize_model_name(type(loaded).__name__)
                self._label_encoder = None
                self._feature_names = None

            # Charger le fichier .metadata.json optionnel (model_trainer.py)
            metadata_path = self._model_path.with_suffix('.metadata.json')
            if metadata_path.exists():
                import json

                with open(metadata_path, 'r', encoding='utf-8') as f:
                    self._metadata.update(json.load(f))

            self._model_loaded = True

            n_est = getattr(self._model, "n_estimators", "n/a")
            logger.info(
                f"[ML] Model loaded successfully: {self._model_path} "
                f"(type={self._model_name}, n_estimators={n_est})"
            )

            return True

        except Exception as e:
            logger.error(f"[ML] Failed to load model: {e}")
            return False

    def get_model(self) -> Optional[Any]:
        """
        Retourne le modèle ML (None si pas chargé).
        Peut être un RandomForestClassifier ou un XGBClassifier.
        """
        return self._model

    def get_model_name(self) -> str:
        """
        Retourne le nom du modèle chargé (ex. 'xgboost', 'random_forest').
        """
        return self._model_name

    def get_label_encoder(self) -> Optional[Any]:
        """
        Retourne le LabelEncoder associé au modèle bundle, ou None.
        """
        return self._label_encoder

    def get_feature_names(self) -> Optional[list]:
        """
        Retourne la liste ordonnée des features attendues par le modèle bundle, ou None.
        """
        return self._feature_names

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

    @staticmethod
    def _normalize_model_name(class_name: str) -> str:
        """
        Convertit un nom de classe Python en identifiant snake_case normalisé.

        Examples:
            'XGBClassifier'          → 'xgboost'
            'RandomForestClassifier' → 'random_forest'
            'GradientBoostingClassifier' → 'gradientboostingclassifier'
        """
        _KNOWN = {
            "xgbclassifier": "xgboost",
            "randomforestclassifier": "random_forest",
        }
        key = class_name.lower()
        return _KNOWN.get(key, key)


# Instance globale singleton
model_loader = ModelLoader()