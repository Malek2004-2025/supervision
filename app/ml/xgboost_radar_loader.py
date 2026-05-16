"""
Charge le modèle XGBoost « radar d'anticipation » (classifieur multi-classe).

Fichier attendu : pickle ou joblib selon export à l'entraînement.
Métadonnées : JSON à côté du .pkl (même nom + .metadata.json)
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


class XGBoostRadarLoader:
    def __init__(self) -> None:
        self._model: Any = None
        self._metadata: dict[str, Any] = {}
        self._loaded = False

    def load(self) -> bool:
        if not getattr(settings, "RADAR_XGB_ENABLED", False):
            logger.info("[RADAR_XGB] Désactivé (RADAR_XGB_ENABLED=false)")
            return False

        path = Path(getattr(settings, "RADAR_XGB_MODEL_PATH", ""))
        if not path.exists():
            logger.warning("[RADAR_XGB] Fichier modèle introuvable : %s", path)
            return False

        try:
            with open(path, "rb") as f:
                self._model = pickle.load(f)
        except Exception as e:
            logger.error("[RADAR_XGB] Chargement impossible : %s", e)
            return False

        meta_path = path.with_suffix(".metadata.json")
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                self._metadata = json.load(f)
        else:
            self._metadata = {}
            logger.warning(
                "[RADAR_XGB] Pas de %s — utiliser classes / suppress par défaut",
                meta_path.name,
            )

        self._loaded = True
        logger.info("[RADAR_XGB] Modèle chargé : %s", path)
        return True

    def is_loaded(self) -> bool:
        return self._loaded

    def get_model(self) -> Any:
        return self._model

    def get_metadata(self) -> dict[str, Any]:
        return self._metadata


xgboost_radar_loader = XGBoostRadarLoader()
