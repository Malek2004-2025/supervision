"""
Vecteur d'entrée pour le modèle radar (XGBoost) — aligné sur FEATURE_COLUMNS.

Les scénarios prédictifs mettent à jour features_cache à chaque compute();
l'ordre des colonnes doit être identique à celui utilisé à l'entraînement.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from app.prediction import features_cache
from app.prediction.supervisor_manager import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def build_radar_feature_matrix(
    machine_id: str,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Construit X de shape (1, n_features) dans l'ordre FEATURE_COLUMNS.

    Returns:
        (X, meta) où meta contient nb_missing, keys_partial, updated_at
    """
    snap = features_cache.get_snapshot(machine_id)
    updated_at = features_cache.get_updated_at(machine_id)

    row: list[float] = []
    missing_keys: list[str] = []

    for key in FEATURE_COLUMNS:
        v = snap.get(key)
        if v is None:
            row.append(float(fill_value))
            missing_keys.append(key)
        else:
            try:
                row.append(float(v))
            except (TypeError, ValueError):
                row.append(float(fill_value))
                missing_keys.append(key)

    X = np.asarray([row], dtype=np.float32)
    meta = {
        "n_features": len(FEATURE_COLUMNS),
        "nb_missing": len(set(missing_keys)),
        "missing_sample": missing_keys[:8],
        "updated_at": updated_at,
    }
    if missing_keys:
        logger.debug(
            "[RADAR] %s clés manquantes ou non numériques (remplies à %s)",
            len(set(missing_keys)),
            fill_value,
        )
    return X, meta
