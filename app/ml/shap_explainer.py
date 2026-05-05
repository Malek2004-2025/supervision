"""
SHAP explainer integration for RG250 backend.

This module computes SHAP top-N feature contributions for a numeric
feature vector of length 15 (same order as `app.ml.ood_guard.FEATURE_NAMES`).
It uses the central DB connection (`app.core.database.get_connection`) to save
results and obtains the model via `app.ml.model_loader` when none is passed.
"""
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pickle
import shap

from app.core.database import get_connection
from app.ml.model_loader import model_loader
from app.ml.ood_guard import FEATURE_NAMES

logger = logging.getLogger(__name__)

MODEL_PATH = None  # prefer using model_loader
SQL_TABLE = "t_shap_explanations"
TOP_N = 3

LABEL_NAMES = {0: "INFO", 1: "WARNING", 2: "CRITICAL"}


class ShapExplainer:
    def __init__(self, model_type: str = "rf"):
        self.model_type = model_type.lower()
        self.explainer = None
        self.model = None
        self.X_background = None

    def load(self, X_train: np.ndarray, model=None):
        """Load model and prepare SHAP explainer.

        Args:
            X_train: numpy array (n_samples, n_features) numeric background
            model: optional sklearn model; if None uses model_loader.get_model()
        """
        if model is None:
            model = model_loader.get_model()

        if model is None:
            raise RuntimeError("No model available for SHAP explainer")

        self.model = model

        # Background sample for KernelExplainer
        try:
            self.X_background = shap.sample(X_train, 50)
        except Exception:
            # fallback to simple subsample
            self.X_background = X_train[np.random.choice(len(X_train), min(50, len(X_train)), replace=False)]

        if self.model_type == "svm":
            def model_predict(X):
                return self.model.predict_proba(X)

            self.explainer = shap.KernelExplainer(model_predict, self.X_background)
            logger.info("[SHAP] KernelExplainer initialized")

        elif self.model_type == "rf":
            try:
                self.explainer = shap.TreeExplainer(self.model)
                logger.info("[SHAP] TreeExplainer initialized")
            except Exception as e:
                logger.exception(f"[SHAP] TreeExplainer init failed: {e}")
                raise
        else:
            raise ValueError("model_type must be 'svm' or 'rf'")

    def explain(self, x: np.ndarray, predicted_label: int) -> list:
        """Return top-N SHAP feature contributions for input vector `x`.

        x shape: (n_features,) matching FEATURE_NAMES
        """
        if self.explainer is None:
            raise RuntimeError("Explainer not initialized. Call load().")

        X_input = x.reshape(1, -1)

        shap_values = self.explainer.shap_values(X_input)

        # compatibility across shap versions
        if isinstance(shap_values, list):
            contributions = np.array(shap_values[predicted_label])[0]
        else:
            # (1, n_features, n_classes) or (n_features,) depending on explainer
            try:
                contributions = np.array(shap_values[0])[:, predicted_label][0]
            except Exception:
                contributions = np.array(shap_values)[0]

        indices = np.argsort(np.abs(contributions))[::-1]

        top = []
        for rank, idx in enumerate(indices[:TOP_N], start=1):
            top.append({
                "feature": FEATURE_NAMES[idx],
                "shap_value": round(float(contributions[idx]), 4),
                "rang": rank,
            })

        return top

    def save_to_sql(self, timestamp: datetime, event_id: Optional[int], predicted_label: int, top_features: list):
        sql = f"""
        INSERT INTO {SQL_TABLE} (
            timestamp,
            event_id,
            predicted_label,
            predicted_label_name,
            feature_1_name, feature_1_shap,
            feature_2_name, feature_2_shap,
            feature_3_name, feature_3_shap
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp)
            except Exception:
                timestamp = datetime.now()

        def get(rank):
            f = next((x for x in top_features if x["rang"] == rank), None)
            return (f["feature"], f["shap_value"]) if f else (None, None)

        f1n, f1v = get(1)
        f2n, f2v = get(2)
        f3n, f3v = get(3)

        values = (
            timestamp,
            event_id,
            predicted_label,
            LABEL_NAMES.get(predicted_label, str(predicted_label)),
            f1n, f1v,
            f2n, f2v,
            f3n, f3v,
        )

        conn = None
        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, values)
            conn.commit()
            logger.info(f"[SHAP] Saved SHAP top{TOP_N} for event_id={event_id}")
        except Exception:
            logger.exception("[SHAP] Failed to save explanation to DB")
        finally:
            if conn:
                conn.close()

    def explain_and_save(self, x: np.ndarray, timestamp: datetime, predicted_label: int, event_id: Optional[int] = None):
        top = self.explain(x, predicted_label)
        self.save_to_sql(timestamp, event_id, predicted_label, top)
        return top
