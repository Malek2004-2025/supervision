"""
app.ml.ood_guard

Adapted OOD Guard for integration in the RG250 backend.

Key points:
- Uses central DB connection from app.core.database
- Uses settings.ML_MODEL_PATH to derive default params path
- Mahalanobis computed with numpy (no scipy dependency)
- Exposes a singleton `ood_guard` and `OODGuard.initialize()` to be
  called from app.main after model_loader.load_model()
"""
import logging
import threading
from pathlib import Path
import pickle
import math
from typing import Optional

import numpy as np

from app.core.config import settings
from app.core.database import get_connection

logger = logging.getLogger(__name__)

_recent_lock = threading.Lock()
_recent_ood_detections: list[dict] = []
_RECENT_OOD_MAX = 100


# Order must match the runtime feature vector used by app.ml.classifier
FEATURE_NAMES = [
    "event_code_encoded",
    "machine_state_encoded",
    "current_speed_ratio",
    "occurrences_last_1h",
    "critical_alarm_active",
    "active_alarms_count",
    "tank_level",
    "minutes_in_current_stop",
    "reject_rate",
    "cip_active",
    "temp_top_deviation",
    "temp_bottom_deviation",
    "temp_steril_max",
    "sterilization_active",
    "speed_trend_15min",
]

N_FEATURES = len(FEATURE_NAMES)


class OODGuard:
    def __init__(self):
        self.pipeline = None
        self.if_detector = None
        self.mahal_mean = None
        self.mahal_cov_inv = None
        self.mahal_threshold = None
        self.is_fitted = False

    def initialize(self, pipeline=None, params_path: Optional[str] = None):
        """Initialize with an existing model pipeline and load params if present."""
        if pipeline is not None:
            self.pipeline = pipeline
            logger.info("[OODGuard] Pipeline injected")

        if params_path is None:
            # default next to ML model file
            ml_path = Path(settings.ML_MODEL_PATH)
            params_path = str(ml_path.with_name("ood_guard_params.pkl"))

        try:
            p = Path(params_path)
            if p.exists():
                with p.open("rb") as f:
                    params = pickle.load(f)
                self.mahal_mean = params.get("mahal_mean")
                self.mahal_cov_inv = params.get("mahal_cov_inv")
                self.mahal_threshold = params.get("mahal_threshold")
                self.if_detector = params.get("if_detector")
                self.is_fitted = True
                logger.info(f"[OODGuard] Params loaded: {params_path}")
            else:
                logger.info(f"[OODGuard] Params file not found: {params_path}")
        except Exception as e:
            logger.exception(f"[OODGuard] Failed loading params: {e}")

    def is_ready(self) -> bool:
        return self.pipeline is not None and self.is_fitted

    # ---------- Mahalanobis (numpy) ----------
    def _mahalanobis_distance(self, x: np.ndarray) -> float:
        diff = x - self.mahal_mean
        # symmetric quadratic form
        val = float(diff.dot(self.mahal_cov_inv).dot(diff.T))
        return math.sqrt(max(0.0, val))

    def _check_mahalanobis(self, x: np.ndarray) -> dict:
        dist = self._mahalanobis_distance(x)
        passed = dist <= (self.mahal_threshold if self.mahal_threshold is not None else float("inf"))
        return {"distance": round(dist, 4), "threshold": round(float(self.mahal_threshold), 4) if self.mahal_threshold is not None else None, "passed": passed}

    # ---------- Isolation Forest ----------
    def _check_isolation_forest(self, x: np.ndarray) -> dict:
        if self.if_detector is None:
            return {"anomaly_score": 0.0, "passed": True}
        raw = self.if_detector.score_samples(x.reshape(1, -1))[0]
        anomaly_score = float(1 - (raw - (-1)) / (0 - (-1)))
        anomaly_score = max(0.0, min(1.0, anomaly_score))
        passed = anomaly_score <= 0.75
        return {"anomaly_score": round(anomaly_score, 4), "passed": passed}

    # ---------- Confidence ----------
    def _check_confidence(self, x: np.ndarray) -> dict:
        if self.pipeline is None:
            return {"label": None, "confidence": 0.0, "passed": True}
        proba = self.pipeline.predict_proba(x.reshape(1, -1))[0]
        label = int(np.argmax(proba))
        confidence = float(np.max(proba))
        passed = confidence >= 0.60
        return {"label": label, "confidence": round(confidence, 4), "proba": [float(p) for p in proba], "passed": passed}

    def predict(self, x: np.ndarray, verbose: bool = False) -> dict:
        """Apply 3-layer OOD guard on a 1D numpy vector of shape (N_FEATURES,).

        Returns a dict with keys:
            needs_human_validation (bool), final_status (str), hitl_id (int|None), details...
        """
        if not self.is_fitted:
            logger.debug("[OODGuard] Not fitted — skipping OOD checks")
            return {"needs_human_validation": False, "passed": True}

        assert x.shape[0] == N_FEATURES
        result = {"needs_human_validation": False, "final_status": None, "hitl_id": None}

        c1 = self._check_mahalanobis(x)
        result["mahalanobis"] = c1
        if not c1["passed"]:
            result.update({"needs_human_validation": True, "final_status": "UNKNOWN"})
            # persist into DB via get_connection
            result["hitl_id"] = self._log_unknown_state(x, result)
            return result

        c2 = self._check_isolation_forest(x)
        result["isolation_forest"] = c2
        if not c2["passed"]:
            result.update({"needs_human_validation": True, "final_status": "SUSPECT"})
            result["hitl_id"] = self._log_unknown_state(x, result)
            return result

        c3 = self._check_confidence(x)
        result["confidence"] = c3
        if not c3["passed"]:
            result.update({"needs_human_validation": True, "final_status": "AMBIGUOUS"})
            result["hitl_id"] = self._log_unknown_state(x, result)
            return result

        result.update({"needs_human_validation": False, "final_status": "OK", "predicted_label": c3.get("label"), "confidence": c3.get("confidence")})
        return result

    # ---------- Persistence ----------
    def _log_unknown_state(self, x: np.ndarray, result: dict) -> Optional[int]:
        try:
            conn = get_connection()
            cursor = conn.cursor()

            cols = [
                "timestamp", "detection_reason", "message",
                "current_speed_ratio", "occurrences_last_1h", "active_alarms_count",
                "tank_level", "minutes_in_current_stop", "reject_rate",
                "temp_top_deviation", "temp_bottom_deviation", "temp_steril_max",
                "speed_trend_15min", "event_code", "machine_state",
                "critical_alarm_active", "cip_active", "sterilization_active",
            ]

            placeholders = ", ".join(["?"] * len(cols[3:]))
            sql = f"INSERT INTO hitl_unknown_states (timestamp, detection_reason, message, current_speed_ratio, occurrences_last_1h, active_alarms_count, tank_level, minutes_in_current_stop, reject_rate, temp_top_deviation, temp_bottom_deviation, temp_steril_max, speed_trend_15min, event_code, machine_state, critical_alarm_active, cip_active, sterilization_active) OUTPUT INSERTED.id VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"

            # Map x according to FEATURE_NAMES and classifier order
            feature_map = {name: float(val) for name, val in zip(FEATURE_NAMES, x)}

            values = (
                None,
                result.get("final_status"),
                str(result.get("confidence", "")),
                feature_map.get("current_speed_ratio", 0.0),
                feature_map.get("occurrences_last_1h", 0.0),
                feature_map.get("active_alarms_count", 0.0),
                feature_map.get("tank_level", 0.0),
                feature_map.get("minutes_in_current_stop", 0.0),
                feature_map.get("reject_rate", 0.0),
                feature_map.get("temp_top_deviation", 0.0),
                feature_map.get("temp_bottom_deviation", 0.0),
                feature_map.get("temp_steril_max", 0.0),
                feature_map.get("speed_trend_15min", 0.0),
                int(feature_map.get("event_code_encoded", 0)),
                int(feature_map.get("machine_state_encoded", 0)),
                int(feature_map.get("critical_alarm_active", 0)),
                int(feature_map.get("cip_active", 0)),
                int(feature_map.get("sterilization_active", 0)),
            )

            cursor.execute(sql, values)
            row = cursor.fetchone()
            conn.commit()
            cursor.close()
            conn.close()

            hitl_id = int(row[0]) if row else None

            with _recent_lock:
                _recent_ood_detections.insert(0, {
                    "id": hitl_id,
                    "timestamp": None,
                    "detection_reason": result.get("final_status"),
                    "message": str(result.get("confidence", "")),
                    "mahalanobis": result.get("mahalanobis"),
                    "isolation_forest": result.get("isolation_forest"),
                    "confidence": result.get("confidence"),
                    "final_status": result.get("final_status"),
                })
                del _recent_ood_detections[_RECENT_OOD_MAX:]

            return hitl_id
        except Exception:
            logger.exception("[OODGuard] Failed to insert unknown state into DB")
            return None


def get_recent_ood_detections(limit: int = 20) -> list[dict]:
    with _recent_lock:
        return [dict(item) for item in _recent_ood_detections[:limit]]


# singleton
ood_guard = OODGuard()
