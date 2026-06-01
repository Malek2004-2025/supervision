"""
app.ml.xgboost_guard

Garde-fou léger pour les injections d'alertes prédictives.

Contrat attendu par demo_simulation.py et /monitor/inject-alert :
	- evaluate(machine_id, snapshot, result=None)
	- singleton xgboost_guard

Comportement:
	- charge paresseusement un artefact modèle si disponible
	- fail open si les artefacts sont absents ou invalides
	- expose un verdict simple compatible Swagger / démo
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
	import xgboost as xgb
except ImportError:  # pragma: no cover - handled at runtime
	xgb = None

from app.prediction.base_scenario import BaseScenario

logger = logging.getLogger(__name__)


class XGBoostGuard:
	def __init__(self):
		self._model = None
		self._label_encoder = None
		self._loaded = False
		self._load_error: Optional[str] = None

	def _log_path_probe(self, artifact_name: str, path: Path) -> None:
		logger.info(
			f"[XGBOOST_GUARD] probe {artifact_name} | path={path} | exists={path.exists()}"
		)

	def _candidate_paths(self) -> list[Path]:
		root = Path(__file__).resolve().parents[2]
		return [
			root / "app" / "models" / "model_xgboost.json",
			root / "models" / "model_xgboost.json",
			root / "app" / "models" / "model_xgboost.pkl",
			root / "models" / "model_xgboost.pkl",
			root / "app" / "models" / "label_encoder.pkl",
			root / "models" / "label_encoder.pkl",
		]

	def _load_artifacts(self) -> None:
		if self._loaded:
			return

		paths = self._candidate_paths()
		for path in paths:
			if path.name.startswith("model_xgboost"):
				self._log_path_probe(path.name, path)
			elif path.name == "label_encoder.pkl":
				self._log_path_probe(path.name, path)

		model_path = next((path for path in paths if path.name.startswith("model_xgboost") and path.exists()), None)
		encoder_path = next((path for path in paths if path.name == "label_encoder.pkl" and path.exists()), None)

		if model_path is None:
			self._load_error = "model_xgboost.json introuvable"
			logger.warning("[XGBOOST_GUARD] model_xgboost.json introuvable")
			self._loaded = True
			return

		try:
			if xgb is None:
				raise ImportError("xgboost n'est pas installé")

			booster = xgb.Booster()
			booster.load_model(str(model_path))
			self._model = booster

			if encoder_path is not None:
				with encoder_path.open("rb") as handle:
					self._label_encoder = pickle.load(handle)

			self._loaded = True
			self._load_error = None
			logger.info(f"[XGBOOST_GUARD] Modèle chargé: {model_path}")
		except Exception as exc:
			self._load_error = str(exc)
			self._loaded = True
			logger.warning(f"[XGBOOST_GUARD] chargement impossible: {exc}")

	def _snapshot_vector(self, snapshot: dict[str, Any]) -> np.ndarray:
		values = []
		for feature_name in BaseScenario.FEATURE_SNAPSHOT_KEYS:
			value = snapshot.get(feature_name, 0.0)
			if value is None:
				value = 0.0
			if isinstance(value, bool):
				value = 1.0 if value else 0.0
			try:
				values.append(float(value))
			except (TypeError, ValueError):
				values.append(0.0)
		return np.array(values, dtype=float).reshape(1, -1)

	def _snapshot_dmatrix(self, snapshot: dict[str, Any]):
		if xgb is None:
			raise ImportError("xgboost n'est pas installé")

		vector = self._snapshot_vector(snapshot)
		return xgb.DMatrix(vector, feature_names=BaseScenario.FEATURE_SNAPSHOT_KEYS)

	def _decode_label(self, label: Any) -> Any:
		if self._label_encoder is None:
			if hasattr(self._model, "feature_names") and getattr(self._model, "feature_names", None):
				return label
			return label

		try:
			if hasattr(self._label_encoder, "inverse_transform"):
				if isinstance(label, np.ndarray):
					label = label.reshape(-1)
				if isinstance(label, (list, tuple, np.ndarray)):
					return self._label_encoder.inverse_transform([int(label[0])])[0]
				return self._label_encoder.inverse_transform([int(label)])[0]
		except Exception:
			return label
		return label

	def _label_allows_alert(self, label: Any) -> bool:
		if isinstance(label, str):
			normalized = label.lower()
			return not any(token in normalized for token in ("anomaly", "anomal", "suspect", "unknown"))
		try:
			return int(label) == 0
		except (TypeError, ValueError):
			return True

	def evaluate(self, machine_id: str, snapshot: dict[str, Any], result: Any = None) -> dict:
		self._load_artifacts()

		vector_keys = [key for key in BaseScenario.FEATURE_SNAPSHOT_KEYS if snapshot.get(key) is not None]

		if self._model is None:
			return {
				"allowed": True,
				"reason": self._load_error or "model_unavailable",
				"label": None,
				"confidence": None,
				"machine_id": machine_id,
				"snapshot_keys": len(vector_keys),
			}

		try:
			label = None
			confidence = None
			dmatrix = self._snapshot_dmatrix(snapshot)

			if hasattr(self._model, "predict_proba"):
				proba = np.asarray(self._model.predict_proba(dmatrix))[0]
				label = int(np.argmax(proba))
				confidence = float(np.max(proba))
			elif hasattr(self._model, "predict"):
				try:
					prediction = self._model.predict(dmatrix, output_margin=False)
				except Exception as exc:
					logger.exception(
						"[XGBOOST_GUARD] prediction failed | "
						f"machine_id={machine_id} | error={exc}"
					)
					raise

				probabilities = np.asarray(prediction)
				if probabilities.ndim > 1:
					probabilities = probabilities[0]
					# For multiclass boosters, prediction is a probability vector.
					label = int(np.argmax(probabilities)) if probabilities.size else None
					confidence = float(np.max(probabilities)) if probabilities.size else None
				elif probabilities.ndim == 1 and probabilities.size > 1:
					# Defensive fallback for unexpected 1D multiclass outputs.
					label = int(np.argmax(probabilities))
					confidence = float(np.max(probabilities))
				elif isinstance(prediction, np.ndarray):
					label = prediction.flatten()[0]
					confidence = float(np.max(probabilities)) if probabilities.size else None
				elif isinstance(prediction, (list, tuple)):
					label = prediction[0]
					confidence = float(np.max(probabilities)) if probabilities.size else None
				else:
					label = prediction
					confidence = float(np.max(probabilities)) if probabilities.size else None
			elif isinstance(self._model, dict):
				label = self._model.get("label")
				confidence = self._model.get("confidence")

			label = self._decode_label(label)
			allowed = self._label_allows_alert(label)

			if confidence is not None and confidence < 0.55:
				allowed = True
				reason = "low_confidence"
			elif allowed:
				reason = "normal"
			else:
				reason = "anomaly_detected"

			return {
				"allowed": allowed,
				"reason": reason,
				"label": label,
				"confidence": round(float(confidence), 4) if confidence is not None else None,
				"machine_id": machine_id,
				"snapshot_keys": len(vector_keys),
			}
		except Exception as exc:
			logger.exception(
				"[XGBOOST_GUARD] garde-fou indisponible, alerte laissée passer | "
				f"reason={exc}"
			)
			return {
				"allowed": True,
				"reason": "inference_error",
				"label": None,
				"confidence": None,
				"machine_id": machine_id,
				"snapshot_keys": len(vector_keys),
			}


xgboost_guard = XGBoostGuard()
