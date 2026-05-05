"""
app/prediction/scenarios/dosage/timeout_vanne_dosage.py

Scénario Niv1 : Timeout vanne dosage
Détection de dérive du temps d'ouverture des vannes de dosage.
"""

from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.prediction.base_scenario import BaseScenario, PredictionResult


class TimeoutVanneDosage(BaseScenario):
    scenario_nom = "timeout_vanne_dosage"
    module = "dosage"
    panne_cible = "Timeout vanne dosage"
    niveau = "Niv1"

    # Configuration des doseurs: (start_tag, feedback_tag, preset_tag, alarm_tag, composant)
    DOSEURS = [
        ("M00411", "I01129", "R00461", "M00960", "Vanne dosage L1-1"),
        ("M00412", "I01130", "R00462", "M00961", "Vanne dosage L1-2"),
        ("M00416", "I01146", "R00466", "M00964", "Vanne dosage L2-2"),
        ("M00417", "I01147", "R00467", "M00965", "Vanne dosage L2-3"),
    ]

    HISTORY_SIZE = 500                # cycles pour régression
    THRESHOLD_WARNING1 = 0.70         # 70% → INFO
    THRESHOLD_WARNING2 = 0.85         # 85% → WARNING
    THRESHOLD_CRITICAL = 0.95         # 95% → CRITICAL
    FEEDBACK_TIMEOUT_FACTOR = 2.0     # 2 * preset_ms
    MIN_SLOPE_FOR_PROJECTION = 0.5    # ms/cycle
    DEFAULT_PRESET_MS = 3000
    HISTORY_WINDOW_SEC = 1800         # 30 min pour tags bruts
    FEATURE_WINDOW_SEC = 86400        # 24h pour delta_ms (feature dérivée)
    DEFAULT_CYCLES_PER_MINUTE = 83.0  # 5000 paquets/h (cadence machine par défaut)
    ZSCORE_THRESHOLD = 3.0            # écart-type pour alerte renforcée

    def __init__(self):
        super().__init__()
        self._last_start_state: Dict[int, bool] = {}
        self._last_feedback_state: Dict[int, bool] = {}
        self._pending: Dict[int, Optional[Tuple[datetime, int]]] = {}
        self._history: Dict[int, deque] = {}      # delta_ms
        self._timestamps: Dict[int, deque] = {}   # timestamps associés (pour Z-score glissant)
        self.vanne_d_feedback_latency_mean = None
        self.vanne_d_feedback_latency_trend = None

        for idx in range(len(self.DOSEURS)):
            self._last_start_state[idx] = False
            self._last_feedback_state[idx] = False
            self._pending[idx] = None
            self._history[idx] = deque(maxlen=self.HISTORY_SIZE)
            self._timestamps[idx] = deque(maxlen=self.HISTORY_SIZE)

    def is_active(self, cache) -> bool:
        prod = self._read_bool(cache, "M00175")
        return prod

    def _get_preset_ms(self, cache, preset_tag: str, idx: int) -> int:
        val = self._read_float(cache, preset_tag)
        if val is None or val <= 0:
            self._logger.warning(
                f"[{self.scenario_nom}] Preset doseur {idx} ({preset_tag}) invalide, "
                f"utilise défaut {self.DEFAULT_PRESET_MS}ms"
            )
            return self.DEFAULT_PRESET_MS
        return int(val)

    def _feed_tags_history(self, cache, tag_history, idx: int) -> None:
        """Alimente tag_history avec les tags bruts de ce doseur."""
        start_tag, feedback_tag, preset_tag, alarm_tag, _ = self.DOSEURS[idx]
        self._feed_history_from_cache(cache, tag_history, start_tag, self.HISTORY_WINDOW_SEC)
        self._feed_history_from_cache(cache, tag_history, feedback_tag, self.HISTORY_WINDOW_SEC)
        self._feed_history_from_cache(cache, tag_history, preset_tag, self.HISTORY_WINDOW_SEC)
        self._feed_history_from_cache(cache, tag_history, alarm_tag, self.HISTORY_WINDOW_SEC)

    def _store_delta_feature(self, tag_history, idx: int, delta_ms: float, timestamp: datetime) -> None:
        """Stocke la feature dérivée delta_ms dans tag_history."""
        tag_name = f"delta_ms_doseur_{idx}"
        tag_history.add(tag_name, delta_ms, timestamp, window_seconds=self.FEATURE_WINDOW_SEC)

    def _linear_regression(self, values: List[float]) -> Tuple[float, float, float]:
        n = len(values)
        if n < 3:
            return 0.0, 0.0, 0.0
        x = np.arange(n)
        y = np.array(values)
        try:
            A = np.vstack([x, np.ones(n)]).T
            m, c = np.linalg.lstsq(A, y, rcond=None)[0]
            y_pred = m * x + c
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            return float(m), float(c), float(r2)
        except Exception:
            return 0.0, 0.0, 0.0

    def _compute_zscore(self, idx: int, current_delta: float) -> Optional[float]:
        """Retourne le Z-score du delta_ms actuel par rapport à l'historique de la vanne."""
        hist = list(self._history[idx])
        if len(hist) < 10:
            return None
        mean = np.mean(hist)
        std = np.std(hist)
        if std < 1e-6:
            return None
        return abs(current_delta - mean) / std

    def _estimate_cycles_remaining(self, slope: float, current_delta: float, preset_ms: int) -> Optional[int]:
        if slope <= self.MIN_SLOPE_FOR_PROJECTION:
            return None
        distance = preset_ms - current_delta
        if distance <= 0:
            return 0
        return int(distance / slope)

    def _cycles_to_minutes(self, cycles: int, cache) -> Optional[float]:
        speed = self._read_float(cache, "R00303")
        if speed is not None and speed > 0:
            cycles_per_minute = speed / 60.0
            if cycles_per_minute > 0:
                return cycles / cycles_per_minute
        # fallback valeur par défaut
        return cycles / self.DEFAULT_CYCLES_PER_MINUTE

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()
        best_alert: Optional[PredictionResult] = None
        severity_order = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        for idx, (start_tag, feedback_tag, preset_tag, alarm_tag, composant) in enumerate(self.DOSEURS):
            # 1. Alimenter l'historique des tags bruts
            self._feed_tags_history(cache, tag_history, idx)

            # 2. Lecture des tags avec gestion None
            start_tv = cache.get_with_metadata(start_tag)
            feedback_tv = cache.get_with_metadata(feedback_tag)
            if start_tv is None or feedback_tv is None:
                # si essentiel manquant, on ne peut pas détecter de front → on passe
                continue

            preset_ms = self._get_preset_ms(cache, preset_tag, idx)

            # --- Gestion du front montant start ---
            current_start = (start_tv.value != 0)
            last_start = self._last_start_state[idx]
            if current_start and not last_start:
                t_start = start_tv.timestamp
                self._pending[idx] = (t_start, preset_ms)
                self._logger.debug(f"Doseur {idx} start à {t_start}, preset={preset_ms}ms")
            self._last_start_state[idx] = current_start

            # --- Gestion du front montant feedback ---
            current_feedback = (feedback_tv.value != 0)
            last_feedback = self._last_feedback_state[idx]
            if current_feedback and not last_feedback and self._pending[idx] is not None:
                t_start, pending_preset = self._pending[idx]
                t_feedback = feedback_tv.timestamp
                delta_ms = (t_feedback - t_start).total_seconds() * 1000.0
                if delta_ms < 0:
                    delta_ms = 0
                # Stockage local pour régression et Z-score
                self._history[idx].append(delta_ms)
                self._timestamps[idx].append(t_feedback)
                # Stockage dans tag_history pour le modèle global
                self._store_delta_feature(tag_history, idx, delta_ms, t_feedback)
                self.vanne_d_feedback_latency_mean = float(np.mean(list(self._history[idx]))) if self._history[idx] else None
                self._logger.debug(f"Doseur {idx} delta_ms={delta_ms:.2f}ms (preset={pending_preset}ms)")
                self._pending[idx] = None

                alert = self._evaluate_delta(idx, delta_ms, pending_preset, cache, now, composant)
                if alert:
                    if best_alert is None or severity_order[alert.severite] > severity_order[best_alert.severite]:
                        best_alert = alert

            self._last_feedback_state[idx] = current_feedback

            # --- Timeout d'attente du feedback ---
            if self._pending[idx] is not None:
                t_start, pending_preset = self._pending[idx]
                elapsed_ms = (now - t_start).total_seconds() * 1000.0
                timeout_limit = pending_preset * self.FEEDBACK_TIMEOUT_FACTOR
                if elapsed_ms > timeout_limit:
                    msg = f"Absence feedback vanne après {elapsed_ms:.0f}ms (preset={pending_preset}ms)"
                    alert = self._build_result(
                        composant=composant,
                        severite="CRITICAL",
                        valeur_actuelle=elapsed_ms,
                        valeur_normale=float(pending_preset),
                        message=msg,
                        tendance=0.0,
                        temps_restant_min=None
                    )
                    if best_alert is None or severity_order[alert.severite] > severity_order[best_alert.severite]:
                        best_alert = alert
                    self._pending[idx] = None
                    self._logger.warning(f"Doseur {idx} timeout feedback après {elapsed_ms:.0f}ms")

        return best_alert

    def _evaluate_delta(self, idx: int, delta_ms: float, preset_ms: int,
                        cache, now: datetime, composant: str) -> Optional[PredictionResult]:
        ratio = delta_ms / preset_ms if preset_ms > 0 else 0
        message = f"Temps ouverture vanne: {delta_ms:.1f}ms / {preset_ms}ms ({ratio*100:.1f}%)"

        # Calcul Z-score
        zscore = self._compute_zscore(idx, delta_ms)
        zscore_msg = f" | Z-score={zscore:.2f}" if zscore is not None else ""

        # Déterminer sévérité de base
        base_severity = None
        if ratio >= self.THRESHOLD_CRITICAL:
            base_severity = "CRITICAL"
        elif ratio >= self.THRESHOLD_WARNING2:
            base_severity = "WARNING"
        elif ratio >= self.THRESHOLD_WARNING1:
            base_severity = "INFO"

        # Renforcement par Z-score
        final_severity = base_severity
        if zscore is not None and zscore > self.ZSCORE_THRESHOLD:
            if base_severity == "INFO":
                final_severity = "WARNING"
                message += f" {zscore_msg} → écart anormal"
            elif base_severity == "WARNING":
                final_severity = "CRITICAL"
                message += f" {zscore_msg} → écart critique"
            elif base_severity is None:
                final_severity = "INFO"
                message += f" {zscore_msg} → alerte précoce"

        if final_severity is None:
            return None

        # Projection de dérive (si assez d'historique)
        history = list(self._history[idx])
        slope = 0.0
        minutes_rem = None
        if len(history) >= 10:
            slope, _, r2 = self._linear_regression(history)
            self.vanne_d_feedback_latency_trend = slope
            if slope > self.MIN_SLOPE_FOR_PROJECTION:
                cycles_rem = self._estimate_cycles_remaining(slope, delta_ms, preset_ms)
                minutes_rem = self._cycles_to_minutes(cycles_rem, cache) if cycles_rem is not None else None
                if cycles_rem is not None and cycles_rem <= 100:
                    message += f" | Dérive: +{slope:.2f}ms/cycle, R²={r2:.2f}"
                    if cycles_rem <= 20 and final_severity != "CRITICAL":
                        final_severity = "CRITICAL"
                        message += f" → projection dans {cycles_rem} cycles (~{minutes_rem:.0f}min)"
                    elif cycles_rem <= 50 and final_severity == "INFO":
                        final_severity = "WARNING"
                        message += f" → dérive proche"

        return self._build_result(
            composant=composant,
            severite=final_severity,
            valeur_actuelle=delta_ms,
            valeur_normale=float(preset_ms),
            message=message,
            tendance=slope,
            temps_restant_min=minutes_rem
        )

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "Une vanne de dosage répond avec du retard. Risque de timeout imminent."
        
        # Remplacer {X} par les minutes
        if "{X}" in msg:
            minutes = result.meta.get("minutes", 0)
            msg = msg.replace("{X}", str(int(minutes)))
        
        # Remplacer {L} par la ligne
        if "{L}" in msg:
            ligne = result.meta.get("ligne", "?")
            msg = msg.replace("{L}", str(ligne))
        
        # Remplacer {D} par le doseur
        if "{D}" in msg:
            doseur = result.meta.get("doseur", "?")
            msg = msg.replace("{D}", str(doseur))
        
        # Remplacer {N} par la zone
        if "{N}" in msg:
            zone = result.meta.get("zone", "?")
            msg = msg.replace("{N}", str(zone))
        
        return msg