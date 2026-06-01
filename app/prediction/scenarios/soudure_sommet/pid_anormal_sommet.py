"""
app/prediction/scenarios/soudure_sommet/pid_anormal_sommet.py

Scénario Niv3 : Comportement PID anormal – chaufferettes sommet (Top1, Top2).
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class PidAnormalSommet(BaseScenario):
    scenario_nom = "pid_anormal_sommet"
    module = "soudure_sommet"
    panne_cible = "PID anormal sommet"
    niveau = "Niv3"

    ZONES = [
        ("Top1", "R00308", "R00360", "R00364"),
        ("Top2", "R00309", "R00361", "R00365"),
    ]

    TAG_RUN = "M00175"
    TAG_PREHEAT = "M00200"

    LEARNING_WINDOW_HOURS = 24
    MIN_LEARNING_SAMPLES = 100
    CONFIRMATION_WINDOW_MIN = 20
    SAMPLE_INTERVAL_SEC = 30

    ZSCORE_WARNING = 3.0
    ZSCORE_CRITICAL = 5.0
    ALERT_COOLDOWN_MIN = 30

    def __init__(self):
        super().__init__()
        self._pid_history: Dict[str, Deque[Tuple[datetime, float]]] = {}
        self._zscore_window: Dict[str, Deque[float]] = {}
        self._last_alert: Dict[str, Optional[datetime]] = {}
        self._learned_mean: Dict[str, float] = {}
        self._learned_std: Dict[str, float] = {}
        self._learning_done: Dict[str, bool] = {}
        self._last_sample_time: Optional[datetime] = None
        self.sommet_top1_pid_avg_15pts = None
        self.sommet_top2_pid_avg_15pts = None
        self.sommet_top1_zscore = None
        self.sommet_top2_zscore = None
        self.sommet_pid_top1_std_30min = None
        self.sommet_pid_top2_std_30min = None
        self.sommet_temp_minus_setpoint_top1 = None
        self.sommet_temp_minus_setpoint_top2 = None
        # Features ML agrégées
        self.max_zscore_pid_sommet = None
        self.baseline_pid_sommet = None

        for zone, _, _, _ in self.ZONES:
            self._pid_history[zone] = deque(maxlen=5000)
            self._zscore_window[zone] = deque(maxlen=60)
            self._last_alert[zone] = None
            self._learned_mean[zone] = 0.0
            self._learned_std[zone] = 0.0
            self._learning_done[zone] = False

    def is_active(self, cache) -> bool:
        run = self._read_bool(cache, self.TAG_RUN)
        preheat = self._read_bool(cache, self.TAG_PREHEAT)
        return run and not preheat

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self, zone: str) -> bool:
        last = self._last_alert.get(zone)
        if last is None:
            return True
        elapsed = (datetime.now() - last).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _update_alert_time(self, zone: str) -> None:
        self._last_alert[zone] = datetime.now()

    def _is_temp_ok(self, temp: float, setpoint: float, margin: float = 8.0) -> bool:
        return abs(temp - setpoint) <= margin

    def _compute_trend(self, zone: str) -> Optional[float]:
        now = datetime.now()
        cutoff = now - timedelta(hours=4)
        relevant = [(ts, val) for ts, val in self._pid_history[zone] if ts >= cutoff]
        if len(relevant) < 10:
            return None
        x = [(ts - relevant[0][0]).total_seconds() / 3600.0 for ts, _ in relevant]
        y = [val for _, val in relevant]
        try:
            slope, _, _, _, _ = stats.linregress(x, y)
            return slope
        except:
            return None

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()
        if self._last_sample_time is not None and (now - self._last_sample_time).total_seconds() < self.SAMPLE_INTERVAL_SEC:
            return None
        self._last_sample_time = now

        all_tags = set([self.TAG_RUN, self.TAG_PREHEAT])
        for _, pid_tag, temp_tag, set_tag in self.ZONES:
            all_tags.add(pid_tag)
            all_tags.add(temp_tag)
            all_tags.add(set_tag)
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        best_alert = None
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        for zone, pid_tag, temp_tag, set_tag in self.ZONES:
            pid = self._read_float(cache, pid_tag)
            temp = self._read_float(cache, temp_tag)
            setpoint = self._read_float(cache, set_tag)
            if any(v is None for v in [pid, temp, setpoint]):
                continue

            temp_minus_setpoint = temp - setpoint
            if zone == "Top1":
                self.sommet_temp_minus_setpoint_top1 = temp_minus_setpoint
            elif zone == "Top2":
                self.sommet_temp_minus_setpoint_top2 = temp_minus_setpoint

            recent_pid_values = [val for ts, val in self._pid_history[zone] if ts >= now - timedelta(minutes=30)]
            pid_avg_15pts = np.mean(recent_pid_values[-15:]) if recent_pid_values else None
            pid_std_30min = np.std(recent_pid_values) if recent_pid_values else None
            if zone == "Top1":
                self.sommet_top1_pid_avg_15pts = pid_avg_15pts
                self.sommet_pid_top1_std_30min = pid_std_30min
            elif zone == "Top2":
                self.sommet_top2_pid_avg_15pts = pid_avg_15pts
                self.sommet_pid_top2_std_30min = pid_std_30min

            self._pid_history[zone].append((now, pid))

            if not self._is_temp_ok(temp, setpoint):
                continue

            if not self._learning_done[zone]:
                cutoff = now - timedelta(hours=self.LEARNING_WINDOW_HOURS)
                recent = [val for ts, val in self._pid_history[zone] if ts >= cutoff]
                if len(recent) >= self.MIN_LEARNING_SAMPLES:
                    self._learned_mean[zone] = np.mean(recent)
                    self._learned_std[zone] = np.std(recent)
                    self._learning_done[zone] = True
                    self._logger.info(f"Zone {zone} apprise: mean={self._learned_mean[zone]:.1f}, std={self._learned_std[zone]:.1f}")
                else:
                    continue

            if self._learned_std[zone] < 0.1:
                continue
            zscore = (pid - self._learned_mean[zone]) / self._learned_std[zone]
            self._zscore_window[zone].append(zscore)
            if zone == "Top1":
                self.sommet_top1_zscore = zscore
            elif zone == "Top2":
                self.sommet_top2_zscore = zscore

            # Agrégation ML : max zscore et baseline (moyenne apprise maximale = zone la plus active)
            if self.max_zscore_pid_sommet is None or zscore > self.max_zscore_pid_sommet:
                self.max_zscore_pid_sommet = zscore
            if self._learning_done[zone]:
                if self.baseline_pid_sommet is None or self._learned_mean[zone] > self.baseline_pid_sommet:
                    self.baseline_pid_sommet = self._learned_mean[zone]

            if len(self._zscore_window[zone]) < 5:
                continue
            zscore_avg = np.mean(list(self._zscore_window[zone])[-self.CONFIRMATION_WINDOW_MIN:])

            severity = None
            if zscore_avg >= self.ZSCORE_CRITICAL:
                severity = "CRITICAL"
            elif zscore_avg >= self.ZSCORE_WARNING:
                severity = "WARNING"
            else:
                continue

            if not self._can_emit_alert(zone):
                continue
            self._update_alert_time(zone)

            trend = self._compute_trend(zone)
            trend_msg = f" | tendance {trend:+.2f}%/h" if trend is not None else ""

            message = (f"⚠️ PID {zone} anormal : valeur={pid:.1f}% (moyenne apprise {self._learned_mean[zone]:.1f}±{self._learned_std[zone]:.1f}) | "
                       f"Régulateur instable{trend_msg}")

            result = PredictionResult(
                scenario_nom=self.scenario_nom,
                module=self.module,
                panne_cible=self.panne_cible,
                composant=zone,
                niveau=self.niveau,
                severite=severity,
                valeur_actuelle=pid,
                valeur_normale=self._learned_mean[zone],
                tendance=trend if trend else 0.0,
                temps_restant_min=None,
                message=message[:500],
                timestamp=now
            )

            if best_alert is None or severity_rank[severity] > severity_rank[best_alert.severite]:
                best_alert = result

        return best_alert

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "Le régulateur de chauffe sommet est instable. La soudure peut devenir irrégulière."
        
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