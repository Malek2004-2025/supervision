"""
app/prediction/scenarios/sterilisation/pression_h2o2.py — CORRECTIONS

Corrections appliquées :
  #3  — self._last_alert_time initialisé dans __init__
  #12 — l1_toggles / l2_toggles calculés avec len() au lieu de sum()
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, Optional, Tuple

from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class PressionH2O2(BaseScenario):
    scenario_nom = "pression_h2o2"
    module = "sterilisation"
    panne_cible = "Dérive pression H₂O₂"
    niveau = "Niv1"

    TAG_PRESS_MIN_L1 = "I00033"
    TAG_PRESS_MAX_L1 = "I00034"
    TAG_PRESS_MIN_L2 = "I00071"
    TAG_PRESS_MAX_L2 = "I00072"
    TAG_ALARM_MIN_L1 = "M00912"
    TAG_ALARM_MAX_L1 = "M00913"
    TAG_ALARM_MIN_L2 = "M00914"
    TAG_ALARM_MAX_L2 = "M00915"
    TAG_RUN = "M00175"

    SAMPLE_INTERVAL_MS = 100
    WINDOW_HOURS = 1
    TOGGLE_THRESHOLD = 120
    PERSIST_SEC = 2.0
    ALERT_COOLDOWN_MIN = 30

    def __init__(self):
        super().__init__()
        self._last_sample_time: Optional[datetime] = None
        # ✅ FIX #3 : attribut manquant
        self._last_alert_time: Optional[datetime] = None
        self._pressure_metric_history: Dict[str, Deque[Tuple[datetime, float]]] = {}

        self._sensors = [
            ("L1_min", self.TAG_PRESS_MIN_L1, self.TAG_ALARM_MIN_L1),
            ("L1_max", self.TAG_PRESS_MAX_L1, self.TAG_ALARM_MAX_L1),
            ("L2_min", self.TAG_PRESS_MIN_L2, self.TAG_ALARM_MIN_L2),
            ("L2_max", self.TAG_PRESS_MAX_L2, self.TAG_ALARM_MAX_L2),
        ]

        self._toggle_timestamps: Dict[str, Deque[datetime]] = {}
        self._last_state: Dict[str, bool] = {}
        self._persist_start: Dict[str, Optional[datetime]] = {}
        self._cycle_accum: Dict[str, float] = {}
        self._last_run_state = False

        self.freq_bascul_h2o2_L1 = None
        self.freq_bascul_h2o2_L2 = None
        self.duree_cumulee_h2o2 = None
        self.desequilibre_h2o2_L1_L2 = None

        for name, _, _ in self._sensors:
            self._toggle_timestamps[name] = deque(maxlen=5000)
            self._last_state[name] = False
            self._persist_start[name] = None
            self._cycle_accum[name] = 0.0
            self._pressure_metric_history[name] = deque(maxlen=200)

    def is_active(self, cache) -> bool:
        return True

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        if self._last_sample_time is not None:
            delta_ms = (now - self._last_sample_time).total_seconds() * 1000
            if delta_ms < self.SAMPLE_INTERVAL_MS:
                return None
        self._last_sample_time = now

        all_tags = set()
        for _, in_tag, al_tag in self._sensors:
            all_tags.add(in_tag)
            all_tags.add(al_tag)
        all_tags.add(self.TAG_RUN)
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        run = self._read_bool(cache, self.TAG_RUN)
        if not run and self._last_run_state:
            pass  # fin de cycle
        self._last_run_state = run

        best_alert = None
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        for name, in_tag, al_tag in self._sensors:
            value = self._read_bool(cache, in_tag)
            if value is None:
                continue

            if value and not self._last_state[name]:
                self._toggle_timestamps[name].append(now)
            self._last_state[name] = value

            cutoff = now - timedelta(hours=self.WINDOW_HOURS)
            while self._toggle_timestamps[name] and self._toggle_timestamps[name][0] < cutoff:
                self._toggle_timestamps[name].popleft()
            freq = len(self._toggle_timestamps[name])

            if value:
                if self._persist_start[name] is None:
                    self._persist_start[name] = now
                else:
                    persist_dur = (now - self._persist_start[name]).total_seconds()
                    if persist_dur >= self.PERSIST_SEC:
                        if self._can_emit_alert():
                            self._last_alert_time = now
                            msg = f"Pression H₂O₂ {name} anormale depuis {persist_dur:.1f}s (avant arrêt machine)"
                            return self._build_result("WARNING", msg, persist_dur)
            else:
                self._persist_start[name] = None

            if freq >= self.TOGGLE_THRESHOLD:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Instabilité pression H₂O₂ {name} : {freq} basculements/heure"
                    return self._build_result("WARNING", msg, freq)

            alarm = self._read_bool(cache, al_tag)
            if alarm is not None and run:
                if alarm:
                    self._cycle_accum[name] += self.SAMPLE_INTERVAL_MS / 1000.0
                if self._cycle_accum[name] > 10.0:
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        msg = f"Dérive progressive pression H₂O₂ {name} : {self._cycle_accum[name]:.1f}s hors plage ce cycle"
                        return self._build_result("WARNING", msg, self._cycle_accum[name])

        # ✅ FIX #12 : utiliser len() au lieu de sum() sur des deques de datetime
        l1_toggles = len(self._toggle_timestamps["L1_min"]) + len(self._toggle_timestamps["L1_max"])
        l2_toggles = len(self._toggle_timestamps["L2_min"]) + len(self._toggle_timestamps["L2_max"])
        l1_accum = self._cycle_accum.get("L1_min", 0.0) + self._cycle_accum.get("L1_max", 0.0)
        l2_accum = self._cycle_accum.get("L2_min", 0.0) + self._cycle_accum.get("L2_max", 0.0)

        self.freq_bascul_h2o2_L1 = float(l1_toggles)
        self.freq_bascul_h2o2_L2 = float(l2_toggles)
        self.duree_cumulee_h2o2 = l1_accum + l2_accum
        if l2_toggles > 0:
            self.desequilibre_h2o2_L1_L2 = l1_toggles / l2_toggles
        elif l1_toggles > 0:
            self.desequilibre_h2o2_L1_L2 = 0.0
        else:
            self.desequilibre_h2o2_L1_L2 = 1.0

        if l1_toggles > l2_toggles * 2 and l1_toggles > 50:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = f"Déséquilibre L1/L2 : L1 instable ({l1_toggles} basculements/h) vs L2 stable ({l2_toggles}) → vérifier circuit L1"
                return self._build_result("WARNING", msg, l1_toggles)
        if l2_toggles > l1_toggles * 2 and l2_toggles > 50:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = f"Déséquilibre L1/L2 : L2 instable ({l2_toggles} basculements/h) vs L1 stable ({l1_toggles}) → vérifier circuit L2"
                return self._build_result("WARNING", msg, l2_toggles)
        if l1_accum > 5.0 and l2_accum > 5.0:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = f"Problème commun alimentation H₂O₂ : L1={l1_accum:.1f}s, L2={l2_accum:.1f}s hors plage"
                return self._build_result("WARNING", msg, l1_accum + l2_accum)

        return None

    def _build_result(self, severity: str, message: str, value: float) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Circuit H₂O₂",
            niveau=self.niveau,
            severite=severity,
            valeur_actuelle=value,
            valeur_normale=0.0,
            tendance=0.0,
            temps_restant_min=None,
            message=message[:500],
            timestamp=datetime.now(),
        )

    def build_message_simple(self, result: PredictionResult) -> str:
        return "La pression du circuit H₂O₂ dérive. Risque de mauvaise stérilisation."