"""
app/prediction/scenarios/sterilisation/pompe_h2o2.py — CORRECTIONS

Corrections appliquées :
  #6  — détection des fronts montants (cmd/feedback) extraite en variables
        avant les règles métier, pour éviter les doubles comptages
        et la confusion avec la mise à jour de l'état
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional

from app.prediction.base_scenario import BaseScenario, PredictionResult


class PompeH2O2(BaseScenario):
    scenario_nom = "pompe_h2o2"
    module = "sterilisation"
    panne_cible = "Défaillance pompe H₂O₂"
    niveau = "Niv1"

    TAG_PUMP_CMD      = "Q00003"
    TAG_PUMP_FEEDBACK = "I00031"
    TAG_STERIL_ON     = "M01239"
    TAG_STERIL_RUN    = "M01246"
    TAG_DESINF_ON     = "M01121"
    TAG_RUN           = "M00175"
    TAG_ALARM         = "M00930"

    MAX_STARTUP_TIME_MS     = 800
    STARTUP_HISTORY_SIZE    = 20
    MICRO_CUTOFF_WINDOW_MIN = 60
    MICRO_CUTOFF_THRESHOLD  = 1
    RELAUNCH_HISTORY_SIZE   = 10
    RELAUNCH_INCREASE_RATIO = 0.5
    ALERT_COOLDOWN_MIN      = 30

    def __init__(self):
        super().__init__()
        self._last_cmd_state      = False
        self._last_feedback_state = False
        self._last_steril_active  = False
        self._start_cmd_time: Optional[datetime] = None
        self._startup_times: Deque[float] = deque(maxlen=self.STARTUP_HISTORY_SIZE)
        self._micro_cutoff_timestamps: Deque[datetime] = deque(maxlen=500)
        self._relaunch_count = 0
        self._relaunch_history: Deque[int] = deque(maxlen=self.RELAUNCH_HISTORY_SIZE)
        self._last_alert_time: Optional[datetime] = None
        self.delta_t_demarrage_pompe  = None
        self.freq_microcoupures_pompe = None

    def is_active(self, cache) -> bool:
        return True

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        return (datetime.now() - self._last_alert_time).total_seconds() / 60.0 >= self.ALERT_COOLDOWN_MIN

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        tags = [
            self.TAG_PUMP_CMD, self.TAG_PUMP_FEEDBACK,
            self.TAG_STERIL_ON, self.TAG_STERIL_RUN,
            self.TAG_DESINF_ON, self.TAG_RUN, self.TAG_ALARM,
        ]
        for tag in tags:
            self._feed_tag_history(cache, tag_history, tag)

        cmd      = self._read_bool(cache, self.TAG_PUMP_CMD)
        feedback = self._read_bool(cache, self.TAG_PUMP_FEEDBACK)
        steril_on  = self._read_bool(cache, self.TAG_STERIL_ON)
        steril_run = self._read_bool(cache, self.TAG_STERIL_RUN)
        desinf_on  = self._read_bool(cache, self.TAG_DESINF_ON)

        cycle_active = steril_on or steril_run or desinf_on

        # ✅ FIX #6 : calculer les fronts UNE SEULE FOIS avant toutes les règles
        cmd_rising      = cmd      and not self._last_cmd_state
        feedback_rising = feedback and not self._last_feedback_state
        # Front descendant de feedback quand cmd=1 (micro-coupure)
        feedback_falling_under_cmd = not feedback and self._last_feedback_state and cmd

        # --- Règle 1 : Temps de démarrage ---
        if cmd_rising:
            self._start_cmd_time = now

        if feedback_rising and self._start_cmd_time is not None:
            delta_ms = (now - self._start_cmd_time).total_seconds() * 1000.0
            self.delta_t_demarrage_pompe = delta_ms
            if delta_ms > 0:
                self._startup_times.append(delta_ms)
                if delta_ms > self.MAX_STARTUP_TIME_MS and self._can_emit_alert():
                    self._last_alert_time = now
                    # Mise à jour états avant return
                    self._last_cmd_state      = cmd
                    self._last_feedback_state = feedback
                    self._last_steril_active  = cycle_active
                    self._start_cmd_time = None
                    msg = f"Pompe H₂O₂ lente au démarrage: {delta_ms:.0f}ms (seuil {self.MAX_STARTUP_TIME_MS}ms) → usure probable"
                    return self._build_result("WARNING", msg, delta_ms)
            self._start_cmd_time = None

        # --- Règle 2 : Micro-coupures ---
        if feedback_falling_under_cmd:
            self._micro_cutoff_timestamps.append(now)

        cutoff_micro = now - timedelta(minutes=self.MICRO_CUTOFF_WINDOW_MIN)
        while self._micro_cutoff_timestamps and self._micro_cutoff_timestamps[0] < cutoff_micro:
            self._micro_cutoff_timestamps.popleft()
        micro_count = len(self._micro_cutoff_timestamps)
        self.freq_microcoupures_pompe = float(micro_count)

        if micro_count > self.MICRO_CUTOFF_THRESHOLD and self._can_emit_alert():
            self._last_alert_time = now
            self._last_cmd_state      = cmd
            self._last_feedback_state = feedback
            self._last_steril_active  = cycle_active
            msg = f"Pompe H₂O₂ instable : {micro_count} micro-coupures en {self.MICRO_CUTOFF_WINDOW_MIN} min"
            return self._build_result("WARNING", msg, micro_count)

        # --- Règle 3 : Fréquence de relance par cycle ---
        if cycle_active and cmd_rising:
            self._relaunch_count += 1

        if not cycle_active and self._last_steril_active and self._relaunch_count > 0:
            self._relaunch_history.append(self._relaunch_count)
            if len(self._relaunch_history) >= 2:
                prev_cycles = list(self._relaunch_history)[:-1]
                avg_prev = sum(prev_cycles) / len(prev_cycles) if prev_cycles else 0
                current = self._relaunch_count
                if avg_prev > 0 and (current - avg_prev) / avg_prev > self.RELAUNCH_INCREASE_RATIO:
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        self._last_cmd_state      = cmd
                        self._last_feedback_state = feedback
                        self._last_steril_active  = cycle_active
                        self._relaunch_count = 0
                        msg = (
                            f"Pompe H₂O₂ : {current} relances ce cycle (moyenne {avg_prev:.1f}) "
                            f"+{(current - avg_prev) / avg_prev * 100:.0f}% → vérifier clapets/filtre"
                        )
                        return self._build_result("WARNING", msg, current)
            self._relaunch_count = 0

        # ✅ Mise à jour des états en fin de compute (une seule fois)
        self._last_cmd_state      = cmd
        self._last_feedback_state = feedback
        self._last_steril_active  = cycle_active

        alarm = self._read_bool(cache, self.TAG_ALARM)
        if alarm:
            self._logger.warning("Pompe H₂O₂: alarme M00930 active (arrêt machine)")

        return None

    def _build_result(self, severity: str, message: str, value: float) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Pompe H₂O₂",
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
        return "La pompe de stérilisation ne répond pas correctement à la commande."