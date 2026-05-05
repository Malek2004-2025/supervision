"""
app/prediction/scenarios/sterilisation/pompe_h2o2.py

Scénario Niv1 (arrêt complet) : Détection de dégradation de la pompe H₂O₂
par analyse du temps de démarrage, micro-coupures et fréquence de relance.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, Optional

from app.prediction.base_scenario import BaseScenario, PredictionResult


class PompeH2O2(BaseScenario):
    scenario_nom = "pompe_h2o2"
    module = "sterilisation"
    panne_cible = "Défaillance pompe H₂O₂"
    niveau = "Niv1"

    # Tags PLC
    TAG_PUMP_CMD = "Q00003"       # Commande pompe (1 = démarrer)
    TAG_PUMP_FEEDBACK = "I00031"  # Feedback pompe en marche
    TAG_STERIL_ON = "M01239"      # Stérilisation activée
    TAG_STERIL_RUN = "M01246"     # Stérilisation en cours
    TAG_DESINF_ON = "M01121"      # Désinfection activée
    TAG_RUN = "M00175"            # Machine en production (optionnel)
    TAG_ALARM = "M00930"          # Alarme pompe non en marche (optionnel)

    # Paramètres
    MAX_STARTUP_TIME_MS = 800     # 80% du timeout PLC (1000 ms) → alerte
    STARTUP_HISTORY_SIZE = 20     # Garder les 20 derniers démarrages
    MICRO_CUTOFF_WINDOW_MIN = 60  # Fenêtre 1 heure pour micro-coupures
    MICRO_CUTOFF_THRESHOLD = 1    # >1 micro-coupure/heure → alerte
    RELAUNCH_HISTORY_SIZE = 10    # Cycles précédents pour comparaison
    RELAUNCH_INCREASE_RATIO = 0.5 # Augmentation >50% → alerte
    PERSIST_DURATION_SEC = 2      # Seuil persistance (non utilisé directement)

    # Anti-spam global
    ALERT_COOLDOWN_MIN = 30

    def __init__(self):
        super().__init__()
        # Dernier état pour détection de front
        self._last_cmd_state = False
        self._last_feedback_state = False
        self._last_steril_active = False

        # Pour mesurer le temps de démarrage (front montant cmd → front montant feedback)
        self._start_cmd_time: Optional[datetime] = None
        # Historique des temps de démarrage (en ms)
        self._startup_times: Deque[float] = deque(maxlen=self.STARTUP_HISTORY_SIZE)

        # Comptage des micro-coupures (fronts descendants de feedback quand cmd=1)
        self._micro_cutoff_timestamps: Deque[datetime] = deque(maxlen=500)

        # Comptage des relances par cycle de stérilisation/désinfection
        self._relaunch_count = 0
        self._relaunch_history: Deque[int] = deque(maxlen=self.RELAUNCH_HISTORY_SIZE)

        # Dernière alerte
        self._last_alert_time: Optional[datetime] = None
        self.h2o2_pump_cmd_feedback_delta = None
        self.h2o2_alarm_active = None

    def is_active(self, cache) -> bool:
        """Toujours actif (surveillance continue)."""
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

        # Alimenter l'historique global
        tags = [self.TAG_PUMP_CMD, self.TAG_PUMP_FEEDBACK,
                self.TAG_STERIL_ON, self.TAG_STERIL_RUN,
                self.TAG_DESINF_ON, self.TAG_RUN, self.TAG_ALARM]
        for tag in tags:
            self._feed_tag_history(cache, tag_history, tag)

        # Lire les valeurs
        cmd = self._read_bool(cache, self.TAG_PUMP_CMD)
        feedback = self._read_bool(cache, self.TAG_PUMP_FEEDBACK)
        steril_on = self._read_bool(cache, self.TAG_STERIL_ON)
        steril_run = self._read_bool(cache, self.TAG_STERIL_RUN)
        desinf_on = self._read_bool(cache, self.TAG_DESINF_ON)
        self.h2o2_alarm_active = 1.0 if self._read_bool(cache, self.TAG_ALARM) else 0.0

        # Définir si le cycle de stérilisation/désinfection est actif
        cycle_active = (steril_on or steril_run or desinf_on)

        # --- Règle 1 : Temps de démarrage ---
        # Front montant de cmd
        if cmd and not self._last_cmd_state:
            self._start_cmd_time = now
        # Front montant de feedback (après commande)
        if feedback and not self._last_feedback_state and self._start_cmd_time is not None:
            delta_ms = (now - self._start_cmd_time).total_seconds() * 1000.0
            self.h2o2_pump_cmd_feedback_delta = delta_ms
            if delta_ms > 0:
                self._startup_times.append(delta_ms)
                self._logger.debug(f"Démarrage pompe: {delta_ms:.1f}ms")
                # Alerte si temps > MAX_STARTUP_TIME_MS
                if delta_ms > self.MAX_STARTUP_TIME_MS and self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Pompe H₂O₂ lente au démarrage: {delta_ms:.0f}ms (seuil {self.MAX_STARTUP_TIME_MS}ms) → usure probable"
                    return self._build_result("WARNING", msg, delta_ms)
            self._start_cmd_time = None

        # Mémoriser les états
        self._last_cmd_state = cmd
        self._last_feedback_state = feedback

        # --- Règle 2 : Micro-coupures (front descendant de feedback quand cmd=1) ---
        # Détection front descendant
        if not feedback and self._last_feedback_state and cmd:
            self._micro_cutoff_timestamps.append(now)
            self._logger.debug(f"Micro-coupure pompe à {now}")
        # Nettoyer historique > fenêtre 1h
        cutoff_micro = now - timedelta(minutes=self.MICRO_CUTOFF_WINDOW_MIN)
        while self._micro_cutoff_timestamps and self._micro_cutoff_timestamps[0] < cutoff_micro:
            self._micro_cutoff_timestamps.popleft()
        micro_count = len(self._micro_cutoff_timestamps)
        if micro_count > self.MICRO_CUTOFF_THRESHOLD and self._can_emit_alert():
            self._last_alert_time = now
            msg = f"Pompe H₂O₂ instable : {micro_count} micro-coupures en {self.MICRO_CUTOFF_WINDOW_MIN} min"
            return self._build_result("WARNING", msg, micro_count)

        # --- Règle 3 : Fréquence de relance par cycle stérilisation/désinfection ---
        # On compte les fronts montants de cmd pendant que cycle est actif
        if cycle_active:
            if cmd and not self._last_cmd_state:
                self._relaunch_count += 1
        else:
            # Fin de cycle: on enregistre le nombre de relances du cycle
            if self._last_steril_active and not cycle_active and self._relaunch_count > 0:
                self._relaunch_history.append(self._relaunch_count)
                # Comparer avec la moyenne des précédents
                if len(self._relaunch_history) >= 2:
                    prev_cycles = list(self._relaunch_history)[:-1]
                    avg_prev = sum(prev_cycles) / len(prev_cycles) if prev_cycles else 0
                    current = self._relaunch_count
                    if avg_prev > 0 and (current - avg_prev) / avg_prev > self.RELAUNCH_INCREASE_RATIO:
                        if self._can_emit_alert():
                            self._last_alert_time = now
                            msg = (f"Pompe H₂O₂ : {current} relances ce cycle (moyenne {avg_prev:.1f}) "
                                   f"+{(current-avg_prev)/avg_prev*100:.0f}% → vérifier clapets/filtre")
                            return self._build_result("WARNING", msg, current)
                self._relaunch_count = 0
        self._last_steril_active = cycle_active

        # Optionnel: surveiller M00930 (déjà trop tard, mais on peut journaliser)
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

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "La pompe de stérilisation ne répond pas correctement à la commande."
        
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