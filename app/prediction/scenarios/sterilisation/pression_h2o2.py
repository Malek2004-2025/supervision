"""
app/prediction/scenarios/sterilisation/pression_h2o2.py

Scénario Niv1 (arrêt complet) : Détection d'instabilité et de dérive progressive
de la pression H₂O₂ par analyse des capteurs TOR.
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

    # Tags PLC – entrées directes (sans temporisation)
    TAG_PRESS_MIN_L1 = "I00033"   # 1 = pression trop basse
    TAG_PRESS_MAX_L1 = "I00034"   # 1 = pression trop haute
    TAG_PRESS_MIN_L2 = "I00071"
    TAG_PRESS_MAX_L2 = "I00072"

    # Tags alarmes après temporisation (pour durée hors plage)
    TAG_ALARM_MIN_L1 = "M00912"
    TAG_ALARM_MAX_L1 = "M00913"
    TAG_ALARM_MIN_L2 = "M00914"
    TAG_ALARM_MAX_L2 = "M00915"

    TAG_RUN = "M00175"            # Machine en production

    # Paramètres
    SAMPLE_INTERVAL_MS = 100      # Lecture à 10 Hz (100 ms)
    WINDOW_HOURS = 1              # Fenêtre glissante pour fréquence (heures)
    TOGGLE_THRESHOLD = 120        # >120 basculements/heure → alerte
    PERSIST_SEC = 2.0             # Durée >2s consécutive → alerte préventive
    ALERT_COOLDOWN_MIN = 30       # Anti-spam

    def __init__(self):
        super().__init__()
        # Dernier timestamp d'exécution pour respecter intervalle
        self._last_sample_time: Optional[datetime] = None
        self._pressure_metric_history: Dict[str, Deque[Tuple[datetime, float]]] = {}

        # Pour chaque capteur : (nom, tag_input, tag_alarm)
        self._sensors = [
            ("L1_min", self.TAG_PRESS_MIN_L1, self.TAG_ALARM_MIN_L1),
            ("L1_max", self.TAG_PRESS_MAX_L1, self.TAG_ALARM_MAX_L1),
            ("L2_min", self.TAG_PRESS_MIN_L2, self.TAG_ALARM_MIN_L2),
            ("L2_max", self.TAG_PRESS_MAX_L2, self.TAG_ALARM_MAX_L2),
        ]

        # Historique des timestamps de fronts montants (0→1) pour chaque capteur
        self._toggle_timestamps: Dict[str, Deque[datetime]] = {}
        # Dernier état logique pour détection front
        self._last_state: Dict[str, bool] = {}
        # Timestamp de début de persistance (pour alerte >2s)
        self._persist_start: Dict[str, Optional[datetime]] = {}
        # Durée cumulée hors plage par cycle (pour alarmes temporisées)
        # On stocke la durée en secondes depuis le début du cycle
        self._cycle_accum: Dict[str, float] = {}
        # Dernière valeur de M00175 pour détection front de cycle
        self._last_run_state = False
        self.h2o2_pression_slope = None
        self.h2o2_pression_zscore = None

        for name, _, _ in self._sensors:
            self._toggle_timestamps[name] = deque(maxlen=5000)
            self._last_state[name] = False
            self._persist_start[name] = None
            self._cycle_accum[name] = 0.0
            self._pressure_metric_history[name] = deque(maxlen=200)

    def is_active(self, cache) -> bool:
        """Toujours actif (surveillance continue même hors production)."""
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

        # Respect de l'intervalle d'échantillonnage (10 Hz)
        if self._last_sample_time is not None:
            delta_ms = (now - self._last_sample_time).total_seconds() * 1000
            if delta_ms < self.SAMPLE_INTERVAL_MS:
                return None
        self._last_sample_time = now

        # Alimenter l'historique global des tags
        all_tags = set()
        for _, in_tag, al_tag in self._sensors:
            all_tags.add(in_tag)
            all_tags.add(al_tag)
        all_tags.add(self.TAG_RUN)
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        # Gestion des cycles de production (M00175)
        run = self._read_bool(cache, self.TAG_RUN)
        # Front descendant de run : fin de cycle, on pourrait enregistrer la durée cumulée
        if not run and self._last_run_state:
            # Fin de cycle : on pourrait logger les accumulations (optionnel)
            pass
        self._last_run_state = run

        best_alert = None
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        for name, in_tag, al_tag in self._sensors:
            # Lecture de l'entrée directe (non temporisée)
            value = self._read_bool(cache, in_tag)
            if value is None:
                continue

            # --- Règle 1 : Comptage des fronts montants (0→1) ---
            if value and not self._last_state[name]:
                self._toggle_timestamps[name].append(now)
            self._last_state[name] = value

            # Nettoyage historique > fenêtre
            cutoff = now - timedelta(hours=self.WINDOW_HOURS)
            while self._toggle_timestamps[name] and self._toggle_timestamps[name][0] < cutoff:
                self._toggle_timestamps[name].popleft()
            freq = len(self._toggle_timestamps[name])  # basculements par fenêtre

            # --- Règle 3 : Persistance > 2s (entrée active sans arrêt machine) ---
            if value:
                if self._persist_start[name] is None:
                    self._persist_start[name] = now
                else:
                    persist_dur = (now - self._persist_start[name]).total_seconds()
                    if persist_dur >= self.PERSIST_SEC:
                        # Alerte préventive (avant déclenchement alarme machine)
                        if self._can_emit_alert():
                            self._last_alert_time = now
                            msg = f"Pression H₂O₂ {name} anormale depuis {persist_dur:.1f}s (avant arrêt machine)"
                            return self._build_result("WARNING", msg, persist_dur)
            else:
                self._persist_start[name] = None

            # --- Règle 1 : seuil de fréquence ---
            if freq >= self.TOGGLE_THRESHOLD:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Instabilité pression H₂O₂ {name} : {freq} basculements/heure"
                    return self._build_result("WARNING", msg, freq)

            # --- Règle 2 : Durée cumulée hors plage (après temporisation) ---
            alarm = self._read_bool(cache, al_tag)
            if alarm is not None and run:
                # Accumuler pendant production
                # On ajoute environ SAMPLE_INTERVAL_MS/1000 secondes à chaque échantillon actif
                if alarm:
                    self._cycle_accum[name] += self.SAMPLE_INTERVAL_MS / 1000.0
                # On peut stocker un historique des accumulations par cycle si besoin
                # Pour simplifier, on ne déclenche pas d'alerte directe ici, on utilise une tendance.
                # On peut ajouter une alerte si accumulation dépasse un seuil (ex: 10s/cycle)
                if self._cycle_accum[name] > 10.0:
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        msg = f"Dérive progressive pression H₂O₂ {name} : {self._cycle_accum[name]:.1f}s hors plage ce cycle"
                        return self._build_result("WARNING", msg, self._cycle_accum[name])

        # --- Règle 4 : Déséquilibre L1 vs L2 ---
        # On compare les fréquences des capteurs min et max pour chaque ligne
        l1_toggles = sum(self._toggle_timestamps[f"L1_{t}"] for t in ["min", "max"])
        l2_toggles = sum(self._toggle_timestamps[f"L2_{t}"] for t in ["min", "max"])
        # On vérifie aussi les durées hors plage cumulées
        l1_accum = self._cycle_accum.get("L1_min", 0.0) + self._cycle_accum.get("L1_max", 0.0)
        l2_accum = self._cycle_accum.get("L2_min", 0.0) + self._cycle_accum.get("L2_max", 0.0)
        aggregate_metric = float(l1_toggles + l2_toggles + l1_accum + l2_accum)
        metric_history = self._pressure_metric_history.setdefault("L1_min", deque(maxlen=200))
        metric_history.append((now, aggregate_metric))
        if len(metric_history) >= 3:
            x = [(ts - metric_history[0][0]).total_seconds() / 3600.0 for ts, _ in metric_history]
            y = [val for _, val in metric_history]
            try:
                slope, _, _, _, _ = stats.linregress(x, y)
                self.h2o2_pression_slope = slope
            except Exception:
                self.h2o2_pression_slope = None
        if len(metric_history) >= 10:
            values = [val for _, val in metric_history]
            mean = sum(values) / len(values)
            variance = sum((val - mean) ** 2 for val in values) / len(values)
            std = variance ** 0.5
            self.h2o2_pression_zscore = ((aggregate_metric - mean) / std) if std > 1e-6 else None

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

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "La pression du circuit H₂O₂ dérive. Risque de mauvaise stérilisation."
        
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