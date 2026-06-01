"""
app/prediction/scenarios/sterilisation/vide_ddf.py — CORRECTIONS

Corrections appliquées :
  #4  — self._cycle_accum initialisé dans __init__
  #5  — boucle sur _sensors utilise self._last_state[name] (dict) 
        au lieu des copies locales du tuple (qui ne se mettent jamais à jour)
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, Optional

from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class VideDdf(BaseScenario):
    scenario_nom = "vide_ddf"
    module = "sterilisation"
    panne_cible = "Défaut vide DDF"
    niveau = "Niv1"

    TAG_VAC_SLEEVE_L1 = "I00024"
    TAG_VAC_SLEEVE_L2 = "I00025"
    TAG_VAC_MEMBRANE  = "I00026"
    TAG_DDF_ACTIVE    = "M00165"
    TAG_CIP_ENABLE    = "M00554"
    TAG_CIP_CLEANING  = "M01504"
    TAG_CIP_LOW_FLOW1 = "M01510"
    TAG_CIP_LOW_FLOW2 = "M01511"
    TAG_ALARM_GROUP   = "M00863"
    TAG_MACHINE_STOP  = "M02120"

    SAMPLE_INTERVAL_MS    = 100
    WINDOW_HOURS          = 1
    TOGGLE_THRESHOLD      = 5
    PERSIST_THRESHOLD_MS  = 400
    ALERT_COOLDOWN_MIN    = 30

    def __init__(self):
        super().__init__()
        self._last_sample_time: Optional[datetime] = None
        self._last_alert_time: Optional[datetime] = None

        self.freq_bascul_vide_L1       = None
        self.freq_bascul_vide_L2       = None
        self.freq_bascul_membranes_ddf = None

        # ✅ FIX #4 : _cycle_accum initialisé
        self._cycle_accum: Dict[str, float] = {
            "Membrane":   0.0,
            "Manchon_L1": 0.0,
            "Manchon_L2": 0.0,
        }

        # Catalogue des capteurs (nom, tag)
        self._sensor_tags = [
            ("Membrane",   self.TAG_VAC_MEMBRANE),
            ("Manchon_L1", self.TAG_VAC_SLEEVE_L1),
            ("Manchon_L2", self.TAG_VAC_SLEEVE_L2),
        ]

        # ✅ FIX #5 : dictionnaires d'état (plus de tuple immutable)
        self._last_state:         Dict[str, bool]            = {}
        self._fail_start_time:    Dict[str, Optional[datetime]] = {}
        self._toggle_timestamps:  Dict[str, Deque[datetime]] = {}

        for name, _ in self._sensor_tags:
            self._last_state[name]        = False
            self._fail_start_time[name]   = None
            self._toggle_timestamps[name] = deque(maxlen=5000)

        self._last_ddf_active = False
        self._ddf_metric_history: Deque = deque(maxlen=200)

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
            if (now - self._last_sample_time).total_seconds() * 1000 < self.SAMPLE_INTERVAL_MS:
                return None
        self._last_sample_time = now

        all_tags = [
            self.TAG_VAC_SLEEVE_L1, self.TAG_VAC_SLEEVE_L2, self.TAG_VAC_MEMBRANE,
            self.TAG_DDF_ACTIVE, self.TAG_CIP_ENABLE, self.TAG_CIP_CLEANING,
            self.TAG_CIP_LOW_FLOW1, self.TAG_CIP_LOW_FLOW2,
            self.TAG_ALARM_GROUP, self.TAG_MACHINE_STOP,
        ]
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        ddf_active = self._read_bool(cache, self.TAG_DDF_ACTIVE)
        cip_active = (
            self._read_bool(cache, self.TAG_CIP_CLEANING)
            or self._read_bool(cache, self.TAG_CIP_ENABLE)
        )

        best_alert = None
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        # ✅ FIX #5 : boucle sur (name, tag) — states lus depuis les dicts
        for name, tag in self._sensor_tags:
            value = self._read_bool(cache, tag)
            if value is None:
                continue

            # Lire l'état précédent depuis le dict (pas depuis un tuple immutable)
            last_state = self._last_state[name]
            fail_start = self._fail_start_time[name]

            # Front descendant (1→0) : perte de vide
            if not value and last_state:
                self._toggle_timestamps[name].append(now)
                self._fail_start_time[name] = now

            # Front montant (0→1) : retour du vide
            if value and not last_state and fail_start is not None:
                fail_duration_ms = (now - fail_start).total_seconds() * 1000
                if fail_duration_ms > self.PERSIST_THRESHOLD_MS and ddf_active:
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        msg = (
                            f"Défaut de vide persistant {name} : {fail_duration_ms:.0f}ms "
                            f"(seuil {self.PERSIST_THRESHOLD_MS}ms) → risque alarme imminent"
                        )
                        alert = self._build_result("WARNING", msg, fail_duration_ms, name)
                        if best_alert is None:
                            best_alert = alert
                self._fail_start_time[name] = None

            # Mise à jour de l'état courant dans le dict
            self._last_state[name] = value

            # Nettoyage de la fenêtre glissante
            cutoff = now - timedelta(hours=self.WINDOW_HOURS)
            toggles = self._toggle_timestamps[name]
            while toggles and toggles[0] < cutoff:
                toggles.popleft()
            freq = len(toggles)

            if freq > self.TOGGLE_THRESHOLD and ddf_active:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Fuite/instabilité vide {name} : {freq} basculements/heure"
                    alert = self._build_result("WARNING", msg, freq, name)
                    if best_alert is None:
                        best_alert = alert

        # Features ML
        freq_l1  = len(self._toggle_timestamps["Manchon_L1"])
        freq_l2  = len(self._toggle_timestamps["Manchon_L2"])
        freq_mem = len(self._toggle_timestamps["Membrane"])

        self.freq_bascul_vide_L1       = float(freq_l1)
        self.freq_bascul_vide_L2       = float(freq_l2)
        self.freq_bascul_membranes_ddf = float(freq_mem)

        # Déséquilibre L1/L2
        if ddf_active:
            if freq_l1 > self.TOGGLE_THRESHOLD and freq_l2 < self.TOGGLE_THRESHOLD:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Déséquilibre L1/L2 : manchon L1 instable ({freq_l1}/h) vs L2 stable ({freq_l2}/h) → usure localisée L1"
                    alert = self._build_result("WARNING", msg, freq_l1, "Manchon_L1")
                    if best_alert is None:
                        best_alert = alert
            elif freq_l2 > self.TOGGLE_THRESHOLD and freq_l1 < self.TOGGLE_THRESHOLD:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Déséquilibre L1/L2 : manchon L2 instable ({freq_l2}/h) vs L1 stable ({freq_l1}/h) → usure localisée L2"
                    alert = self._build_result("WARNING", msg, freq_l2, "Manchon_L2")
                    if best_alert is None:
                        best_alert = alert
            elif freq_l1 > self.TOGGLE_THRESHOLD and freq_l2 > self.TOGGLE_THRESHOLD:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = "Instabilité vide sur L1 et L2 → problème pompe à vide ou circuit commun"
                    alert = self._build_result("WARNING", msg, max(freq_l1, freq_l2), "Circuit commun")
                    if best_alert is None:
                        best_alert = alert

        return best_alert

    def _build_result(
        self, severity: str, message: str, value: float, composant_spec: str = "Circuit vide"
    ) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant=composant_spec,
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
        return "Le niveau de vide DDF baisse progressivement. Risque de défaut stérilisation."
