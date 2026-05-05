"""
app/prediction/scenarios/sterilisation/vide_ddf.py

Scénario Niv1 (arrêt complet) : Détection d'instabilité et de fuite progressive
du circuit de vide (membranes DDF, manchons L1/L2) par analyse des capteurs TOR.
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

    # Tags PLC – capteurs de vide
    TAG_VAC_SLEEVE_L1 = "I00024"   # Vide manchon L1
    TAG_VAC_SLEEVE_L2 = "I00025"   # Vide manchon L2
    TAG_VAC_MEMBRANE = "I00026"    # Vide membranes DDF

    # Tags de contexte
    TAG_DDF_ACTIVE = "M00165"      # DDF filler actif (production)
    TAG_CIP_ENABLE = "M00554"      # CIP enable (alternatif)
    TAG_CIP_CLEANING = "M01504"    # CIP actif (nettoyage)
    TAG_CIP_LOW_FLOW1 = "M01510"   # Vanne dosage bas débit CIP L1 (optionnel)
    TAG_CIP_LOW_FLOW2 = "M01511"   # Vanne dosage bas débit CIP L2 (optionnel)
    TAG_ALARM_GROUP = "M00863"     # Groupe alarme vide DDF
    TAG_MACHINE_STOP = "M02120"    # Arrêt machine (pour info)

    # Paramètres
    SAMPLE_INTERVAL_MS = 100       # Lecture 10 Hz pour détection fronts
    WINDOW_HOURS = 1               # Fenêtre glissante (heures)
    TOGGLE_THRESHOLD = 5           # >5 basculements/heure → alerte
    PERSIST_THRESHOLD_MS = 400     # Durée continue à 0 >400 ms → alerte préventive

    # Anti-spam global (minutes)
    ALERT_COOLDOWN_MIN = 30

    def __init__(self):
        super().__init__()
        self._last_sample_time: Optional[datetime] = None
        self._last_alert_time: Optional[datetime] = None
        self.ddf_vide_slope = None
        self.ddf_cip_active = None

        # Capteurs : (nom, tag, last_state, last_fail_start, toggle_timestamps, fail_duration_accum)
        self._sensors = [
            ("Membrane", self.TAG_VAC_MEMBRANE, False, None, deque(maxlen=5000), 0.0),
            ("Manchon_L1", self.TAG_VAC_SLEEVE_L1, False, None, deque(maxlen=5000), 0.0),
            ("Manchon_L2", self.TAG_VAC_SLEEVE_L2, False, None, deque(maxlen=5000), 0.0),
        ]
        # Dictionnaires pour accès rapide
        self._last_state = {}
        self._fail_start_time = {}
        self._toggle_timestamps = {}
        for name, _, _, _, toggles, _ in self._sensors:
            self._last_state[name] = False
            self._fail_start_time[name] = None
            self._toggle_timestamps[name] = toggles

        # État précédent du DDF actif (pour détection des changements)
        self._last_ddf_active = False

        # Pour déséquilibre L1/L2, on utilise les mêmes données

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

        # Respect de l'intervalle d'échantillonnage (10 Hz)
        if self._last_sample_time is not None:
            delta_ms = (now - self._last_sample_time).total_seconds() * 1000
            if delta_ms < self.SAMPLE_INTERVAL_MS:
                return None
        self._last_sample_time = now

        # Alimenter l'historique global
        all_tags = [self.TAG_VAC_SLEEVE_L1, self.TAG_VAC_SLEEVE_L2, self.TAG_VAC_MEMBRANE,
                    self.TAG_DDF_ACTIVE, self.TAG_CIP_ENABLE, self.TAG_CIP_CLEANING,
                    self.TAG_CIP_LOW_FLOW1, self.TAG_CIP_LOW_FLOW2, self.TAG_ALARM_GROUP,
                    self.TAG_MACHINE_STOP]
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        # Lire les valeurs de contexte
        ddf_active = self._read_bool(cache, self.TAG_DDF_ACTIVE)
        cip_active = self._read_bool(cache, self.TAG_CIP_CLEANING) or self._read_bool(cache, self.TAG_CIP_ENABLE)
        self.ddf_cip_active = 1.0 if cip_active else 0.0

        # Si DDF est inactif et CIP actif, on peut tout de même analyser (corrélation)
        # On analyse toujours les capteurs, mais on ne déclenche des alertes que si DDF actif OU CIP actif ?
        # Selon spec, la surveillance est pertinente principalement pendant DDF actif.
        # On va filtrer les alertes pour ne les déclencher que si ddf_active == True.
        # Mais on stocke les données dans tous les cas.

        best_alert = None
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        # Règles 1 et 2 : fréquence de basculement et durée des défauts transitoires
        for name, tag, last_state, fail_start, toggles, _ in self._sensors:
            value = self._read_bool(cache, tag)
            if value is None:
                continue

            # Détection front descendant (1→0) : perte de vide
            if not value and last_state:
                toggles.append(now)
                # Mesure de la durée de l'absence (début de fail)
                self._fail_start_time[name] = now

            # Détection front montant (0→1) : retour du vide
            if value and not last_state and self._fail_start_time[name] is not None:
                fail_duration_ms = (now - self._fail_start_time[name]).total_seconds() * 1000
                if fail_duration_ms > self.PERSIST_THRESHOLD_MS and ddf_active:
                    # Alerte préventive : vide absent trop longtemps (proche du timer 500 ms)
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        msg = (f"Défaut de vide persistant {name} : {fail_duration_ms:.0f}ms "
                               f"(seuil {self.PERSIST_THRESHOLD_MS}ms) → risque alarme imminent")
                        alert = self._build_result("WARNING", msg, fail_duration_ms, name)
                        if best_alert is None or severity_rank["WARNING"] > severity_rank.get(best_alert.severite, -1):
                            best_alert = alert
                self._fail_start_time[name] = None

            # Mettre à jour last_state
            self._last_state[name] = value

            # Nettoyage historique toggles (fenêtre glissante)
            cutoff = now - timedelta(hours=self.WINDOW_HOURS)
            while toggles and toggles[0] < cutoff:
                toggles.popleft()
            freq = len(toggles)

            # Alerte si fréquence élevée et DDF actif
            if freq > self.TOGGLE_THRESHOLD and ddf_active:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Fuite/instabilité vide {name} : {freq} basculements/heure"
                    alert = self._build_result("WARNING", msg, freq, name)
                    if best_alert is None or severity_rank["WARNING"] > severity_rank.get(best_alert.severite, -1):
                        best_alert = alert

        # --- Règle 3 : Déséquilibre L1 vs L2 (manchons) ---
        # Comparer les fréquences et durées des manchons
        # On récupère les timestamps de basculement pour L1 et L2
        toggles_l1 = self._toggle_timestamps["Manchon_L1"]
        toggles_l2 = self._toggle_timestamps["Manchon_L2"]
        freq_l1 = len(toggles_l1)
        freq_l2 = len(toggles_l2)
        metric_history = getattr(self, "_ddf_metric_history", None)
        if metric_history is None:
            self._ddf_metric_history = deque(maxlen=200)
            metric_history = self._ddf_metric_history
        metric_history.append((now, float(freq_l1 + freq_l2 + sum(self._cycle_accum.values()))))
        if len(metric_history) >= 3:
            x = [(ts - metric_history[0][0]).total_seconds() / 3600.0 for ts, _ in metric_history]
            y = [val for _, val in metric_history]
            try:
                slope, _, _, _, _ = stats.linregress(x, y)
                self.ddf_vide_slope = slope
            except Exception:
                self.ddf_vide_slope = None

        if ddf_active:
            if freq_l1 > self.TOGGLE_THRESHOLD and freq_l2 < self.TOGGLE_THRESHOLD:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Déséquilibre L1/L2 : instabilité manchon L1 ({freq_l1}/h) mais L2 stable ({freq_l2}/h) → usure localisée L1"
                    alert = self._build_result("WARNING", msg, freq_l1, "Manchon_L1")
                    if best_alert is None or severity_rank["WARNING"] > severity_rank.get(best_alert.severite, -1):
                        best_alert = alert
            elif freq_l2 > self.TOGGLE_THRESHOLD and freq_l1 < self.TOGGLE_THRESHOLD:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Déséquilibre L1/L2 : instabilité manchon L2 ({freq_l2}/h) mais L1 stable ({freq_l1}/h) → usure localisée L2"
                    alert = self._build_result("WARNING", msg, freq_l2, "Manchon_L2")
                    if best_alert is None or severity_rank["WARNING"] > severity_rank.get(best_alert.severite, -1):
                        best_alert = alert
            elif freq_l1 > self.TOGGLE_THRESHOLD and freq_l2 > self.TOGGLE_THRESHOLD:
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = "Instabilité vide sur L1 et L2 → problème pompe à vide ou circuit commun (filtre, régulateur)"
                    alert = self._build_result("WARNING", msg, max(freq_l1, freq_l2), "Circuit commun")
                    if best_alert is None or severity_rank["WARNING"] > severity_rank.get(best_alert.severite, -1):
                        best_alert = alert

        # --- Règle 4 : Corrélation production vs CIP ---
        # Vérifier s'il y a des défauts (fréquence élevée) uniquement en production
        # ou uniquement en CIP.
        # Pour simplifier, on compare l'état actuel avec l'historique (on pourrait stocker des statistiques)
        # On ne déclenche pas d'alerte supplémentaire, mais on pourrait enrichir le message.
        # On se contente d'enregistrer un indicateur (optionnel)

        # On peut aussi lire les alarmes CIP bas débit pour corrélation
        low_flow_cip1 = self._read_bool(cache, self.TAG_CIP_LOW_FLOW1)
        low_flow_cip2 = self._read_bool(cache, self.TAG_CIP_LOW_FLOW2)
        if ddf_active and (low_flow_cip1 or low_flow_cip2) and freq_l1 > 0:
            # Alerte optionnelle: problème de débit lié à la dépression
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = "Défaut vide DDF détecté avec vanne bas débit CIP active → vérifier filtre/colmatage"
                alert = self._build_result("INFO", msg, freq_l1, "CIP")
                if best_alert is None:
                    best_alert = alert

        return best_alert

    def _build_result(self, severity: str, message: str, value: float, composant_spec: str = "Circuit vide") -> PredictionResult:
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

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "Le niveau de vide DDF baisse progressivement. Risque de défaut stérilisation."
        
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