"""
app/prediction/scenarios/air_comprime/pression_air_general.py

Scénario Niv1 : Surveillance de la pression d'air comprimé général
- Détection des baisses de pression (via I00019)
- Alarme immédiate du PLC (M01012) mais peu de finesse
- Notre code ajoute : persistance, microcoupures, fréquence, temps cumulé
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional

from app.prediction.base_scenario import BaseScenario, PredictionResult


class PressionAirGeneral(BaseScenario):
    scenario_nom = "pression_air_general"
    module = "air_comprime"
    panne_cible = "Pression air comprimé insuffisante"
    niveau = "Niv1"

    # Tags PLC (issus des fichiers XML de la Galdi RG250)
    TAG_PRESSOSTAT = "I00019"        # 1 = pression OK, 0 = pression basse
    TAG_ALARM_PRESS = "M01012"       # Alarme basse pression (déduite dans le PLC)
    TAG_MACHINE_RUN = "M00100"       # Machine en marche (start machine)
    # Pour information (optionnel)
    TAG_EMERGENCY = "I00007"
    TAG_DOORS = "I00008"

    # Paramètres de surveillance (réglables)
    PERSISTANCE_SEC = 3.0            # Durée minimale de pression basse pour alerter
    MICROCOUPURE_MS = 200            # Défaut < 200 ms considéré comme microcoupure
    FREQ_DEFAUT_SEUIL = 10           # Nombre de défauts par heure → alerte
    TEMPS_CUMULE_SEUIL_SEC = 60      # Temps cumulé sans pression / heure → alerte
    ALERT_COOLDOWN_MIN = 30          # Anti-spam (minutes)

    def __init__(self):
        super().__init__()
        # Historique des timestamps de passage à 0 (défaut pression)
        self._defaut_timestamps: Deque[datetime] = deque(maxlen=500)
        # Historique des durées de défaut (pour cumul)
        self._defaut_durations: Deque[tuple[datetime, float]] = deque(maxlen=500)
        # État précédent du pressostat
        self._last_press_ok = True    # suppose OK au départ
        # Timestamp de début du défaut courant
        self._defaut_start: Optional[datetime] = None
        # Dernier timestamp d'alerte émise
        self._last_alert_time: Optional[datetime] = None

    def is_active(self, cache) -> bool:
        """Le scénario est actif uniquement lorsque la machine est en marche."""
        machine_run = self._read_bool(cache, self.TAG_MACHINE_RUN)
        return machine_run is True

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed_min = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed_min >= self.ALERT_COOLDOWN_MIN

    def _count_defauts_in_window(self, minutes: float) -> int:
        """Compte les défauts (front descendant I00019) dans la fenêtre."""
        now = datetime.now()
        cutoff = now - timedelta(minutes=minutes)
        return sum(1 for ts in self._defaut_timestamps if ts >= cutoff)

    def _cumulated_defaut_time_in_window(self, minutes: float) -> float:
        """Somme des durées de défaut (en secondes) dans la fenêtre."""
        now = datetime.now()
        cutoff = now - timedelta(minutes=minutes)
        total = 0.0
        for start, duration in self._defaut_durations:
            if start >= cutoff:
                total += duration
            elif start + timedelta(seconds=duration) > cutoff:
                # Partiel : on calcule la portion dans la fenêtre
                overlap_end = min(now, start + timedelta(seconds=duration))
                overlap_start = max(start, cutoff)
                total += (overlap_end - overlap_start).total_seconds()
        return total

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # Lecture de l'état du pressostat (True = pression OK, False = défaut)
        press_ok = self._read_bool(cache, self.TAG_PRESSOSTAT)
        if press_ok is None:
            press_ok = True   # par sécurité, on considère OK si non lu

        # Détection des fronts descendants (OK -> défaut)
        if not press_ok and self._last_press_ok:
            # Début d'un défaut
            self._defaut_start = now
            self._defaut_timestamps.append(now)

        # Détection des fronts montants (défaut -> OK)
        if press_ok and not self._last_press_ok and self._defaut_start is not None:
            duration = (now - self._defaut_start).total_seconds()
            self._defaut_durations.append((self._defaut_start, duration))
            self._defaut_start = None

        self._last_press_ok = press_ok

        # Si un défaut est en cours, sa durée courante
        current_defaut_duration = 0.0
        if self._defaut_start is not None:
            current_defaut_duration = (now - self._defaut_start).total_seconds()

        # 1. Alerte sur persistance d'un défaut actuel
        if not press_ok and current_defaut_duration >= self.PERSISTANCE_SEC:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = (f"Pression air comprimé insuffisante depuis "
                       f"{current_defaut_duration:.1f} secondes (I00019=0). "
                       f"Vérifier l'alimentation et le pressostat.")
                return self._build_result("WARNING", msg, current_defaut_duration)

        # 2. Microcoupures : défaut très court (moins de 200 ms)
        #    On les détecte via les durées enregistrées (défauts terminés)
        #    On peut compter le nombre de défauts dont la durée < MICROCOUPURE_MS/1000 sec
        microcoups = sum(1 for _, d in self._defaut_durations if d < self.MICROCOUPURE_MS/1000.0)
        if microcoups > self.FREQ_DEFAUT_SEUIL / 2:   # seuil adapté, ex: 5 microcoups/h
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = (f"Nombre anormal de microcoupures d'air comprimé : {microcoups} détectées "
                       f"dans l'heure. Risque de faux contact ou usure du pressostat.")
                return self._build_result("WARNING", msg, microcoups)

        # 3. Fréquence des défauts (toutes durées confondues) sur 1 heure
        freq = self._count_defauts_in_window(60)
        if freq >= self.FREQ_DEFAUT_SEUIL:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = (f"Fréquence excessive de défauts pression : {freq} défauts par heure. "
                       f"Réseau d'air instable.")
                return self._build_result("WARNING", msg, freq)

        # 4. Temps cumulé sans pression sur 1 heure
        cumul_sec = self._cumulated_defaut_time_in_window(60)
        if cumul_sec >= self.TEMPS_CUMULE_SEUIL_SEC:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = (f"Temps cumulé sans pression : {cumul_sec:.0f} secondes dans la dernière heure. "
                       f"Perte prolongée d'air comprimé.")
                return self._build_result("WARNING", msg, cumul_sec)

        return None

    def _build_result(self, severity: str, message: str, value: float) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Circuit air comprimé général",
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
        Message lisible pour l'opérateur.
        """
        return "Problème de pression d'air comprimé général. Vérifier l'alimentation et le réseau."
