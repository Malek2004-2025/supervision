"""
app/prediction/scenarios/sterilisation/derive_thermique_steril.py

Scénario : Détection de dérive thermique du tunnel de stérilisation
(Steril1 et Steril2).

Impact métier : Alarme température → arrêt alimentation cartons (infeed stop).
Aligné sur le modèle derive_thermique_sommet / derive_thermique_fond.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class DeriveThermiqueSteril(BaseScenario):
    scenario_nom = "derive_thermique_steril"
    module = "sterilisation"
    panne_cible = "Dérive thermique stérilisation"
    niveau = "Niv1"  # À ajuster selon nomenclature projet (même impact que sommet/fond = infeed stop)

    # Configuration des zones (nom, tag_temp, tag_setpoint, tag_pid, tag_alarm_plc, tag_overrange)
    ZONES = [
        ("Steril1", "R00362", "R00366", "R00310", "M00901", "M00362"),
        ("Steril2", "R00363", "R00367", "R00311", "M00902", "M00363"),
    ]

    # Tags de conditions
    TAG_STERIL_ENABLE = "M01239"   # Stérilisation activée
    TAG_STABILISATION = "M01246"   # Phase process valide

    # Paramètres historique
    TEMP_HISTORY_MINUTES = 45
    PID_HISTORY_MINUTES = 30
    MIN_POINTS = 15
    STABILIZATION_MINUTES = 15

    # Seuils pente (°C réels / min)
    SLOPE_WARNING = -0.35
    SLOPE_CRITICAL = -0.70

    # Seuils PID (%)
    PID_WARNING = 85.0
    PID_CRITICAL = 93.0

    # Seuils temps avant alarme PLC (min)
    PLC_ALARM_MARGIN = 10.0   # Marge alarme PLC en °C
    TIME_WARNING = 25.0
    TIME_CRITICAL = 12.0

    # Z-score
    ZSCORE_WARNING = -2.5
    ZSCORE_CRITICAL = -3.2
    ZSCORE_WINDOW_HOURS = 2

    # Overrange : fenêtre glissante
    OVERRANGE_WINDOW_MIN = 60
    OVERRANGE_COUNT_INFO = 3

    # Anti-spam par zone
    ALERT_COOLDOWN_MIN = 20

    def __init__(self):
        super().__init__()
        self._temp_history: Dict[str, Deque[Tuple[datetime, float]]] = {}
        self._pid_history: Dict[str, Deque[Tuple[datetime, float]]] = {}
        self._last_alert_time: Dict[str, Optional[datetime]] = {}
        self._overrange_timestamps: Dict[str, Deque[datetime]] = {}
        self._last_overrange: Dict[str, bool] = {}
        self.steril_zone_n_slope_30min = None
        self.steril_zone_n_zscore = None
        self.steril_stabilisation_active = None
        # Features ML agrégées
        self.max_pente_derive_steril = None
        self.min_temps_alarme_steril = None
        self.max_zscore_steril = None
        self.max_saturation_pid_steril = None

        for zone, _, _, _, _, _ in self.ZONES:
            self._temp_history[zone] = deque(maxlen=500)
            self._pid_history[zone] = deque(maxlen=500)
            self._last_alert_time[zone] = None
            self._overrange_timestamps[zone] = deque(maxlen=200)
            self._last_overrange[zone] = False

        self._startup_time: Optional[datetime] = None

    def is_active(self, cache) -> bool:
        enable = self._read_bool(cache, self.TAG_STERIL_ENABLE)
        stable = self._read_bool(cache, self.TAG_STABILISATION)
        return enable and stable

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self, zone: str) -> bool:
        last = self._last_alert_time.get(zone)
        if last is None:
            return True
        elapsed = (datetime.now() - last).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _update_alert_time(self, zone: str) -> None:
        self._last_alert_time[zone] = datetime.now()

    def _compute_slope(self, history: List[Tuple[datetime, float]], minutes: int) -> Optional[float]:
        now = datetime.now()
        cutoff = now - timedelta(minutes=minutes)
        relevant = [(ts, val) for ts, val in history if ts >= cutoff]
        if len(relevant) < self.MIN_POINTS:
            return None
        x = [(ts - relevant[0][0]).total_seconds() / 60.0 for ts, _ in relevant]
        y = [val for _, val in relevant]
        try:
            slope, _, _, _, _ = stats.linregress(x, y)
            return slope
        except Exception:
            return None

    def _compute_zscore(self, history: List[Tuple[datetime, float]], current: float) -> Optional[float]:
        now = datetime.now()
        cutoff = now - timedelta(hours=self.ZSCORE_WINDOW_HOURS)
        relevant = [val for ts, val in history if ts >= cutoff]
        if len(relevant) < 10:
            return None
        mean = np.mean(relevant)
        std = np.std(relevant)
        if std == 0:
            return None
        return (current - mean) / std

    def _time_to_plc_alarm(self, current_temp: float, setpoint: float, slope: float) -> Optional[float]:
        """Estime le temps (min) avant que l'écart atteigne la marge d'alarme PLC."""
        if slope >= 0:
            return None
        deviation = setpoint - current_temp
        if deviation >= self.PLC_ALARM_MARGIN:
            return 0.0
        remaining = self.PLC_ALARM_MARGIN - deviation
        if remaining <= 0:
            return 0.0
        return remaining / abs(slope)

    def _determine_severity(
        self,
        slope: Optional[float],
        pid_avg: Optional[float],
        time_to_alarm: Optional[float],
        zscore: Optional[float],
        over_count: int,
    ) -> Tuple[Optional[str], str]:
        if time_to_alarm is not None and time_to_alarm < self.TIME_CRITICAL:
            return ("CRITICAL", f"temps avant alarme PLC {time_to_alarm:.0f} min")
        if pid_avg is not None and pid_avg >= self.PID_CRITICAL:
            return ("CRITICAL", f"PID saturé à {pid_avg:.1f}%")
        if slope is not None and slope <= self.SLOPE_CRITICAL:
            return ("CRITICAL", f"refroidissement rapide {slope:.2f}°C/min")
        if time_to_alarm is not None and time_to_alarm < self.TIME_WARNING:
            return ("WARNING", f"temps avant alarme PLC {time_to_alarm:.0f} min")
        if pid_avg is not None and pid_avg >= self.PID_WARNING:
            return ("WARNING", f"PID élevé {pid_avg:.1f}%")
        if slope is not None and slope <= self.SLOPE_WARNING:
            return ("WARNING", f"refroidissement modéré {slope:.2f}°C/min")
        if zscore is not None and zscore <= self.ZSCORE_WARNING:
            return ("WARNING", f"écart statistique Z={zscore:.2f}")
        if over_count >= self.OVERRANGE_COUNT_INFO:
            return ("INFO", f"overrange capteur {over_count} fois en {self.OVERRANGE_WINDOW_MIN} min")
        return (None, "")

    def compute(self, cache, tag_history) -> List[PredictionResult]:
        now = datetime.now()
        self.steril_stabilisation_active = 1.0 if self._read_bool(cache, self.TAG_STABILISATION) else 0.0

        # Délai de stabilisation au démarrage
        if self._startup_time is None:
            self._startup_time = now
            return []
        if (now - self._startup_time).total_seconds() < self.STABILIZATION_MINUTES * 60:
            return []

        # Alimenter historique
        all_tags = {self.TAG_STERIL_ENABLE, self.TAG_STABILISATION}
        for _, temp_tag, set_tag, pid_tag, alarm_tag, over_tag in self.ZONES:
            all_tags.update([temp_tag, set_tag, pid_tag, alarm_tag, over_tag])
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        alerts = []
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        for zone, temp_tag, set_tag, pid_tag, alarm_tag, over_tag in self.ZONES:

            # Si alarme PLC déjà déclenchée → trop tard pour prédire
            if self._read_bool(cache, alarm_tag):
                continue

            # Lecture valeurs
            temp = self._read_float(cache, temp_tag)
            setpoint = self._read_float(cache, set_tag)
            pid = self._read_float(cache, pid_tag)
            if any(v is None for v in [temp, setpoint, pid]):
                continue

            # Historique température
            self._temp_history[zone].append((now, temp))
            cutoff_temp = now - timedelta(minutes=self.TEMP_HISTORY_MINUTES)
            while self._temp_history[zone] and self._temp_history[zone][0][0] < cutoff_temp:
                self._temp_history[zone].popleft()

            # Historique PID
            self._pid_history[zone].append((now, pid))
            cutoff_pid = now - timedelta(minutes=self.PID_HISTORY_MINUTES)
            while self._pid_history[zone] and self._pid_history[zone][0][0] < cutoff_pid:
                self._pid_history[zone].popleft()

            if len(self._temp_history[zone]) < self.MIN_POINTS:
                continue

            # Overrange : détection front montant
            over_val = self._read_bool(cache, over_tag)
            if over_val is not None:
                if over_val and not self._last_overrange[zone]:
                    self._overrange_timestamps[zone].append(now)
                self._last_overrange[zone] = over_val
            cutoff_over = now - timedelta(minutes=self.OVERRANGE_WINDOW_MIN)
            over_count = sum(1 for ts in self._overrange_timestamps[zone] if ts >= cutoff_over)

            # Calculs
            slope = self._compute_slope(list(self._temp_history[zone]), minutes=30)
            pid_recent = [v for _, v in self._pid_history[zone]][-15:]
            pid_avg = np.mean(pid_recent) if pid_recent else None
            time_to_alarm = self._time_to_plc_alarm(temp, setpoint, slope) if slope is not None else None
            zscore = self._compute_zscore(list(self._temp_history[zone]), temp)
            self.steril_zone_n_slope_30min = slope
            self.steril_zone_n_zscore = zscore

            # Agrégation ML
            if slope is not None:
                if self.max_pente_derive_steril is None or slope < self.max_pente_derive_steril:
                    self.max_pente_derive_steril = slope
            if time_to_alarm is not None:
                if self.min_temps_alarme_steril is None or time_to_alarm < self.min_temps_alarme_steril:
                    self.min_temps_alarme_steril = time_to_alarm
            if zscore is not None:
                if self.max_zscore_steril is None or zscore < self.max_zscore_steril:
                    self.max_zscore_steril = zscore
            if pid_avg is not None:
                if self.max_saturation_pid_steril is None or pid_avg > self.max_saturation_pid_steril:
                    self.max_saturation_pid_steril = pid_avg

            severity, reason = self._determine_severity(slope, pid_avg, time_to_alarm, zscore, over_count)
            if severity is None:
                continue

            if not self._can_emit_alert(zone):
                continue
            self._update_alert_time(zone)

            msg = (
                f"⚠️ DÉRIVE THERMIQUE {zone} : {reason} | "
                f"T={temp:.1f}°C (consigne {setpoint:.1f}°C) | "
                f"PID={pid_avg:.1f}%"
                f" → risque infeed stop"
            )
            if slope is not None:
                msg += f" | Pente {slope:.2f}°C/min"
            if time_to_alarm is not None:
                msg += f" | Alarme PLC ~{time_to_alarm:.0f}min"
            if zscore is not None:
                msg += f" | Z={zscore:.2f}"
            if over_count:
                msg += f" | Overrange {over_count}/h"

            alert_value = time_to_alarm if time_to_alarm is not None else (abs(slope) if slope else 0.0)

            result = PredictionResult(
                scenario_nom=self.scenario_nom,
                module=self.module,
                panne_cible=self.panne_cible,
                composant=zone,
                niveau=self.niveau,
                severite=severity,
                valeur_actuelle=alert_value,
                valeur_normale=0.0,
                tendance=slope if slope else 0.0,
                temps_restant_min=time_to_alarm,
                message=msg[:500],
                timestamp=now,
            )

            alerts.append(result)

        return alerts

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "La stérilisation n'atteint pas la température prévue sur la zone {N}."
        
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