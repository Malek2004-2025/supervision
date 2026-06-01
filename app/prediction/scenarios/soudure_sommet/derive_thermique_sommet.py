"""
app/prediction/scenarios/soudure_sommet/derive_thermique_sommet.py

Scénario Niv1 : Détection de dérive thermique
des chaufferettes de soudure sommet (Top1 et Top2).

Impact métier : Alarme température (M00899/M00900) → arrêt alimentation cartons (infeed stop).
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class DeriveThermiqueSommet(BaseScenario):
    scenario_nom = "derive_thermique_sommet"
    module = "soudure_sommet"
    panne_cible = "Dérive thermique sommet"
    niveau = "Niv2"

    # Configuration des zones (nom, tag_temp, tag_setpoint, tag_pid, tag_alarm_plc)
    ZONES = [
        ("Top1", "R00360", "R00364", "R00308", "M00899"),
        ("Top2", "R00361", "R00365", "R00309", "M00900"),
    ]

    # Tags de conditions
    TAG_RUN = "M00175"
    TAG_HEATERS_ON = "M00201"

    # Paramètres
    TEMP_HISTORY_MINUTES = 45
    PID_HISTORY_MINUTES = 30
    MIN_POINTS = 15
    STABILIZATION_MINUTES = 15

    SLOPE_WARNING = -0.35
    SLOPE_CRITICAL = -0.70

    PID_WARNING = 85.0
    PID_CRITICAL = 93.0

    PLC_ALARM_MARGIN = 10.0
    TIME_WARNING = 25.0
    TIME_CRITICAL = 12.0

    ZSCORE_WARNING = -2.5
    ZSCORE_CRITICAL = -3.2
    ZSCORE_WINDOW_HOURS = 2

    ALERT_COOLDOWN_MIN = 20

    def __init__(self):
        super().__init__()
        self._temp_history: Dict[str, Deque[Tuple[datetime, float]]] = {}
        self._pid_history: Dict[str, Deque[Tuple[datetime, float]]] = {}
        self._last_alert_time: Dict[str, Optional[datetime]] = {}
        self.sommet_top1_slope_30min = None
        self.sommet_top2_slope_30min = None
        self.sommet_top1_pid_avg_15pts = None
        self.sommet_top2_pid_avg_15pts = None
        self.sommet_top1_zscore = None
        self.sommet_top2_zscore = None
        self.sommet_temp_minus_setpoint_top1 = None
        self.sommet_temp_minus_setpoint_top2 = None
        # Features ML agrégées
        self.max_pente_derive_sommet = None
        self.min_temps_alarme_sommet = None
        self.max_zscore_sommet = None
        self.max_saturation_pid_sommet = None
        for zone, _, _, _, _ in self.ZONES:
            self._temp_history[zone] = deque(maxlen=500)
            self._pid_history[zone] = deque(maxlen=500)
            self._last_alert_time[zone] = None
        self._startup_time: Optional[datetime] = None

    def is_active(self, cache) -> bool:
        run = self._read_bool(cache, self.TAG_RUN)
        heaters = self._read_bool(cache, self.TAG_HEATERS_ON)
        if not (run and heaters):
            return False
        # Stopper si toutes les zones sont déjà en alarme PLC
        all_alarmed = all(
            self._read_bool(cache, alarm_tag)
            for _, _, _, _, alarm_tag in self.ZONES
        )
        return not all_alarmed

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
        if slope >= 0:
            return None
        deviation = setpoint - current_temp
        if deviation >= self.PLC_ALARM_MARGIN:
            return 0.0
        remaining = self.PLC_ALARM_MARGIN - deviation
        if remaining <= 0:
            return 0.0
        return remaining / abs(slope)

    def _determine_severity(self, slope: Optional[float], pid_avg: Optional[float],
                            time_to_alarm: Optional[float], zscore: Optional[float]) -> Tuple[Optional[str], str]:
        if time_to_alarm is not None and time_to_alarm < self.TIME_CRITICAL:
            return ("CRITICAL", f"temps avant alarme PLC {time_to_alarm:.0f} min")
        if pid_avg is not None and pid_avg >= self.PID_CRITICAL:
            return ("CRITICAL", f"PID saturé à {pid_avg:.1f}%")
        if slope is not None and slope <= self.SLOPE_CRITICAL:
            return ("CRITICAL", "Température baisse trop vite")
        if time_to_alarm is not None and time_to_alarm < self.TIME_WARNING:
            return ("WARNING", f"temps avant alarme PLC {time_to_alarm:.0f} min")
        if pid_avg is not None and pid_avg >= self.PID_WARNING:
            return ("WARNING", f"PID élevé {pid_avg:.1f}%")
        if slope is not None and slope <= self.SLOPE_WARNING:
            return ("WARNING", "Température baisse")
        if zscore is not None and zscore <= self.ZSCORE_WARNING:
            return ("WARNING", "Comportement anormal")
        return (None, "")

    def compute(self, cache, tag_history) -> List[PredictionResult]:
        now = datetime.now()
        if self._startup_time is None:
            self._startup_time = now
            return []
        if (now - self._startup_time).total_seconds() < self.STABILIZATION_MINUTES * 60:
            return []

        all_tags = {self.TAG_RUN, self.TAG_HEATERS_ON}
        for _, temp_tag, set_tag, pid_tag, alarm_tag in self.ZONES:
            all_tags.update([temp_tag, set_tag, pid_tag, alarm_tag])
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        alerts = []
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        for zone, temp_tag, set_tag, pid_tag, alarm_tag in self.ZONES:

            # Skipper si alarme PLC déjà déclenchée sur cette zone
            if self._read_bool(cache, alarm_tag):
                continue

            temp = self._read_float(cache, temp_tag)
            setpoint = self._read_float(cache, set_tag)
            pid = self._read_float(cache, pid_tag)
            if any(v is None for v in [temp, setpoint, pid]):
                continue

            temp_minus_setpoint = temp - setpoint
            if zone == "Top1":
                self.sommet_temp_minus_setpoint_top1 = temp_minus_setpoint
            elif zone == "Top2":
                self.sommet_temp_minus_setpoint_top2 = temp_minus_setpoint

            self._temp_history[zone].append((now, temp))
            self._pid_history[zone].append((now, pid))

            cutoff_temp = now - timedelta(minutes=self.TEMP_HISTORY_MINUTES)
            while self._temp_history[zone] and self._temp_history[zone][0][0] < cutoff_temp:
                self._temp_history[zone].popleft()
            cutoff_pid = now - timedelta(minutes=self.PID_HISTORY_MINUTES)
            while self._pid_history[zone] and self._pid_history[zone][0][0] < cutoff_pid:
                self._pid_history[zone].popleft()

            if len(self._temp_history[zone]) < self.MIN_POINTS:
                continue

            slope = self._compute_slope(list(self._temp_history[zone]), minutes=30)
            pid_recent = [v for _, v in self._pid_history[zone]][-15:]
            pid_avg = np.mean(pid_recent) if pid_recent else None
            time_to_alarm = self._time_to_plc_alarm(temp, setpoint, slope) if slope is not None else None
            zscore = self._compute_zscore(list(self._temp_history[zone]), temp)

            if zone == "Top1":
                self.sommet_top1_slope_30min = slope
                self.sommet_top1_pid_avg_15pts = pid_avg
                self.sommet_top1_zscore = zscore
            elif zone == "Top2":
                self.sommet_top2_slope_30min = slope
                self.sommet_top2_pid_avg_15pts = pid_avg
                self.sommet_top2_zscore = zscore

            # Agrégation ML (max pente = plus négatif, min temps alarme, max zscore, max pid)
            if slope is not None:
                if self.max_pente_derive_sommet is None or slope < self.max_pente_derive_sommet:
                    self.max_pente_derive_sommet = slope
            if time_to_alarm is not None:
                if self.min_temps_alarme_sommet is None or time_to_alarm < self.min_temps_alarme_sommet:
                    self.min_temps_alarme_sommet = time_to_alarm
            if zscore is not None:
                if self.max_zscore_sommet is None or zscore < self.max_zscore_sommet:
                    self.max_zscore_sommet = zscore
            if pid_avg is not None:
                if self.max_saturation_pid_sommet is None or pid_avg > self.max_saturation_pid_sommet:
                    self.max_saturation_pid_sommet = pid_avg

            severity, reason = self._determine_severity(slope, pid_avg, time_to_alarm, zscore)
            if severity is None:
                continue

            if not self._can_emit_alert(zone):
                continue
            self._update_alert_time(zone)

            msg = (f"⚠️ DÉRIVE THERMIQUE {zone} : {reason} | "
                   f"T={temp:.1f}°C (consigne {setpoint:.1f}°C) | "
                   f"PID={pid_avg:.1f}%"
                   f" → risque infeed stop")
            if time_to_alarm is not None:
                msg += f" | Alarme PLC ~{time_to_alarm:.0f}min"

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
                meta={
                    "temp_mesuree": temp,
                    "consigne": setpoint,
                    "pid_avg": pid_avg,
                    "pente": slope,
                    "zscore": zscore
                }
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
        msg = "La température de soudure en haut du carton baisse trop vite. Risque d'arrêt dans {X} min."
        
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