"""
app/prediction/scenarios/convoyeur/surcharge_moteur_principal.py

Scénario Niv1 (arrêt complet) : Surcharge moteur principal.

Surveille la stabilité de la vitesse machine (R00303), la dérive du temps de cycle (R00292),
et les heures de fonctionnement pour anticiper une usure ou surcharge.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class SurchargeMoteurPrincipal(BaseScenario):
    scenario_nom = "surcharge_moteur_principal"
    module = "convoyeur"
    panne_cible = "Surcharge moteur principal"
    niveau = "Niv1"

    # Tags PLC
    TAG_SPEED = "R00303"           # Vitesse réelle (cycles/min)
    TAG_CYCLE_TIME = "R00292"      # Durée d'un cycle (ms)
    TAG_HOURS_REAL = "R02603"      # Heures totales (REAL)
    TAG_HOURS_INT = "R02615"       # Heures totales (DINT)
    TAG_NEED_SERVICE = "M02018"    # Maintenance préventive Galdi (10k h)
    TAG_MACHINE_RUNNING = "I00014" # Machine en marche
    TAG_SPEED_SETPOINT = "R00345"  # Optionnel, consigne de vitesse

    # Paramètres Z‑score (vitesse)
    ZSCORE_WINDOW_MIN = 60         # Fenêtre glissante 1 heure
    ZSCORE_SAMPLE_INTERVAL_SEC = 10 # Prélèvement toutes les 10 secondes
    ZSCORE_THRESHOLD = 2.5         # Seuil d'anomalie (échelle sigma)
    ZSCORE_RELATIVE_THRESHOLD = 0.05 # Variation relative >5% en plus du Z-score

    # Paramètres durée de cycle (R00292)
    CYCLE_TIME_WINDOW_MIN = 10     # Lissage sur 10 minutes
    CYCLE_TIME_TREND_DAYS = 1      # Régression sur 1 jour (24h)
    CYCLE_TIME_SLOPE_THRESHOLD = 0.5 # Pente >0.5% par jour → alerte
    MIN_CYCLE_POINTS = 30

    # Paramètres ralentissement progressif (R00303 sur 7 jours)
    SLOWDOWN_WINDOW_DAYS = 7       # Fenêtre glissante 7 jours
    SLOWDOWN_SAMPLE_PER_HOUR = 1   # Une moyenne par heure
    SLOWDOWN_SLOPE_THRESHOLD = -0.1 # Pente < -0.1 cycles/min par jour
    SLOWDOWN_CONSECUTIVE_DAYS = 3   # 3 jours consécutifs de pente négative

    # Heures de marche pour maintenance préventive
    MAINT_HOURS_THRESHOLDS = [5000, 10000, 15000, 20000]  # heures
    MAINT_COOLDOWN_HOURS = 24       # Ne pas alerter plusieurs fois par seuil

    # Anti‑spam global
    ALERT_COOLDOWN_MIN = 60         # 1 heure entre deux alertes

    def __init__(self):
        super().__init__()
        # Historique vitesse (timestamp, value)
        self._speed_history: Deque[Tuple[datetime, float]] = deque(maxlen=10000)
        # Dernier échantillonnage Z‑score (pour respecter intervalle)
        self._last_sample_time: Optional[datetime] = None
        # Historique temps de cycle lissé (timestamp, smoothed_value)
        self._cycle_time_smoothed: Deque[Tuple[datetime, float]] = deque(maxlen=5000)
        # Historique horaire (moyenne vitesse par heure) pour détection ralentissement
        self._hourly_avg_speed: Deque[Tuple[datetime, float]] = deque(maxlen=24*30)  # 30 jours
        # Dernier seuil de maintenance franchi (pour éviter répétition)
        self._last_maintenance_threshold = 0
        # Dernière alerte
        self._last_alert_time: Optional[datetime] = None
        self.conv_speed_vs_cycle_ratio = None

    def is_active(self, cache) -> bool:
        """Actif si la machine tourne (I00014 = 1)."""
        running = self._read_bool(cache, self.TAG_MACHINE_RUNNING)
        return running

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _compute_zscore(self, values: List[float], current: float) -> Tuple[Optional[float], Optional[float]]:
        """Retourne (zscore, relative_variation) ou (None, None)."""
        if len(values) < 10:
            return None, None
        mean = np.mean(values)
        std = np.std(values)
        if std < 1e-6:
            return None, None
        z = abs(current - mean) / std
        rel = abs(current - mean) / mean if mean != 0 else 0.0
        return z, rel

    def _linear_trend(self, points: List[Tuple[datetime, float]], x_unit_hours: bool = False) -> Optional[Tuple[float, float, float]]:
        """
        points: list of (timestamp, value)
        Retourne (slope_per_day, intercept, p_value) si significatif, sinon None.
        Si x_unit_hours=True, slope est en unité/heure.
        """
        if len(points) < 5:
            return None
        x = [(p[0] - points[0][0]).total_seconds() / 3600.0 for p in points]  # heures
        y = [p[1] for p in points]
        try:
            slope, intercept, r, p_value, _ = stats.linregress(x, y)
            # Convertir pente en par jour (24h)
            slope_per_day = slope * 24.0
            return slope_per_day, intercept, p_value
        except:
            return None

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter l'historique global des tags
        tags = [self.TAG_SPEED, self.TAG_CYCLE_TIME, self.TAG_HOURS_REAL,
                self.TAG_HOURS_INT, self.TAG_NEED_SERVICE, self.TAG_MACHINE_RUNNING,
                self.TAG_SPEED_SETPOINT]
        for tag in tags:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Lectures des valeurs principales
        speed = self._read_float(cache, self.TAG_SPEED)
        cycle_time = self._read_float(cache, self.TAG_CYCLE_TIME)
        hours = self._read_float(cache, self.TAG_HOURS_REAL)
        need_service = self._read_bool(cache, self.TAG_NEED_SERVICE)

        if speed is None or cycle_time is None or hours is None:
            return None

        if cycle_time != 0:
            self.conv_speed_vs_cycle_ratio = speed / cycle_time

        # 3. Échantillonnage pour Z‑score sur vitesse (toutes les 10 secondes)
        if self._last_sample_time is None or (now - self._last_sample_time).total_seconds() >= self.ZSCORE_SAMPLE_INTERVAL_SEC:
            self._speed_history.append((now, speed))
            self._last_sample_time = now
            # Nettoyer historique au-delà de 1 heure
            cutoff = now - timedelta(minutes=self.ZSCORE_WINDOW_MIN)
            while self._speed_history and self._speed_history[0][0] < cutoff:
                self._speed_history.popleft()

        # 4. Détection d'anomalie de vitesse (Z‑score > 2.5 + variation relative >5%)
        speed_values = [v for _, v in self._speed_history]
        if len(speed_values) >= 15:
            z, rel = self._compute_zscore(speed_values, speed)
            if z is not None and rel is not None and z > self.ZSCORE_THRESHOLD and rel > self.ZSCORE_RELATIVE_THRESHOLD:
                severity = "WARNING"
                msg = f"Anomalie vitesse machine : {speed:.1f} cycles/min, Z={z:.2f}, écart rel={rel*100:.1f}%"
                if self._can_emit_alert():
                    self._last_alert_time = now
                    return self._build_result(severity, msg, value=speed, context={"zscore": z, "rel_variation": rel})

        # 5. Détection de durée de cycle croissante (R00292)
        # Lisser sur 10 minutes (moyenne mobile)
        cycle_window = [ct for ts, ct in self._cycle_time_smoothed if ts >= now - timedelta(minutes=self.CYCLE_TIME_WINDOW_MIN)]
        cycle_window.append((now, cycle_time))
        # Garder seulement les points dans la fenêtre
        self._cycle_time_smoothed.append((now, cycle_time))
        # Récupérer les points lissés sur la dernière fenêtre
        if len(cycle_window) >= 5:
            smoothed_cycle = np.mean([c for _, c in cycle_window[-self.CYCLE_TIME_WINDOW_MIN:]])
            # Stocker la valeur lissée avec timestamp (pour régression)
            # On utilise déjà cycle_window, mais pour la tendance il faut des points espacés
            # On va conserver un historique des valeurs lissées sur 24h
            if not hasattr(self, '_cycle_lissed_history'):
                self._cycle_lissed_history = deque(maxlen=24*6)  # un point toutes les 10 min environ
            self._cycle_lissed_history.append((now, smoothed_cycle))
            # Régression sur 24h glissant
            cutoff_trend = now - timedelta(days=self.CYCLE_TIME_TREND_DAYS)
            trend_points = [(ts, val) for ts, val in self._cycle_lissed_history if ts >= cutoff_trend]
            if len(trend_points) >= self.MIN_CYCLE_POINTS:
                trend = self._linear_trend(trend_points)
                if trend is not None:
                    slope_per_day, _, p_value = trend
                    if p_value < 0.05 and slope_per_day > 0:
                        # Vérifier augmentation relative par rapport à la moyenne
                        mean_cycle = np.mean([v for _, v in trend_points])
                        rel_increase = slope_per_day * self.CYCLE_TIME_TREND_DAYS / mean_cycle
                        if rel_increase * 100 > self.CYCLE_TIME_SLOPE_THRESHOLD:
                            severity = "WARNING"
                            msg = (f"Temps de cycle croissant : +{slope_per_day:.2f} ms/jour "
                                   f"({rel_increase*100:.2f}% augmentation sur 24h)")
                            if self._can_emit_alert():
                                self._last_alert_time = now
                                return self._build_result(severity, msg, value=slope_per_day)

        # 6. Ralentissement progressif (régression sur R00303 sur 7 jours)
        # On enregistre une moyenne par heure
        current_hour = now.replace(minute=0, second=0, microsecond=0)
        # Vérifier si on a déjà une entrée pour cette heure
        if not hasattr(self, '_last_hour_recorded') or self._last_hour_recorded < current_hour:
            self._last_hour_recorded = current_hour
            # Calculer la vitesse moyenne sur la dernière heure
            speed_last_hour = [v for ts, v in self._speed_history if ts >= current_hour]
            if speed_last_hour:
                avg_speed = np.mean(speed_last_hour)
                self._hourly_avg_speed.append((current_hour, avg_speed))
                # Nettoyer anciennes entrées (>7 jours)
                cutoff_hour = now - timedelta(days=self.SLOWDOWN_WINDOW_DAYS)
                while self._hourly_avg_speed and self._hourly_avg_speed[0][0] < cutoff_hour:
                    self._hourly_avg_speed.popleft()

        # Régression sur les moyennes horaires des 7 derniers jours
        if len(self._hourly_avg_speed) >= 24 * 7 * 0.5:  # au moins la moitié des heures
            points = list(self._hourly_avg_speed)
            # Convertir en jours flottants pour pente par jour
            x = [(p[0] - points[0][0]).total_seconds() / 86400.0 for p in points]
            y = [p[1] for p in points]
            try:
                slope_per_day, _, _, p_value, _ = stats.linregress(x, y)
                if p_value < 0.05 and slope_per_day < self.SLOWDOWN_SLOPE_THRESHOLD:
                    # Vérifier si tendance négative sur au moins 3 jours consécutifs
                    # (on utilise le signe des résidus ou simplement la pente)
                    if not hasattr(self, '_consecutive_slow_days'):
                        self._consecutive_slow_days = 1
                    else:
                        self._consecutive_slow_days += 1
                    if self._consecutive_slow_days >= self.SLOWDOWN_CONSECUTIVE_DAYS:
                        severity = "WARNING"
                        msg = (f"Ralentissement progressif : vitesse moyenne diminue de "
                               f"{abs(slope_per_day):.2f} cycles/min par jour")
                        if self._can_emit_alert():
                            self._last_alert_time = now
                            return self._build_result(severity, msg, value=slope_per_day)
                else:
                    self._consecutive_slow_days = 0
            except:
                pass

        # 7. Maintenance préventive basée sur heures de marche
        if need_service:
            severity = "WARNING"
            msg = "Maintenance préventive Galdi (M02018) – révision moteur principal"
            if self._can_emit_alert():
                self._last_alert_time = now
                return self._build_result(severity, msg, value=1.0)

        # Seuils prédéfinis (5k, 10k, 15k, 20k heures)
        for thresh in self.MAINT_HOURS_THRESHOLDS:
            if hours >= thresh and self._last_maintenance_threshold < thresh:
                self._last_maintenance_threshold = thresh
                severity = "INFO"
                msg = f"Heures de marche : {hours:.0f}h – seuil {thresh}h atteint. Planifier maintenance moteur."
                if self._can_emit_alert():
                    self._last_alert_time = now
                    return self._build_result(severity, msg, value=hours)

        return None

    def _build_result(self, severity: str, message: str, value: float = 0.0, context: dict = None) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Moteur principal",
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
        msg = "Le moteur principal du convoyeur semble en surcharge. Vérifier la charge."
        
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