"""
app/prediction/scenarios/infrastructure/water_chiller.py

Scénario Niv3 (dérive silencieuse) : Water chiller refroidissement.

Détecte les micro-coupures de I00040, la perte progressive d'efficacité
par corrélation avec les températures des têtes de soudage, et anticipe
les alarmes de surchauffe.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional, Tuple

from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class WaterChiller(BaseScenario):
    scenario_nom = "water_chiller"
    module = "infrastructure"
    panne_cible = "Défaut water chiller"
    niveau = "Niv3"

    # Tags PLC
    TAG_CHILLER_STATUS = "I00040"       # 1 = OK, 0 = arrêt/défaut
    TAG_ENABLE_CHILLER = "M01810"       # Enable water chiller
    TAG_START_HEATERS = "M00200"        # Start heaters (contexte production)
    TAG_PRODUCTION = "M00175"           # Machine en production
    TAG_PID_TOP = "R00309"              # Sortie PID top heaters (0-100%)
    TAG_TEMP_TOP = "R00361"             # Température réelle top heaters (°C)
    TAG_TEMP_BOTTOM = "R00360"          # Température réelle bottom heaters
    TAG_PID_BOTTOM = "R00308"
    TAG_ALARM_TOP = "M00821"            # Alarme surchauffe top
    TAG_ALARM_BOTTOM = "M00820"         # Alarme surchauffe bottom
    TAG_SPEED = "R00303"                # Vitesse machine

    # Paramètres
    MICRO_CUTOFF_WINDOW_MIN = 60        # Fenêtre pour compter micro-coupures
    MICRO_CUTOFF_ALERT = 1              # 1 micro-coupure suffit (anormal)
    TEMP_TREND_WINDOW_HOURS = 4         # Fenêtre glissante pour température
    TEMP_TREND_POINTS_MIN = 20
    PID_THRESHOLD_WARNING = 75.0        # % sortie PID → signe de surchauffe
    TEMP_RISE_SLOPE_THRESHOLD = 0.5     # °C par heure minimum pour dérive
    CHILLER_OFF_DELAY_SEC = 2           # Délai avant alerte si I00040=0
    TEMP_MODEL_WINDOW_MIN = 30          # Pour modéliser montée thermique

    # Anti-spam
    ALERT_COOLDOWN_MIN = 30

    def __init__(self):
        super().__init__()
        # Historique des timestamps des micro-coupures (fronts 1→0)
        self._cutoff_timestamps: Deque[datetime] = deque(maxlen=100)
        # État précédent de I00040
        self._last_status = True
        # Timestamp de début de panne (I00040=0)
        self._off_start: Optional[datetime] = None
        # Historique des températures (timestamp, temp_top, pid_top)
        self._temp_history: Deque[Tuple[datetime, float, float]] = deque(maxlen=500)
        # Dernière alerte
        self._last_alert_time: Optional[datetime] = None
        self.chiller_temp_top_slope = None

    def is_active(self, cache) -> bool:
        """Actif si production activée (M00175) et start heaters demandé."""
        prod = self._read_bool(cache, self.TAG_PRODUCTION)
        heaters = self._read_bool(cache, self.TAG_START_HEATERS)
        return prod and heaters

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _count_micro_cutoffs(self, window_min: float) -> int:
        now = datetime.now()
        cutoff = now - timedelta(minutes=window_min)
        return sum(1 for ts in self._cutoff_timestamps if ts >= cutoff)

    def _compute_temp_slope(self, values: list) -> Optional[float]:
        if len(values) < self.TEMP_TREND_POINTS_MIN:
            return None
        x = range(len(values))
        try:
            slope, _, _, _, _ = stats.linregress(x, values)  # pylint: disable=undefined-variable
            return slope
        except:
            return None

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter historique global
        tags = [self.TAG_CHILLER_STATUS, self.TAG_ENABLE_CHILLER, self.TAG_START_HEATERS,
                self.TAG_PRODUCTION, self.TAG_PID_TOP, self.TAG_TEMP_TOP,
                self.TAG_TEMP_BOTTOM, self.TAG_PID_BOTTOM, self.TAG_ALARM_TOP,
                self.TAG_ALARM_BOTTOM, self.TAG_SPEED]
        for tag in tags:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Lecture des valeurs
        chiller_ok = self._read_bool(cache, self.TAG_CHILLER_STATUS)
        enable = self._read_bool(cache, self.TAG_ENABLE_CHILLER)
        if chiller_ok is None or enable is None:
            return None

        # 3. Détection micro-coupures (front 1→0) quand enable=1
        if enable:
            if not chiller_ok and self._last_status:
                # Front descendant : micro-coupure
                self._cutoff_timestamps.append(now)
                self._logger.debug(f"Micro-coupure chiller à {now}")
            # Détection d'une coupure durable
            if not chiller_ok:
                if self._off_start is None:
                    self._off_start = now
                elif (now - self._off_start).total_seconds() >= self.CHILLER_OFF_DELAY_SEC:
                    # Alerte immédiate avant M00955
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        msg = f"Chiller inactif depuis {(now - self._off_start).total_seconds():.1f}s alors que enable=1"
                        return self._build_result("CRITICAL", msg, 0.0)
            else:
                self._off_start = None
        self._last_status = chiller_ok

        # 4. Fréquence micro-coupures
        micro_count = self._count_micro_cutoffs(self.MICRO_CUTOFF_WINDOW_MIN)
        if micro_count >= self.MICRO_CUTOFF_ALERT and enable:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = f"Micro-coupures chiller : {micro_count} en {self.MICRO_CUTOFF_WINDOW_MIN}min"
                return self._build_result("WARNING", msg, float(micro_count))

        # 5. Corrélation avec températures (dérive thermique)
        temp_top = self._read_float(cache, self.TAG_TEMP_TOP)
        pid_top = self._read_float(cache, self.TAG_PID_TOP)
        if temp_top is not None and pid_top is not None:
            self._temp_history.append((now, temp_top, pid_top))

            # Nettoyer historique trop ancien
            cutoff = now - timedelta(hours=self.TEMP_TREND_WINDOW_HOURS)
            while self._temp_history and self._temp_history[0][0] < cutoff:
                self._temp_history.popleft()

            # Régression sur les températures
            if len(self._temp_history) >= self.TEMP_TREND_POINTS_MIN:
                temps = [t for _, t, _ in self._temp_history]
                slope = self._compute_temp_slope(temps)
                self.chiller_temp_top_slope = slope
                if slope is not None and slope > self.TEMP_RISE_SLOPE_THRESHOLD:
                    # Température monte anormalement
                    # Vérifier si chiller est actif (normalement devrait refroidir)
                    if enable and chiller_ok:
                        # Chiller OK mais température monte → perte d'efficacité
                        if self._can_emit_alert():
                            self._last_alert_time = now
                            msg = (f"Efficacité chiller dégradée : température top +{slope:.2f}°C/h "
                                   f"(actuelle {temp_top:.1f}°C) malgré chiller actif")
                            return self._build_result("WARNING", msg, slope)
                # Vérifier PID élevé signe de surchauffe
                avg_pid = sum(p for _, _, p in self._temp_history) / len(self._temp_history)
                if avg_pid > self.PID_THRESHOLD_WARNING and enable and chiller_ok:
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        msg = (f"Surchauffe détectée : PID top moyen {avg_pid:.1f}% "
                               f"(température {temp_top:.1f}°C) → chiller sous-dimensionné")
                        return self._build_result("WARNING", msg, avg_pid)

        # 6. Optionnel : modélisation du délai thermique après perte chiller
        # (non implémenté ici car nécessite apprentissage, peut être enrichi)

        return None

    def _build_result(self, severity: str, message: str, value: float) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Water chiller",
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
        msg = "Le refroidissement eau dérive en température. Risque sur la qualité produit."
        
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