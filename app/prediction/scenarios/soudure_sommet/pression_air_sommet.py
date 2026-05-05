"""
app/prediction/scenarios/soudure_sommet/pression_air_sommet.py

Scénario Niv1 (arrêt complet) : Détection indirecte de baisse de pression d'air
de refroidissement des chaufferettes sommet via les conséquences thermiques.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional

from app.prediction.base_scenario import BaseScenario, PredictionResult


class PressionAirSommet(BaseScenario):
    scenario_nom = "pression_air_sommet"
    module = "soudure_sommet"
    panne_cible = "Pression air refroidissement insuffisante"
    niveau = "Niv1"

    # Tags PLC
    TAG_PRESS_WARNING = "M00941"      # Pression air chaufferettes sommet (warning)
    TAG_PRESS_GENERAL = "I00041"      # Pression air générale (TOR)
    TAG_PRESS_STERIL = "I00032"       # Pression air stéril
    TAG_OVERTEMP_TOP1 = "M00340"      # Overtemperature Top1
    TAG_OVERTEMP_TOP2 = "M00341"      # Overtemperature Top2
    TAG_PID_TOP1 = "R00308"           # PID Top1 (%)
    TAG_PID_TOP2 = "R00309"           # PID Top2 (%)
    TAG_TEMP_TOP1 = "R00360"          # Température Top1 (°C)
    TAG_TEMP_TOP2 = "R00361"          # Température Top2 (°C)
    TAG_SETPOINT_TOP1 = "R00364"      # Consigne Top1
    TAG_SETPOINT_TOP2 = "R00365"      # Consigne Top2
    TAG_HEATERS_ON = "M00200"         # Heaters démarrés
    TAG_RUN = "M00175"                # Machine en production     # Configuration RG21
    TAG_MACHINE_ALARM = "M02120"      # Machine en alarme (pour contexte)

    # Paramètres
    WARNING_PERSISTENT_SEC = 3        # Si M00941=1 pendant >3s → alerte préventive
    OVERFREQ_WINDOW_HOURS = 1         # Fenêtre pour compter overtemperature
    OVERFREQ_WARNING = 3              # >3 overtemps/heure → anomalie
    OVERFREQ_CRITICAL = 6             # >6 → critique
    PID_DROP_WINDOW_MIN = 10          # Fenêtre pour détecter baisse PID
    PID_DROP_THRESHOLD = -10.0        # Baisse >10% en 10 min → suspect
    CORRELATION_WINDOW_MIN = 30       # Pour corrélation M00941 + dérive température
    TEMP_RISE_RATE = 0.5              # °C/min de hausse anormale

    # Anti-spam (minutes)
    ALERT_COOLDOWN_MIN = 30

    def __init__(self):
        super().__init__()
        # Historique des timestamps des passages à 1 de M00941
        self._warning_timestamps: Deque[datetime] = deque(maxlen=500)
        # Historique des overtemperature (M00340, M00341)
        self._overtemp_timestamps: Deque[datetime] = deque(maxlen=500)
        # Historique des PID (timestamp, valeur) pour détection baisse
        self._pid_history: Deque[tuple] = deque(maxlen=200)
        # État précédent de M00941 pour détection front montant
        self._last_warning_state = False
        # Timestamp de début de M00941 persistant
        self._warning_persist_start: Optional[datetime] = None
        # Dernière alerte
        self._last_alert_time: Optional[datetime] = None
        self.sommet_pression_warning_active = None
        self.sommet_overtemp_top1_active = None
        self.sommet_overtemp_top2_active = None

    def is_active(self, cache) -> bool:
        """Actif si machine en production, heaters démarrés, et configuration RG21."""
        run = self._read_bool(cache, self.TAG_RUN)
        heaters = self._read_bool(cache, self.TAG_HEATERS_ON)
        return run and heaters 

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _count_in_window(self, timestamps: Deque, minutes: float) -> int:
        now = datetime.now()
        cutoff = now - timedelta(minutes=minutes)
        return sum(1 for ts in timestamps if ts >= cutoff)

    def _compute_temperature_trend(self, cache, tag_temp: str, minutes: int) -> Optional[float]:
        """
        Calcule la pente de température (°C/min) sur les X dernières minutes.
        Retourne None si pas assez de points.
        """
        # Pour simplifier, on lit l'historique du cache via tag_history? Non, on lit dans notre propre historique.
        # On va plutôt utiliser les appels précédents de _feed_history_from_cache qui alimentent tag_history,
        # mais c'est plus simple de ne pas refaire une régression ici. On se base sur deux points espacés.
        # Version simplifiée : différence entre la valeur actuelle et celle d'il y a X minutes.
        # On utilise get_with_metadata pour récupérer une valeur plus ancienne? Pas simple.
        # On utilise un petit historique interne pour la température.
        if not hasattr(self, '_temp_history_top1'):
            self._temp_history_top1 = deque(maxlen=100)
            self._temp_history_top2 = deque(maxlen=100)
        if tag_temp == self.TAG_TEMP_TOP1:
            hist = self._temp_history_top1
        else:
            hist = self._temp_history_top2
        hist.append((datetime.now(), self._read_float(cache, tag_temp) or 0.0))
        cutoff = datetime.now() - timedelta(minutes=minutes)
        points = [(ts, val) for ts, val in hist if ts >= cutoff]
        if len(points) < 2:
            return None
        # Régression linéaire simple
        x = [(p[0] - points[0][0]).total_seconds() / 60.0 for p in points]
        y = [p[1] for p in points]
        try:
            from scipy import stats
            slope, _, _, _, _ = stats.linregress(x, y)
            return slope
        except:
            return None

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter l'historique global
        tags = [self.TAG_PRESS_WARNING, self.TAG_PRESS_GENERAL, self.TAG_PRESS_STERIL,
                self.TAG_OVERTEMP_TOP1, self.TAG_OVERTEMP_TOP2, self.TAG_PID_TOP1,
                self.TAG_PID_TOP2, self.TAG_TEMP_TOP1, self.TAG_TEMP_TOP2,
                self.TAG_SETPOINT_TOP1, self.TAG_SETPOINT_TOP2, self.TAG_HEATERS_ON,
                self.TAG_RUN, self.TAG_CONFIG_RG21, self.TAG_MACHINE_ALARM]
        for tag in tags:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Détection des événements discrets
        warning = self._read_bool(cache, self.TAG_PRESS_WARNING)
        if warning is None:
            warning = False
        self.sommet_pression_warning_active = 1.0 if warning else 0.0
        # Front montant M00941
        if warning and not self._last_warning_state:
            self._warning_timestamps.append(now)
        # Persistance
        if warning:
            if self._warning_persist_start is None:
                self._warning_persist_start = now
            elif (now - self._warning_persist_start).total_seconds() >= self.WARNING_PERSISTENT_SEC:
                # Alerte préventive
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = f"Pression air refroidissement critique : M00941=1 depuis {self.WARNING_PERSISTENT_SEC}s"
                    return self._build_result("WARNING", msg, 1.0)
        else:
            self._warning_persist_start = None
        self._last_warning_state = warning

        # Overtemperature
        overtemp1 = self._read_bool(cache, self.TAG_OVERTEMP_TOP1)
        overtemp2 = self._read_bool(cache, self.TAG_OVERTEMP_TOP2)
        self.sommet_overtemp_top1_active = 1.0 if overtemp1 else 0.0
        self.sommet_overtemp_top2_active = 1.0 if overtemp2 else 0.0
        if overtemp1 or overtemp2:
            self._overtemp_timestamps.append(now)

        # Fréquence d'overtemperature sur 1h
        over_freq = self._count_in_window(self._overtemp_timestamps, 60)
        if over_freq >= self.OVERFREQ_CRITICAL:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = f"Fréquence anormale d'overtemperature : {over_freq}/h → surchauffe répétée"
                return self._build_result("CRITICAL", msg, over_freq)
        elif over_freq >= self.OVERFREQ_WARNING:
            if self._can_emit_alert():
                self._last_alert_time = now
                msg = f"Surcharge thermique : {over_freq} overtemperature(s)/h"
                return self._build_result("WARNING", msg, over_freq)

        # 3. Corrélation M00941 + dérive température
        temp_top1 = self._read_float(cache, self.TAG_TEMP_TOP1)
        temp_top2 = self._read_float(cache, self.TAG_TEMP_TOP2)
        if warning and temp_top1 is not None and temp_top2 is not None:
            slope1 = self._compute_temperature_trend(cache, self.TAG_TEMP_TOP1, 30)
            slope2 = self._compute_temperature_trend(cache, self.TAG_TEMP_TOP2, 30)
            if (slope1 is not None and slope1 > self.TEMP_RISE_RATE) or \
               (slope2 is not None and slope2 > self.TEMP_RISE_RATE):
                if self._can_emit_alert():
                    self._last_alert_time = now
                    msg = (f"Pression air basse confirmée : M00941=1 ET température en hausse "
                           f"({slope1:.2f}°C/min, {slope2:.2f}°C/min) → surchauffe imminente")
                    return self._build_result("CRITICAL", msg, max(slope1 or 0, slope2 or 0))

        # 4. Détection baisse du PID (refroidissement diminué → PID moins nécessaire ?)
        # Attention : logique inverse ? Si pression basse, refroidissement moins bon, donc température a tendance à monter,
        # le PID devrait baisser sa sortie pour éviter surchauffe (car la consigne est atteinte plus vite ?).
        # En réalité, si refroidissement est insuffisant, la température peut dépasser la consigne, le PID va réduire.
        # Donc une baisse brutale de PID peut être un signe de manque de refroidissement.
        pid1 = self._read_float(cache, self.TAG_PID_TOP1)
        pid2 = self._read_float(cache, self.TAG_PID_TOP2)
        if pid1 is not None:
            self._pid_history.append((now, pid1))
            # Comparer la valeur actuelle avec celle d'il y a 10 minutes
            cutoff = now - timedelta(minutes=self.PID_DROP_WINDOW_MIN)
            old_points = [(ts, val) for ts, val in self._pid_history if ts <= cutoff]
            if old_points:
                old_pid = old_points[-1][1]
                drop = pid1 - old_pid  # négatif si baisse
                if drop < self.PID_DROP_THRESHOLD:
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        msg = f"Baisse brutale PID Top1 : {drop:.1f}% en {self.PID_DROP_WINDOW_MIN}min → refroidissement insuffisant"
                        return self._build_result("WARNING", msg, abs(drop))

        # 5. Fréquence croissante de M00941 (tendance) – déjà partiellement couvert par persistance
        # On peut aussi détecter que le nombre de warnings par heure augmente.
        # Pour simplifier, on compte sur 24h et on compare avec la moyenne précédente.
        # Non implémenté ici pour rester concis, mais possible d'étendre.

        return None

    def _build_result(self, severity: str, message: str, value: float) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Circuit air refroidissement sommet",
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
        msg = "La pression d'air de la soudure sommet est insuffisante. Vérifier l'alimentation air."
        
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