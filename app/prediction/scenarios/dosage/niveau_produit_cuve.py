"""
app/prediction/scenarios/dosage/niveau_produit_cuve.py

Scénario Niv3 (dérive silencieuse) : Surveillance niveau cuve produit

Calcule la consommation produit à partir des volumes doseurs et estime
le temps restant avant d'atteindre le seuil d'alarme basse (low level).
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional, Tuple

from app.prediction.base_scenario import BaseScenario, PredictionResult


class NiveauProduitCuve(BaseScenario):
    scenario_nom = "niveau_produit_cuve"
    module = "dosage"
    panne_cible = "Niveau bas cuve produit"
    niveau = "Niv3"  # dérive silencieuse, pas d'alarme PLC immédiate

    # Tags PLC
    TAG_LEVEL = "R01012"          # niveau actuel (%)
    TAG_ALARM_THRESHOLD = "R01016"  # seuil alarme low level (%)
    TAG_DOSER_VOL1_L1 = "R00470"  # volume doseur 1 L1
    TAG_DOSER_VOL2_L1 = "R00471"  # volume doseur 2 L1
    TAG_DOSER_VOL2_L2 = "R00475"  # volume doseur 2 L2
    TAG_DOSER_VOL3_L2 = "R00476"  # volume doseur 3 L2
    TAG_ALARM_LOW_LEVEL = "M01107"  # alarme déjà active (bool)
    TAG_ALARM_LOW_LEVEL_PENDING = "M01108"  # signal seuil atteint
    TAG_SENSOR_ACTIVE = "M01802"  # sonde analogique active
    TAG_SPEED = "R00303"          # vitesse machine (pour fallback)

    # Capacité de la cuve (litres) - constante à ajuster selon machine
    TANK_CAPACITY_LITERS = 800.0   # valeur par défaut, à régler

    # Fenêtre de consommation (minutes)
    CONSUMPTION_WINDOW_MINUTES = 3

    # Seuils de temps restant (minutes)
    CRITICAL_MINUTES = 8
    WARNING_MINUTES = 20

    # Anti-spam (minutes)
    ALERT_COOLDOWN_MINUTES = 5

    # Volume minimum pour considérer la consommation (litres/min)
    MIN_CONSUMPTION_L_MIN = 0.01

    # Temps maximum estimé (minutes)
    MAX_TIME_MINUTES = 180

    def __init__(self):
        super().__init__()
        # Historique des volumes totaux par cycle (timestamp, volume_total_cycle)
        self._volume_history: Deque[Tuple[datetime, float]] = deque(maxlen=500)
        # Horodatage de la dernière alerte émise (anti-spam)
        self._last_alert_time: Optional[datetime] = None
        self._level_history: Deque[Tuple[datetime, float]] = deque(maxlen=500)
        self.cuve_level_current = None
        self.cuve_level_slope = None

    def is_active(self, cache) -> bool:
        """
        Conditions d'activation :
        - Sonde analogique active (M01802 = 1)
        - Machine en production (M00175 = 1)
        - Pas d'alarme low level déjà active (sinon c'est trop tard)
        """
        sensor = self._read_bool(cache, self.TAG_SENSOR_ACTIVE)
        prod = self._read_bool(cache, "M00175")
        alarm_active = self._read_bool(cache, self.TAG_ALARM_LOW_LEVEL) or \
                       self._read_bool(cache, self.TAG_ALARM_LOW_LEVEL_PENDING)
        return sensor and prod and not alarm_active

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        """Alimente l'historique des tags bruts pour le modèle global."""
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _compute_consumption(self, now: datetime) -> Optional[float]:
        """
        Calcule la consommation en litres par minute sur la fenêtre définie.
        Retourne None si pas assez de données ou consommation nulle.
        """
        if len(self._volume_history) < 2:
            return None

        cutoff = now - timedelta(minutes=self.CONSUMPTION_WINDOW_MINUTES)
        # On prend tous les points après cutoff
        relevant = [(ts, vol) for ts, vol in self._volume_history if ts >= cutoff]
        if len(relevant) < 2:
            return None

        # Volume total consommé = différence entre premier et dernier volume
        first_vol = relevant[0][1]
        last_vol = relevant[-1][1]
        consumed = last_vol - first_vol
        if consumed <= 0:
            return None

        # Durée entre premier et dernier point (en minutes)
        duration_min = (relevant[-1][0] - relevant[0][0]).total_seconds() / 60.0
        if duration_min <= 0:
            return None

        consumption_l_per_min = consumed / duration_min
        return consumption_l_per_min

    def _read_volume_total(self, cache) -> Optional[float]:
        """
        Lit les 4 volumes doseurs et retourne la somme (en litres).
        Si un volume manque, retourne None.
        """
        v1 = self._read_float(cache, self.TAG_DOSER_VOL1_L1)
        v2 = self._read_float(cache, self.TAG_DOSER_VOL2_L1)
        v3 = self._read_float(cache, self.TAG_DOSER_VOL2_L2)
        v4 = self._read_float(cache, self.TAG_DOSER_VOL3_L2)
        if v1 is None or v2 is None or v3 is None or v4 is None:
            return None
        return v1 + v2 + v3 + v4

    def _get_level_and_threshold(self, cache) -> Tuple[Optional[float], Optional[float]]:
        """Lit le niveau actuel et le seuil d'alarme."""
        level = self._read_float(cache, self.TAG_LEVEL)
        threshold = self._read_float(cache, self.TAG_ALARM_THRESHOLD)
        return level, threshold

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed_min = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed_min >= self.ALERT_COOLDOWN_MINUTES

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter l'historique des tags bruts
        for tag in [self.TAG_LEVEL, self.TAG_ALARM_THRESHOLD,
                    self.TAG_DOSER_VOL1_L1, self.TAG_DOSER_VOL2_L1,
                    self.TAG_DOSER_VOL2_L2, self.TAG_DOSER_VOL3_L2,
                    self.TAG_ALARM_LOW_LEVEL, self.TAG_ALARM_LOW_LEVEL_PENDING,
                    self.TAG_SENSOR_ACTIVE, self.TAG_SPEED]:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Lecture des niveaux
        level, threshold = self._get_level_and_threshold(cache)
        if level is None or threshold is None:
            self._logger.debug("Niveau ou seuil manquant")
            return None

        self.cuve_level_current = level

        # 3. Si niveau déjà sous le seuil, inutile de calculer (déjà critique)
        if level <= threshold:
            self._logger.debug(f"Niveau ({level:.1f}%) déjà sous seuil ({threshold:.1f}%)")
            return None

        # 4. Lecture volume total par cycle
        total_vol = self._read_volume_total(cache)
        if total_vol is None or total_vol <= 0:
            self._logger.debug("Volume doseur total nul ou manquant")
            return None

        # 5. Mise à jour historique des volumes (on stocke le volume total cumulé supposé)
        # Pour calculer la consommation, on a besoin d'une grandeur qui augmente.
        # On peut stocker le volume total cumulé depuis le début. On utilise une variable d'instance.
        if not hasattr(self, '_cumulative_volume'):
            self._cumulative_volume = 0.0
        self._cumulative_volume += total_vol
        self._volume_history.append((now, self._cumulative_volume))
        self._level_history.append((now, level))

        # 6. Calcul consommation (litres/minute)
        consumption = self._compute_consumption(now)
        if consumption is None or consumption <= self.MIN_CONSUMPTION_L_MIN:
            self._logger.debug("Consommation nulle ou insuffisante")
            return None

        if len(self._level_history) >= 2:
            x = [(ts - self._level_history[0][0]).total_seconds() / 60.0 for ts, _ in self._level_history]
            y = [val for _, val in self._level_history]
            try:
                from scipy import stats
                slope, _, _, _, _ = stats.linregress(x, y)
                self.cuve_level_slope = slope
            except Exception:
                self.cuve_level_slope = None

        # 7. Volume disponible avant seuil (litres)
        level_diff_pct = level - threshold
        if level_diff_pct <= 0:
            # déjà sous seuil, normalement on a déjà filtré plus tôt
            return None
        remaining_volume_l = (level_diff_pct / 100.0) * self.TANK_CAPACITY_LITERS

        if remaining_volume_l <= 0:
            time_remaining_min = 0.0
        else:
            time_remaining_min = remaining_volume_l / consumption

        # Limiter à MAX_TIME_MINUTES
        time_remaining_min = min(time_remaining_min, self.MAX_TIME_MINUTES)

        # 8. Déterminer la sévérité
        if time_remaining_min < self.CRITICAL_MINUTES:
            severity = "CRITICAL"
        elif time_remaining_min < self.WARNING_MINUTES:
            severity = "WARNING"
        else:
            # Pas d'alerte si plus de 20 minutes
            return None

        # 9. Anti-spam
        if not self._can_emit_alert():
            self._logger.debug("Alerte bloquée par cooldown")
            return None
        self._last_alert_time = now

        # 10. Construire le message
        message = (f"⚠️ NIVEAU CUVE : {level:.1f}% (seuil {threshold:.1f}%) | "
                   f"Conso: {consumption:.2f} L/min | "
                   f"Volume restant: {remaining_volume_l:.1f} L | "
                   f"Autonomie: {time_remaining_min:.0f} min")

        # 11. Retourner un PredictionResult
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Cuve produit",
            niveau=self.niveau,
            severite=severity,
            valeur_actuelle=time_remaining_min,
            valeur_normale=float(self.WARNING_MINUTES),
            tendance=0.0,
            temps_restant_min=time_remaining_min,
            message=message,
            timestamp=now,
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
        msg = "La cuve produit descend rapidement. Stock estimé pour {X} min de production."
        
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