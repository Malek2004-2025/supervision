"""
app/prediction/scenarios/convoyeur/derive_rail_inferieur.py

Scénario Niv1 (arrêt complet) : Détection de dérive du rail inférieur
par analyse de tendance de la position (R08160).
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class DeriveRailInferieur(BaseScenario):
    scenario_nom = "derive_rail_inferieur"
    module = "convoyeur"
    panne_cible = "Dérive rail inférieur"
    niveau = "Niv1"

    # Tags PLC
    TAG_RAIL_POS = "R08160"        # Position actuelle rail (mm)
    TAG_SETPOINT = "R00720"        # Position cible (mm)
    TAG_LIMIT_LOW = "R00148"       # Limite basse alarme (mm)
    TAG_LIMIT_HIGH = "R00150"      # Limite haute alarme (mm)
    TAG_RUN = "M00175"             # Machine en production
    TAG_CIP = "M01504"             # CIP actif (1 = en nettoyage)
    TAG_RAIL_ALARM = "M00764"      # Alarme rail déjà active
    TAG_RAIL_OK = "M00771"         # Rail OK (optionnel)
    TAG_RAIL_TOO_HIGH = "M00768"   # Rail trop haut
    TAG_RAIL_TOO_LOW = "M00769"    # Rail trop bas

    # Paramètres
    SAMPLE_INTERVAL_SEC = 60       # Lecture toutes les 60 secondes
    HISTORY_MAX_MINUTES = 120      # 2 heures d'historique
    MIN_POINTS_FOR_REGRESSION = 30  # Minimum 30 points valides
    R2_THRESHOLD = 0.65            # R² minimal pour considérer la tendance linéaire
    MIN_SLOPE_MM_PER_MIN = 0.008   # Seuil minimal de pente (bruit)
    TIME_MAX_MIN = 120             # Ne pas prédire au-delà de 120 min
    TIME_MIN_MIN = 5               # En dessous, trop tard (déjà critique)
    WARNING_TIME_MIN = 20          # < 20 min → CRITICAL, sinon WARNING
    ALERT_COOLDOWN_MIN = 60        # Anti-spam : 1 alerte par heure max

    def __init__(self):
        super().__init__()
        # Historique des mesures : list of (timestamp, position_mm, setpoint_mm)
        self._history: Deque[Tuple[datetime, float, float]] = deque(maxlen=500)
        # État précédent de l'alarme rail pour détection de transition
        self._last_alarm_state = False
        # Dernière alerte émise (timestamp)
        self._last_alert_time: Optional[datetime] = None
        # Dernier timestamp de calcul (pour respecter l'intervalle)
        self._last_compute_time: Optional[datetime] = None
        self.rail_position_vs_setpoint = None
        self.rail_position_slope = None
        # Feature ML
        self.temps_restant_rail = None

    def is_active(self, cache) -> bool:
        """
        Conditions d'activation :
        - Machine en production (M00175 = 1)
        - Pas en mode CIP (M01504 = 0)
        - Pas déjà en alarme rail (M00764 = 0)
        """
        run = self._read_bool(cache, self.TAG_RUN)
        if not run:
            return False
        cip = self._read_bool(cache, self.TAG_CIP)
        if cip:
            return False
        alarm = self._read_bool(cache, self.TAG_RAIL_ALARM)
        if alarm:
            return False
        return True

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        """Alimente l'historique des tags bruts (fenêtre 24h)."""
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_sample(self, now: datetime) -> bool:
        """Respecte l'intervalle d'échantillonnage pour ne pas surcharger."""
        if self._last_compute_time is None:
            return True
        return (now - self._last_compute_time).total_seconds() >= self.SAMPLE_INTERVAL_SEC

    def _can_emit_alert(self) -> bool:
        """Anti-spam : une alerte toutes les ALERT_COOLDOWN_MIN minutes."""
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter l'historique global des tags
        for tag in [self.TAG_RAIL_POS, self.TAG_SETPOINT,
                    self.TAG_LIMIT_LOW, self.TAG_LIMIT_HIGH,
                    self.TAG_RUN, self.TAG_CIP, self.TAG_RAIL_ALARM,
                    self.TAG_RAIL_OK, self.TAG_RAIL_TOO_HIGH, self.TAG_RAIL_TOO_LOW]:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Vérifier si l'alarme rail vient de passer à 1 → reset historique
        current_alarm = self._read_bool(cache, self.TAG_RAIL_ALARM)
        if current_alarm and not self._last_alarm_state:
            # Alarme fraîchement active : on vide l'historique
            self._history.clear()
            self._logger.info("Alarme rail activée → historique vidé")
        self._last_alarm_state = current_alarm

        # 3. Si alarme déjà active, on ne fait rien
        if current_alarm:
            return None

        # 4. Respect de l'intervalle d'échantillonnage
        if not self._can_sample(now):
            return None
        self._last_compute_time = now

        # 5. Lecture des valeurs
        pos = self._read_float(cache, self.TAG_RAIL_POS)
        setpoint = self._read_float(cache, self.TAG_SETPOINT)
        limit_low = self._read_float(cache, self.TAG_LIMIT_LOW)
        limit_high = self._read_float(cache, self.TAG_LIMIT_HIGH)

        if any(v is None for v in [pos, setpoint, limit_low, limit_high]):
            self._logger.debug("Un ou plusieurs tags essentiels manquants")
            return None

        self.rail_position_vs_setpoint = pos - setpoint

        # 6. Stocker le point dans l'historique
        self._history.append((now, pos, setpoint))

        # 7. Nettoyer les points trop anciens (> HISTORY_MAX_MINUTES)
        cutoff = now - timedelta(minutes=self.HISTORY_MAX_MINUTES)
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

        # 8. Vérifier nombre suffisant de points
        if len(self._history) < self.MIN_POINTS_FOR_REGRESSION:
            self._logger.debug(f"Pas assez de points ({len(self._history)}/{self.MIN_POINTS_FOR_REGRESSION})")
            return None

        # 9. Extraire les séries temporelles pour régression
        timestamps = [ts for ts, _, _ in self._history]
        positions = [p for _, p, _ in self._history]
        setpoints = [s for _, _, s in self._history]

        # Convertir les timestamps en minutes depuis le premier point
        t0 = timestamps[0]
        x = [(ts - t0).total_seconds() / 60.0 for ts in timestamps]  # minutes
        y = positions

        # 10. Régression linéaire
        try:
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            r2 = r_value ** 2
            self.rail_position_slope = slope
        except Exception as e:
            self._logger.warning(f"Régression échouée: {e}")
            return None

        # 11. Filtrer selon R² et pente minimale
        if r2 < self.R2_THRESHOLD:
            self._logger.debug(f"R² trop faible ({r2:.3f} < {self.R2_THRESHOLD})")
            return None
        if abs(slope) < self.MIN_SLOPE_MM_PER_MIN:
            self._logger.debug(f"Pente trop faible ({slope:.5f} mm/min)")
            return None

        # 12. Calcul de l'écart moyen par rapport à la consigne
        errors = [pos - sp for pos, sp in zip(positions, setpoints)]
        mean_error = sum(errors) / len(errors)

        # 13. Déterminer direction et temps restant
        direction = "UP" if slope > 0 else "DOWN"
        if direction == "UP":
            distance = limit_high - pos
            marge = distance
        else:
            distance = pos - limit_low
            marge = distance

        if marge <= 0:
            time_to_limit = 0.0
        else:
            time_to_limit = marge / abs(slope)  # minutes

        self.temps_restant_rail = time_to_limit

        # 14. Filtrer les prédictions trop lointaines ou trop courtes
        if time_to_limit > self.TIME_MAX_MIN:
            self._logger.debug(f"Temps prédit trop long ({time_to_limit:.0f} min) > {self.TIME_MAX_MIN}")
            return None
        if time_to_limit < self.TIME_MIN_MIN:
            self._logger.debug(f"Temps prédit trop court ({time_to_limit:.0f} min) < {self.TIME_MIN_MIN}")
            return None

        # 15. Déterminer sévérité
        severity = "CRITICAL" if time_to_limit < self.WARNING_TIME_MIN else "WARNING"

        # 16. Anti-spam
        if not self._can_emit_alert():
            return None
        self._last_alert_time = now

        # 17. Construire le message
        message = (f"⚠️ DÉRIVE RAIL INFÉRIEUR - Direction {direction} | "
                   f"Position={pos:.1f}mm (cible {setpoint:.1f}mm) | "
                   f"Pente={slope:.4f}mm/min | R²={r2:.2f} | "
                   f"Marge={marge:.1f}mm | Temps restant={time_to_limit:.0f}min")
        if mean_error != 0:
            message += f" | Écart consigne moyen={mean_error:.2f}mm"

        # 18. Retourner le résultat
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Rail inférieur",
            niveau=self.niveau,
            severite=severity,
            valeur_actuelle=pos,
            valeur_normale=setpoint,
            tendance=slope,
            temps_restant_min=time_to_limit,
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
        msg = "Le rail inférieur du convoyeur s'écarte de sa position normale."
        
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