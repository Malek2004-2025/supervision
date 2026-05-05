"""
app/prediction/scenarios/soudure_sommet/usure_sonotrode.py

Scénario Niv3 (dérive silencieuse) : Détection d'usure de la sonotrode par
analyse de dérive de l'énergie de soudage (R04919 / R04969).
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class UsureSonotrode(BaseScenario):
    scenario_nom = "usure_sonotrode"
    module = "soudure_sommet"
    panne_cible = "Usure sonotrode"
    niveau = "Niv3"

    # Tags PLC
    TAG_ENERGY_L1 = "R04919"      # Énergie soudure L1 (J)
    TAG_ENERGY_L2 = "R04969"      # Énergie soudure L2 (J)
    TAG_WELD_ACTIVE_L1 = "M04006" # Soudage L1 actif
    TAG_WELD_ACTIVE_L2 = "M04016" # Soudage L2 actif
    TAG_POWER_LEVEL_L1 = "R04931" # Niveau puissance L1 (optionnel)
    TAG_POWER_LEVEL_L2 = "R04981" # Niveau puissance L2 (optionnel)
    TAG_RUN = "M00175"            # Machine en production
    TAG_CIP = "M01504"            # CIP actif
    TAG_STERIL_OFF = "M01239"     # Stérilisation OFF (0 = désactivée)

    # Paramètres d'apprentissage
    LEARNING_WINDOW_HOURS = 48     # Fenêtre d'apprentissage (heures)
    MIN_LEARNING_SAMPLES = 500     # Nombre minimal de points pour baseline
    CONFIRMATION_WINDOW_MIN = 20   # Fenêtre glissante pour moyenne Z-score (minutes)
    ZSCORE_WARNING = 3.0
    ZSCORE_CRITICAL = 5.0

    # Anti-spam (minutes par ligne)
    ALERT_COOLDOWN_MIN = 30

    # Seuil d'usure estimée (écart-type)
    WEAR_ESTIMATE_FACTOR = 0.2     # 1 écart-type = 20% d'usure (ajustable)

    def __init__(self):
        super().__init__()
        # Historique des énergies par ligne (timestamp, valeur)
        self._energy_history: Dict[str, Deque[Tuple[datetime, float]]] = {
            "L1": deque(maxlen=5000),
            "L2": deque(maxlen=5000),
        }
        self._power_history: Dict[str, Deque[Tuple[datetime, float]]] = {
            "L1": deque(maxlen=5000),
            "L2": deque(maxlen=5000),
        }
        # Fenêtre des Z-scores récents pour confirmation
        self._zscore_window: Dict[str, Deque[float]] = {
            "L1": deque(maxlen=200),
            "L2": deque(maxlen=200),
        }
        # Stats apprises (moyenne, écart-type)
        self._learned_mean: Dict[str, float] = {"L1": 0.0, "L2": 0.0}
        self._learned_std: Dict[str, float] = {"L1": 0.0, "L2": 0.0}
        self._learning_done: Dict[str, bool] = {"L1": False, "L2": False}
        # Dernier timestamp d'alerte
        self._last_alert: Dict[str, Optional[datetime]] = {"L1": None, "L2": None}
        # Dernier état des signaux de soudage actif (pour éviter d'ajouter à chaque cycle)
        self._last_weld_active = {"L1": False, "L2": False}
        self.sonotrode_energy_l1_slope = None
        self.sonotrode_energy_l2_slope = None
        self.sonotrode_power_l1_mean = None
        self.sonotrode_power_l2_mean = None

    def is_active(self, cache) -> bool:
        """Conditions : production active, CIP inactif, stérilisation inactive."""
        run = self._read_bool(cache, self.TAG_RUN)
        cip = self._read_bool(cache, self.TAG_CIP)
        steril = self._read_bool(cache, self.TAG_STERIL_OFF)
        return run and not cip and not steril

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self, line: str) -> bool:
        last = self._last_alert.get(line)
        if last is None:
            return True
        elapsed = (datetime.now() - last).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _update_alert_time(self, line: str) -> None:
        self._last_alert[line] = datetime.now()

    def _compute_wear_percent(self, zscore: float) -> float:
        """
        Convertit un Z-score en pourcentage d'usure estimée.
        Par défaut, Z=3 → 60% d'usure, Z=5 → 100% (ajustable).
        """
        # On suppose que Z=5 correspond à 100% d'usure.
        # Relation linéaire: wear = min(100, (zscore / 5) * 100)
        return min(100.0, (zscore / 5.0) * 100.0)

    def _compute_slope(self, history: Deque[Tuple[datetime, float]]) -> Optional[float]:
        if len(history) < 5:
            return None
        points = list(history)
        x = [(ts - points[0][0]).total_seconds() / 3600.0 for ts, _ in points]
        y = [val for _, val in points]
        try:
            slope, _, _, _, _ = stats.linregress(x, y)
            return slope
        except Exception:
            return None

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter l'historique global des tags
        tags = [self.TAG_ENERGY_L1, self.TAG_ENERGY_L2, self.TAG_WELD_ACTIVE_L1,
                self.TAG_WELD_ACTIVE_L2, self.TAG_POWER_LEVEL_L1, self.TAG_POWER_LEVEL_L2,
                self.TAG_RUN, self.TAG_CIP, self.TAG_STERIL_OFF]
        for tag in tags:
            self._feed_tag_history(cache, tag_history, tag)

        best_alert = None
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        for line, energy_tag, active_tag, power_tag in [
            ("L1", self.TAG_ENERGY_L1, self.TAG_WELD_ACTIVE_L1, self.TAG_POWER_LEVEL_L1),
            ("L2", self.TAG_ENERGY_L2, self.TAG_WELD_ACTIVE_L2, self.TAG_POWER_LEVEL_L2),
        ]:
            # 2. Vérifier si le soudage est actif (front montant ou état haut)
            active = self._read_bool(cache, active_tag)
            if active is None:
                continue

            # Enregistrer l'énergie uniquement lorsque le soudage est actif
            if active:
                energy = self._read_float(cache, energy_tag)
                power = self._read_float(cache, power_tag)
                if energy is not None:
                    self._energy_history[line].append((now, energy))
                    # Nettoyer l'historique au-delà de LEARNING_WINDOW_HOURS
                    cutoff = now - timedelta(hours=self.LEARNING_WINDOW_HOURS)
                    while self._energy_history[line] and self._energy_history[line][0][0] < cutoff:
                        self._energy_history[line].popleft()
                if power is not None:
                    self._power_history[line].append((now, power))
                    cutoff = now - timedelta(hours=self.LEARNING_WINDOW_HOURS)
                    while self._power_history[line] and self._power_history[line][0][0] < cutoff:
                        self._power_history[line].popleft()

            energy_slope = self._compute_slope(self._energy_history[line])
            if line == "L1":
                self.sonotrode_energy_l1_slope = energy_slope
                if self._power_history[line]:
                    self.sonotrode_power_l1_mean = float(np.mean([val for _, val in self._power_history[line]]))
            else:
                self.sonotrode_energy_l2_slope = energy_slope
                if self._power_history[line]:
                    self.sonotrode_power_l2_mean = float(np.mean([val for _, val in self._power_history[line]]))

            # 3. Phase d'apprentissage
            if not self._learning_done[line]:
                recent = [val for _, val in self._energy_history[line]]
                if len(recent) >= self.MIN_LEARNING_SAMPLES:
                    self._learned_mean[line] = np.mean(recent)
                    self._learned_std[line] = np.std(recent)
                    self._learning_done[line] = True
                    self._logger.info(f"Sonotrode {line} apprise: mean={self._learned_mean[line]:.2f}J, std={self._learned_std[line]:.2f}J")
                else:
                    continue  # Pas assez de données, on ne fait pas d'analyse

            # 4. Analyse seulement si on a une nouvelle mesure (quand active devient True)
            # Pour éviter de multiples ajouts pendant le même cycle, on détecte front montant.
            if active and not self._last_weld_active[line]:
                # Nouveau cycle de soudage, on prend l'énergie
                energy = self._read_float(cache, energy_tag)
                if energy is None:
                    continue

                # Calcul du Z-score instantané
                if self._learned_std[line] < 0.01:
                    continue
                zscore = (energy - self._learned_mean[line]) / self._learned_std[line]
                self._zscore_window[line].append(zscore)

                # Garder seulement les 20 dernières minutes de Z-scores
                cutoff_z = now - timedelta(minutes=self.CONFIRMATION_WINDOW_MIN)
                # Les timestamps des Z-scores ne sont pas stockés séparément, on suppose
                # qu'on ajoute un Z-score à chaque cycle. On peut estimer que la cadence
                # est suffisante pour que les 20 dernières minutes correspondent aux
                # quelques dizaines de cycles. On va utiliser une taille max.
                # Pour simplifier, on réduit la fenêtre à un nombre fixe de points.
                # On garde seulement les derniers 50 points (sécurité).
                if len(self._zscore_window[line]) > 50:
                    self._zscore_window[line] = deque(list(self._zscore_window[line])[-50:], maxlen=200)

                # Vérifier le nombre de points suffisant pour la confirmation
                if len(self._zscore_window[line]) < 5:
                    continue

                # Moyenne des Z-scores sur la fenêtre (confirmation)
                zscore_avg = np.mean(list(self._zscore_window[line]))

                # Déterminer sévérité
                severity = None
                if zscore_avg >= self.ZSCORE_CRITICAL:
                    severity = "CRITICAL"
                elif zscore_avg >= self.ZSCORE_WARNING:
                    severity = "WARNING"
                else:
                    continue

                # Anti-spam
                if not self._can_emit_alert(line):
                    continue
                self._update_alert_time(line)

                # Estimation d'usure (%)
                wear = self._compute_wear_percent(zscore_avg)

                # Valeurs de contexte
                power_val = power if power is not None else 0.0
                learning_points = len(self._energy_history[line])

                # Message d'alerte
                msg = (f"⚠️ SONOTRODE {line} : énergie={energy:.1f}J (normale {self._learned_mean[line]:.1f}±{self._learned_std[line]:.2f}J) | "
                       f"Z-score moyen={zscore_avg:.2f} | usure estimée {wear:.0f}% | puissance {power_val:.0f}%")

                result = PredictionResult(
                    scenario_nom=self.scenario_nom,
                    module=self.module,
                    panne_cible=self.panne_cible,
                    composant=f"Sonotrode {line}",
                    niveau=self.niveau,
                    severite=severity,
                    valeur_actuelle=energy,
                    valeur_normale=self._learned_mean[line],
                    tendance=zscore_avg,  # utilisé comme proxy de tendance
                    temps_restant_min=None,
                    message=msg[:500],
                    timestamp=now
                )

                if best_alert is None or severity_rank[severity] > severity_rank[best_alert.severite]:
                    best_alert = result

            # Mémoriser l'état actuel pour détection front montant au prochain cycle
            self._last_weld_active[line] = active

        return best_alert

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "La sonotrode ultrasonique {L} consomme plus d'énergie qu'habituellement. Usure progressive."
        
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