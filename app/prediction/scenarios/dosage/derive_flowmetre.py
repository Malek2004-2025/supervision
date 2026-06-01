"""
app/prediction/scenarios/dosage/derive_flowmetre.py

Scénario Niv1 : Dérive flowmètre dosage

Détection de biais progressif, instabilité et anomalies ponctuelles
des débitmètres de dosage.
"""

from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Deque

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class DeriveFlowmetre(BaseScenario):
    scenario_nom = "derive_flowmetre"
    module = "dosage"
    panne_cible = "Dérive flowmètre"
    niveau = "Niv1"

    # Configuration des doseurs:
    # (start_tag, feedback_tag, counter_tag, consigne_tag, alarm_tag, composant)
    DOSEURS = [
        ("M00411", "I01129", "R00401", "R01420", "M00921", "Flowmètre L1-D1"),
        ("M00412", "I01130", "R00401", "R01421", "M00922", "Flowmètre L1-D2"),
        ("M00416", "I01146", "R00401", "R01425", "M00926", "Flowmètre L2-D2"),
        ("M00417", "I01147", "R00401", "R01426", "M00927", "Flowmètre L2-D3"),
    ]

    # Paramètres ajustables
    HISTORY_SIZE_DELTA = 200          # pour moyenne/écart-type glissants (Z-score)
    WINDOW_VARIANCE = 50              # fenêtre pour calcul variance
    WINDOW_MEAN_TREND = 100           # fenêtre moyenne glissante pour dérive lente
    TREND_REGRESSION_POINTS = 20      # nombre de points pour régression (moyennes ou variances)
    ZSCORE_THRESHOLD = 2.5            # seuil |z| pour anomalie ponctuelle
    ZSCORE_CONSECUTIVE = 3            # dépassements consécutifs pour alerte
    INSTABILITY_RATIO = 2.0           # variance actuelle > 2 * variance initiale
    DERIVE_MARGIN_RATIO = 0.9          # 90% de la marge jusqu'à seuil haut/bas
    CYCLES_WARNING = 1000             # projection < 1000 cycles → alerte
    INTER_DOSEUR_MEDIAN_RATIO = 2.0    # variance > 2 * médiane inter-doseurs

    # Tags supplémentaires
    LIMIT_HIGH_TAG = "R00411"
    LIMIT_LOW_TAG = "R00412"

    HISTORY_WINDOW_SEC = 1800         # 30 min pour tags bruts
    FEATURE_WINDOW_SEC = 86400        # 24h pour features dérivées

    def __init__(self):
        super().__init__()
        # État des fronts start et feedback
        self._last_start_state: Dict[int, bool] = {}
        self._last_feedback_state: Dict[int, bool] = {}
        # Pending: (t_start, consigne)
        self._pending: Dict[int, Optional[Tuple[datetime, float]]] = {}
        # Historique des Δ (écart compteur - consigne) par doseur
        self._deltas: Dict[int, Deque[float]] = {}
        # Timestamps associés
        self._delta_timestamps: Dict[int, Deque[datetime]] = {}
        # Pour Z-score: compteur de dépassements consécutifs
        self._consecutive_exceed: Dict[int, int] = {}
        # Pour variance historique (stockage des variances fenêtrées)
        self._variances: Dict[int, Deque[float]] = {}
        # Pour moyenne glissante historique (dérive lente)
        self._moving_means: Dict[int, Deque[float]] = {}
        self.max_ecart_cycle = None
        self.max_zscore_debitmetre = None
        self.max_variance_glissante = None
        self.ratio_variance_inter_doseurs = None

        for idx in range(len(self.DOSEURS)):
            self._last_start_state[idx] = False
            self._last_feedback_state[idx] = False
            self._pending[idx] = None
            self._deltas[idx] = deque(maxlen=self.HISTORY_SIZE_DELTA)
            self._delta_timestamps[idx] = deque(maxlen=self.HISTORY_SIZE_DELTA)
            self._consecutive_exceed[idx] = 0
            self._variances[idx] = deque(maxlen=self.WINDOW_VARIANCE)
            self._moving_means[idx] = deque(maxlen=self.WINDOW_MEAN_TREND)

    def is_active(self, cache) -> bool:
        """Actif si machine en production."""
        prod = self._read_bool(cache, "M00175")
        return prod

    # -------------------------------------------------------------------------
    # Méthodes d'alimentation historique
    # -------------------------------------------------------------------------
    def _feed_tags_history(self, cache, tag_history, idx: int) -> None:
        """Alimente tag_history avec les tags bruts du doseur."""
        start_tag, feedback_tag, counter_tag, consigne_tag, alarm_tag, _ = self.DOSEURS[idx]
        self._feed_history_from_cache(cache, tag_history, start_tag, self.HISTORY_WINDOW_SEC)
        self._feed_history_from_cache(cache, tag_history, feedback_tag, self.HISTORY_WINDOW_SEC)
        self._feed_history_from_cache(cache, tag_history, counter_tag, self.HISTORY_WINDOW_SEC)
        self._feed_history_from_cache(cache, tag_history, consigne_tag, self.HISTORY_WINDOW_SEC)
        self._feed_history_from_cache(cache, tag_history, alarm_tag, self.HISTORY_WINDOW_SEC)

    def _store_delta_feature(self, tag_history, idx: int, delta: float, timestamp: datetime) -> None:
        """Stocke la feature Δ (écart) dans tag_history."""
        tag_name = f"flowmetre_delta_{idx}"
        tag_history.add(tag_name, delta, timestamp, window_seconds=self.FEATURE_WINDOW_SEC)

    def _store_moving_mean_feature(self, tag_history, idx: int, mean_val: float, timestamp: datetime) -> None:
        tag_name = f"flowmetre_moving_mean_{idx}"
        tag_history.add(tag_name, mean_val, timestamp, window_seconds=self.FEATURE_WINDOW_SEC)

    def _store_variance_feature(self, tag_history, idx: int, var_val: float, timestamp: datetime) -> None:
        tag_name = f"flowmetre_variance_{idx}"
        tag_history.add(tag_name, var_val, timestamp, window_seconds=self.FEATURE_WINDOW_SEC)

    # -------------------------------------------------------------------------
    # Utilitaires de calcul
    # -------------------------------------------------------------------------
    def _linear_regression(self, values: List[float]) -> Tuple[float, float, float]:
        """Retourne (pente, intercept, p-value) pour test de tendance."""
        n = len(values)
        if n < 3:
            return 0.0, 0.0, 1.0
        x = np.arange(n)
        y = np.array(values)
        try:
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            return float(slope), float(intercept), float(p_value)
        except Exception:
            return 0.0, 0.0, 1.0

    def _compute_zscore(self, deltas: List[float], current: float) -> Optional[float]:
        if len(deltas) < 10:
            return None
        mean = np.mean(deltas)
        std = np.std(deltas)
        if std < 1e-6:
            return None
        return abs(current - mean) / std

    def _get_limits(self, cache) -> Tuple[Optional[float], Optional[float]]:
        """Lit les seuils haut et bas depuis le cache."""
        high = self._read_float(cache, self.LIMIT_HIGH_TAG)
        low = self._read_float(cache, self.LIMIT_LOW_TAG)
        return high, low

    def _project_cycles_to_limit(self, current_mean: float, slope: float,
                                 limit: float, margin_ratio: float) -> Optional[int]:
        """Projette le nombre de cycles pour atteindre margin_ratio * limit."""
        if abs(slope) < 1e-6:
            return None
        target = limit * margin_ratio
        if slope > 0 and target > current_mean:
            cycles = (target - current_mean) / slope
        elif slope < 0 and target < current_mean:
            cycles = (target - current_mean) / slope  # négatif, on prend valeur absolue
        else:
            return None
        if cycles < 0:
            return None
        return int(cycles)

    # -------------------------------------------------------------------------
    # Logique principale compute()
    # -------------------------------------------------------------------------
    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()
        best_alert: Optional[PredictionResult] = None
        severity_order = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        # Lire les limites une fois par cycle (communes)
        limit_high, limit_low = self._get_limits(cache)

        for idx, (start_tag, feedback_tag, counter_tag, consigne_tag, alarm_tag, composant) in enumerate(self.DOSEURS):
            # 1. Alimenter historique des tags bruts
            self._feed_tags_history(cache, tag_history, idx)

            # 2. Lecture des tags avec gestion None
            start_tv = cache.get_with_metadata(start_tag)
            feedback_tv = cache.get_with_metadata(feedback_tag)
            if start_tv is None or feedback_tv is None:
                continue

            # 3. Détection front start
            current_start = (start_tv.value != 0)
            last_start = self._last_start_state[idx]
            if current_start and not last_start:
                # Lire consigne au moment du démarrage
                consigne_val = self._read_float(cache, consigne_tag)
                if consigne_val is None:
                    consigne_val = 0.0
                self._pending[idx] = (start_tv.timestamp, consigne_val)
                self._logger.debug(f"Doseur {idx} start cycle, consigne={consigne_val}")
            self._last_start_state[idx] = current_start

            # 4. Détection front feedback (fin de cycle)
            current_feedback = (feedback_tv.value != 0)
            last_feedback = self._last_feedback_state[idx]
            if current_feedback and not last_feedback and self._pending[idx] is not None:
                t_start, consigne = self._pending[idx]
                t_feedback = feedback_tv.timestamp
                # Lire compteur flowmètre (tag partagé)
                compteur = self._read_float(cache, counter_tag)
                if compteur is None:
                    compteur = 0.0
                delta = compteur - consigne
                self._deltas[idx].append(delta)
                self._delta_timestamps[idx].append(t_feedback)
                self._store_delta_feature(tag_history, idx, delta, t_feedback)
                if len(self._deltas[idx]) >= 2:
                    std_val = float(np.std(list(self._deltas[idx])))
                    # max_ecart_cycle = max |delta| observé
                    if self.max_ecart_cycle is None or abs(delta) > abs(self.max_ecart_cycle):
                        self.max_ecart_cycle = delta

                self._logger.debug(f"Doseur {idx} fin cycle: compteur={compteur}, consigne={consigne}, delta={delta:.2f}")
                self._pending[idx] = None

                # ---- Étape 2 : Z-score et anomalie ponctuelle ----
                deltas_list = list(self._deltas[idx])
                z = self._compute_zscore(deltas_list[:-1], delta) if len(deltas_list) > 1 else None
                if z is not None:
                    if self.max_zscore_debitmetre is None or z > self.max_zscore_debitmetre:
                        self.max_zscore_debitmetre = z
                if z is not None and z > self.ZSCORE_THRESHOLD:
                    self._consecutive_exceed[idx] += 1
                else:
                    self._consecutive_exceed[idx] = 0

                if self._consecutive_exceed[idx] >= self.ZSCORE_CONSECUTIVE:
                    alert = self._build_result(
                        composant=composant,
                        severite="WARNING",
                        valeur_actuelle=delta,
                        valeur_normale=0.0,
                        message=f"Anomalie ponctuelle (Z-score={z:.2f}) sur {self.ZSCORE_CONSECUTIVE} cycles consécutifs",
                        tendance=0.0,
                        temps_restant_min=None
                    )
                    if best_alert is None or severity_order[alert.severite] > severity_order[best_alert.severite]:
                        best_alert = alert
                    self._consecutive_exceed[idx] = 0  # reset après alerte

                # ---- Étape 3 : Surveillance de variance (instabilité) ----
                if len(deltas_list) >= self.WINDOW_VARIANCE:
                    var_window = deltas_list[-self.WINDOW_VARIANCE:]
                    current_var = np.var(var_window)
                    self._variances[idx].append(current_var)
                    self._store_variance_feature(tag_history, idx, current_var, t_feedback)
                    if self.max_variance_glissante is None or current_var > self.max_variance_glissante:
                        self.max_variance_glissante = current_var

                    if len(self._variances[idx]) >= self.TREND_REGRESSION_POINTS:
                        var_list = list(self._variances[idx])
                        slope, _, p_value = self._linear_regression(var_list)
                        initial_var = var_list[0] if var_list else current_var
                        if (slope > 0 and p_value < 0.05 and
                            current_var > self.INSTABILITY_RATIO * initial_var):
                            alert = self._build_result(
                                composant=composant,
                                severite="WARNING",
                                valeur_actuelle=current_var,
                                valeur_normale=initial_var,
                                message=f"Instabilité croissante (pente={slope:.2f}, variance×{current_var/initial_var:.1f})",
                                tendance=slope,
                                temps_restant_min=None
                            )
                            if best_alert is None or severity_order[alert.severite] > severity_order[best_alert.severite]:
                                best_alert = alert

                # ---- Étape 4 : Détection biais progressif (dérive lente) ----
                if len(deltas_list) >= self.WINDOW_MEAN_TREND:
                    mean_window = np.mean(deltas_list[-self.WINDOW_MEAN_TREND:])
                    self._moving_means[idx].append(mean_window)
                    self._store_moving_mean_feature(tag_history, idx, mean_window, t_feedback)

                if len(self._moving_means[idx]) >= self.TREND_REGRESSION_POINTS:
                    means_list = list(self._moving_means[idx])
                    slope, _, p_value = self._linear_regression(means_list)
                    if p_value < 0.05 and abs(slope) > 1e-6:
                        current_mean = means_list[-1]
                        # Projection vers seuils
                        if slope > 0 and limit_high is not None:
                            cycles_to_high = self._project_cycles_to_limit(current_mean, slope,
                                                                            limit_high, self.DERIVE_MARGIN_RATIO)
                            if cycles_to_high is not None and cycles_to_high < self.CYCLES_WARNING:
                                minutes_rem = self._cycles_to_minutes(cycles_to_high, cache)
                                alert = self._build_result(
                                    composant=composant,
                                    severite="CRITICAL",
                                    valeur_actuelle=current_mean,
                                    valeur_normale=0.0,
                                    message=f"Dérive positive → atteindra {self.DERIVE_MARGIN_RATIO*100:.0f}% de la limite haute dans {cycles_to_high} cycles (~{minutes_rem:.0f} min)",
                                    tendance=slope,
                                    temps_restant_min=minutes_rem
                                )
                                if best_alert is None or severity_order[alert.severite] > severity_order[best_alert.severite]:
                                    best_alert = alert
                        elif slope < 0 and limit_low is not None:
                            cycles_to_low = self._project_cycles_to_limit(current_mean, slope,
                                                                           limit_low, self.DERIVE_MARGIN_RATIO)
                            if cycles_to_low is not None and cycles_to_low < self.CYCLES_WARNING:
                                minutes_rem = self._cycles_to_minutes(cycles_to_low, cache)
                                alert = self._build_result(
                                    composant=composant,
                                    severite="CRITICAL",
                                    valeur_actuelle=current_mean,
                                    valeur_normale=0.0,
                                    message=f"Dérive négative → atteindra {self.DERIVE_MARGIN_RATIO*100:.0f}% de la limite basse dans {cycles_to_low} cycles (~{minutes_rem:.0f} min)",
                                    tendance=slope,
                                    temps_restant_min=minutes_rem
                                )
                                if best_alert is None or severity_order[alert.severite] > severity_order[best_alert.severite]:
                                    best_alert = alert

            self._last_feedback_state[idx] = current_feedback

            # Optionnel : timeout d'attente de feedback (si jamais)
            if self._pending[idx] is not None:
                t_start, _ = self._pending[idx]
                elapsed_sec = (now - t_start).total_seconds()
                if elapsed_sec > 10.0:  # timeout arbitraire de 10s
                    self._logger.warning(f"Doseur {idx} cycle trop long, reset pending")
                    self._pending[idx] = None

        # ---- Étape 5 : Comparaison inter-doseurs (une fois par cycle global) ----
        # On ne le fait que si on a au moins 2 doseurs avec assez d'historique
        # Calculer la variance des Δ sur les 100 derniers cycles pour chaque doseur
        doseur_variances = []
        for idx in range(len(self.DOSEURS)):
            deltas_list = list(self._deltas[idx])
            if len(deltas_list) >= 100:
                var_100 = np.var(deltas_list[-100:])
                doseur_variances.append((idx, var_100))
        if len(doseur_variances) >= 2:
            variances = [v for _, v in doseur_variances]
            median_var = np.median(variances)
            for idx, var_val in doseur_variances:
                self.ratio_variance_inter_doseurs = (var_val / median_var) if median_var > 0 else None
                if var_val > self.INTER_DOSEUR_MEDIAN_RATIO * median_var and median_var > 0:
                    composant = self.DOSEURS[idx][-1]
                    alert = self._build_result(
                        composant=composant,
                        severite="WARNING",
                        valeur_actuelle=var_val,
                        valeur_normale=median_var,
                        message=f"Anomalie localisée : variance={var_val:.2f} > {self.INTER_DOSEUR_MEDIAN_RATIO}× médiane ({median_var:.2f})",
                        tendance=0.0,
                        temps_restant_min=None
                    )
                    if best_alert is None or severity_order[alert.severite] > severity_order[best_alert.severite]:
                        best_alert = alert

        return best_alert

    def _cycles_to_minutes(self, cycles: int, cache) -> float:
        """Convertit un nombre de cycles en minutes (cadence machine)."""
        speed = self._read_float(cache, "R00303")
        if speed is not None and speed > 0:
            cycles_per_minute = speed / 60.0
            if cycles_per_minute > 0:
                return cycles / cycles_per_minute
        # fallback
        return cycles / 83.0  # 5000/h / 60

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "Le doseur {D} commence à doser en dehors de la tolérance. Vérifier l'étalonnage."
        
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