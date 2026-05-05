"""
app/prediction/scenarios/dosage/desequilibre_rejet_ligne.py

Scénario Niv1 : Déséquilibre qualité dosage et rejet par ligne

Surveille l'écart de poids, la correction PLC, le taux de rejet par ligne,
et détecte les dérives ou déséquilibres entre L1 et L2.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class DesequilibreRejetLigne(BaseScenario):
    scenario_nom = "desequilibre_rejet_ligne"
    module = "dosage"
    panne_cible = "Déséquilibre qualité dosage"
    niveau = "Niv1"

    # Tags PLC
    TAG_WEIGHT_ERR_L1 = "R02353"
    TAG_WEIGHT_ERR_L2 = "R02453"
    TAG_CORR_L1 = "R02355"
    TAG_CORR_L2 = "R02455"
    TAG_REJECT_L1 = "R01490"
    TAG_OK_L1 = "R01498"
    TAG_REJECT_L2 = "R01492"
    TAG_OK_L2 = "R01500"
    TAG_L2_ACTIVE = "M00121"
    TAG_RUN = "M00175"
    TAG_WEIGHT_CONTROL = "M00703"
    TAG_SPEED = "R00303"          # pour speed_ratio

    # Seuils écart poids (grammes)
    WEIGHT_WARNING_THRESHOLD = 16.0
    WEIGHT_CRITICAL_THRESHOLD = 26.0

    # Seuil pente correction (unités/heure) – au-delà = WARNING dérive
    CORRECTION_SLOPE_WARNING = 8.0

    # Taux de rejet critique (0-1)
    REJECT_CRITICAL_THRESHOLD = 0.05   # 5% de rejets → CRITICAL

    # Facteur déséquilibre entre lignes
    IMBALANCE_FACTOR = 2.0            # L1 > L2 * 2 → imbalance

    # Fenêtre pour pente correction (minutes)
    SLOPE_WINDOW_MINUTES = 10

    # Taille historique et Z-score
    HISTORY_MAX_LEN = 200             # ~1h si cycle 20s
    ZSCORE_THRESHOLD = 2.5

    # Temps de stabilisation au démarrage (secondes)
    STARTUP_STABILIZATION_SEC = 300   # 5 minutes

    # Délai anti-spam local (géré par alert_manager, mais on peut en mettre un)
    ALERT_COOLDOWN_MINUTES = 15

    def __init__(self):
        super().__init__()
        # Historiques pour chaque ligne (écart poids)
        self._history_err: Dict[str, Deque[Tuple[datetime, float]]] = {
            "L1": deque(maxlen=self.HISTORY_MAX_LEN),
            "L2": deque(maxlen=self.HISTORY_MAX_LEN),
        }
        # Historique correction pour pente
        self._history_corr: Dict[str, Deque[Tuple[datetime, float]]] = {
            "L1": deque(maxlen=self.HISTORY_MAX_LEN),
            "L2": deque(maxlen=self.HISTORY_MAX_LEN),
        }
        # Dernier timestamp de calcul (pour starter la phase de stabilisation)
        self._first_run_time: Optional[datetime] = None
        # Anti-spam simple
        self._last_alert_time: Optional[datetime] = None
        self.dosage_reject_rate_l1 = None
        self.dosage_reject_rate_l2 = None
        self.dosage_weight_error_l1 = None
        self.dosage_weight_error_l2 = None
        self.dosage_correction_l1 = None
        self.dosage_correction_l2 = None

    def is_active(self, cache) -> bool:
        """Conditions : production active et contrôle poids actif."""
        run = self._read_bool(cache, self.TAG_RUN)
        weight_ctl = self._read_bool(cache, self.TAG_WEIGHT_CONTROL)
        return run and weight_ctl

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        """Alimente l'historique du tag pour le modèle global."""
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _compute_slope(self, points: List[Tuple[datetime, float]]) -> Optional[float]:
        """
        Calcule la pente (variation par heure) par régression linéaire.
        """
        if len(points) < 5:
            return None
        t0 = points[0][0]
        x = [(p[0] - t0).total_seconds() / 3600.0 for p in points]
        y = [p[1] for p in points]
        try:
            slope, _, _, p_value, _ = stats.linregress(x, y)
            if p_value < 0.05:
                return float(slope)
            return None
        except Exception:
            return None

    def _compute_zscore(self, values: List[float], current: float) -> Optional[float]:
        """Z-score par rapport à l'historique."""
        if len(values) < 10:
            return None
        mean = np.mean(values)
        std = np.std(values)
        if std < 1e-6:
            return None
        return abs(current - mean) / std

    def _is_startup_phase(self, now: datetime) -> bool:
        """
        Détecte la phase de démarrage machine.
        On considère qu'on est en phase de stabilisation si le premier run
        date de moins de STARTUP_STABILIZATION_SEC.
        """
        if self._first_run_time is None:
            self._first_run_time = now
            return True
        elapsed = (now - self._first_run_time).total_seconds()
        return elapsed < self.STARTUP_STABILIZATION_SEC

    def _can_emit_alert(self, severity: str) -> bool:
        """Anti-spam : une alerte CRITICAL toujours, sinon cooldown."""
        if severity == "CRITICAL":
            return True
        if self._last_alert_time is None:
            return True
        return (datetime.now() - self._last_alert_time).total_seconds() >= (self.ALERT_COOLDOWN_MINUTES * 60)

    def _update_alert_time(self) -> None:
        self._last_alert_time = datetime.now()

    def _calc_reject_rate(self, reject_tag: str, ok_tag: str, cache) -> Optional[float]:
        rej = self._read_float(cache, reject_tag)
        ok = self._read_float(cache, ok_tag)
        if rej is None or ok is None:
            return None
        total = rej + ok
        if total == 0:
            return None
        return rej / total

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter tag_history pour modèle global
        for tag in [self.TAG_WEIGHT_ERR_L1, self.TAG_WEIGHT_ERR_L2,
                    self.TAG_CORR_L1, self.TAG_CORR_L2,
                    self.TAG_REJECT_L1, self.TAG_OK_L1,
                    self.TAG_REJECT_L2, self.TAG_OK_L2,
                    self.TAG_L2_ACTIVE, self.TAG_RUN,
                    self.TAG_WEIGHT_CONTROL, self.TAG_SPEED]:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Lire les valeurs PLC
        weight_err_l1 = self._read_float(cache, self.TAG_WEIGHT_ERR_L1)
        weight_err_l2 = self._read_float(cache, self.TAG_WEIGHT_ERR_L2)
        corr_l1 = self._read_float(cache, self.TAG_CORR_L1)
        corr_l2 = self._read_float(cache, self.TAG_CORR_L2)
        l2_active = self._read_bool(cache, self.TAG_L2_ACTIVE)  # False si None
        speed = self._read_float(cache, self.TAG_SPEED)

        # Si valeurs essentielles manquantes, on abandonne
        if weight_err_l1 is None or weight_err_l2 is None or corr_l1 is None or corr_l2 is None:
            return None

        # 3. Taux de rejet
        reject_rate_l1 = self._calc_reject_rate(self.TAG_REJECT_L1, self.TAG_OK_L1, cache) or 0.0
        reject_rate_l2 = self._calc_reject_rate(self.TAG_REJECT_L2, self.TAG_OK_L2, cache) or 0.0
        self.dosage_reject_rate_l1 = reject_rate_l1
        self.dosage_reject_rate_l2 = reject_rate_l2
        self.dosage_weight_error_l1 = weight_err_l1
        self.dosage_weight_error_l2 = weight_err_l2
        self.dosage_correction_l1 = corr_l1
        self.dosage_correction_l2 = corr_l2

        # 4. Mise à jour historiques
        self._history_err["L1"].append((now, weight_err_l1))
        self._history_err["L2"].append((now, weight_err_l2))
        self._history_corr["L1"].append((now, corr_l1))
        self._history_corr["L2"].append((now, corr_l2))

        # Extraire points pour fenêtre pente (10 minutes)
        cutoff = now - timedelta(minutes=self.SLOPE_WINDOW_MINUTES)
        corr_points_l1 = [(ts, v) for ts, v in self._history_corr["L1"] if ts >= cutoff]
        corr_points_l2 = [(ts, v) for ts, v in self._history_corr["L2"] if ts >= cutoff]

        slope_corr_l1 = self._compute_slope(corr_points_l1) or 0.0
        slope_corr_l2 = self._compute_slope(corr_points_l2) or 0.0

        # Z-score sur écart poids
        err_hist_l1 = [v for _, v in self._history_err["L1"]]
        err_hist_l2 = [v for _, v in self._history_err["L2"]]
        zscore_l1 = self._compute_zscore(err_hist_l1, weight_err_l1) or 0.0
        zscore_l2 = self._compute_zscore(err_hist_l2, weight_err_l2) or 0.0

        # 5. Phase de démarrage : on ignore toute alerte
        if self._is_startup_phase(now):
            self._logger.debug("Phase de démarrage active, aucune alerte émise.")
            return None

        # 6. Déterminer la sévérité et le message
        # On évalue chaque ligne selon plusieurs critères
        severity = None
        primary_line = None
        primary_value = 0.0
        details = []

        # Helper pour enrichir le message
        def evaluate_line(line: str, err: float, corr: float, slope: float, reject_rate: float, zscore: float):
            nonlocal severity, primary_line, primary_value
            # Écart poids
            if abs(err) >= self.WEIGHT_CRITICAL_THRESHOLD:
                sev = "CRITICAL"
                reason = f"écart poids {err:.1f}g (critique)"
            elif abs(err) >= self.WEIGHT_WARNING_THRESHOLD:
                sev = "WARNING"
                reason = f"écart poids {err:.1f}g (warning)"
            else:
                sev = None
                reason = None

            # Pente correction
            if slope >= self.CORRECTION_SLOPE_WARNING:
                sev = "WARNING" if sev is None else "CRITICAL" if sev == "WARNING" else sev
                reason = (reason + ", ") if reason else ""
                reason += f"dérive correction {slope:.1f}u/h"

            # Taux de rejet critique
            if reject_rate >= self.REJECT_CRITICAL_THRESHOLD:
                sev = "CRITICAL" if sev != "CRITICAL" else sev
                reason = (reason + ", ") if reason else ""
                reason += f"taux rejet {reject_rate*100:.1f}%"

            # Z-score élevé
            if zscore > self.ZSCORE_THRESHOLD:
                if sev is None:
                    sev = "INFO"
                reason = (reason + ", ") if reason else ""
                reason += f"Z-score={zscore:.1f}"

            if sev is not None:
                if primary_line is None or (severity_rank(sev) > severity_rank(severity)):
                    primary_line = line
                    severity = sev
                    primary_value = err
                details.append(f"{line}: {reason}")

        def severity_rank(s: str) -> int:
            return {"CRITICAL": 2, "WARNING": 1, "INFO": 0}.get(s, 0)

        evaluate_line("L1", weight_err_l1, corr_l1, slope_corr_l1, reject_rate_l1, zscore_l1)
        if l2_active:
            evaluate_line("L2", weight_err_l2, corr_l2, slope_corr_l2, reject_rate_l2, zscore_l2)

        # Déséquilibre entre lignes (seulement si les deux actives)
        imbalance_flag = False
        imbalance_line = None
        if l2_active and reject_rate_l1 > 0 and reject_rate_l2 > 0:
            if reject_rate_l1 > self.IMBALANCE_FACTOR * reject_rate_l2:
                imbalance_flag = True
                imbalance_line = "L1"
                # Ajouter une alerte séparée si non déjà traitée
                if severity is None or severity_rank("WARNING") > severity_rank(severity):
                    severity = "WARNING"
                    primary_line = "L1"
                    primary_value = reject_rate_l1
                    details.append(f"Déséquilibre: rejet L1 {reject_rate_l1*100:.1f}% > {self.IMBALANCE_FACTOR}x L2")
            elif reject_rate_l2 > self.IMBALANCE_FACTOR * reject_rate_l1:
                imbalance_flag = True
                imbalance_line = "L2"
                if severity is None or severity_rank("WARNING") > severity_rank(severity):
                    severity = "WARNING"
                    primary_line = "L2"
                    primary_value = reject_rate_l2
                    details.append(f"Déséquilibre: rejet L2 {reject_rate_l2*100:.1f}% > {self.IMBALANCE_FACTOR}x L1")

        # Si aucune anomalie, on ne retourne rien
        if severity is None:
            return None

        # Anti-spam
        if not self._can_emit_alert(severity):
            self._logger.debug(f"Alerte {severity} bloquée (cooldown)")
            return None
        self._update_alert_time()

        # Préparer les métriques (JSON)
        speed_ratio = (speed / 100.0) if speed is not None else 0.0
        metrics = {
            "weight_error_L1": weight_err_l1,
            "weight_error_L2": weight_err_l2,
            "correction_L1": corr_l1,
            "correction_L2": corr_l2,
            "reject_rate_L1": reject_rate_l1,
            "reject_rate_L2": reject_rate_l2,
            "slope_correction_L1": slope_corr_l1,
            "slope_correction_L2": slope_corr_l2,
            "zscore_L1": zscore_l1,
            "zscore_L2": zscore_l2,
            "l2_active": l2_active,
            "imbalance_flag": imbalance_flag,
            "imbalance_line": imbalance_line,
            "production_active": True,
            "weight_control_active": True,
            "machine_state": "RUNNING",  # simplifié
            "startup_stabilization": False,
            "speed_ratio": round(speed_ratio, 3),
            "line_status": {
                "L1": {"severity": severity if primary_line == "L1" else None},
                "L2": {"severity": severity if primary_line == "L2" else None},
            }
        }

        # Message lisible
        msg = f"⚠️ DÉSÉQUILIBRE / DÉRIVE QUALITÉ - Ligne {primary_line} | {', '.join(details)}"
        if imbalance_flag:
            msg += f" | Déséquilibre ligne {imbalance_line}"

        # Construction du PredictionResult
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant=primary_line if primary_line else "Machine",
            niveau=self.niveau,
            severite=severity,
            valeur_actuelle=primary_value,
            valeur_normale=0.0,
            tendance=0.0,  # pas de tendance unique
            temps_restant_min=None,
            message=msg[:500],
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
        msg = "Le taux de rejet augmente sur la ligne {L}. Dosage à vérifier."
        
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