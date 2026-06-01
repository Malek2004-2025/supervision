"""
app/prediction/scenarios/soudure_fond/pid_anormal_fond.py

Scénario Niv3 : Comportement PID anormal – chaufferettes fond.
Détecte une augmentation anormale de la sortie PID (R00208-R00211)
alors que la température est dans la plage acceptable.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class PidAnormalFond(BaseScenario):
    scenario_nom = "pid_anormal_fond"
    module = "soudure_fond"
    panne_cible = "PID anormal fond"
    niveau = "Niv3"

    # Zones : (nom, tag_pid, tag_temp, tag_setpoint)
    ZONES = [
        ("Bottom1_L1", "R00208", "R00260", "R00264"),
        ("Bottom1_L2", "R00209", "R00261", "R00265"),
        ("Bottom2_L1", "R00210", "R00262", "R00266"),
        ("Bottom2_L2", "R00211", "R00263", "R00267"),
    ]

    # Tags conditions
    TAG_RUN = "M00175"      # Machine en production
    TAG_PREHEAT = "M00200"  # Préchauffage actif (1 = actif)

    # Paramètres apprentissage
    LEARNING_WINDOW_HOURS = 24   # 24h d'historique pour baseline
    MIN_LEARNING_SAMPLES = 100   # Nombre minimal d'échantillons
    CONFIRMATION_WINDOW_MIN = 20 # Fenêtre glissante de confirmation (minutes)
    SAMPLE_INTERVAL_SEC = 30     # Intervalle d'échantillonnage (similaire à timer)

    # Seuils Z-score (moyenne sur confirmation)
    ZSCORE_WARNING = 3.0
    ZSCORE_CRITICAL = 5.0

    # Délai anti-spam (minutes par zone)
    ALERT_COOLDOWN_MIN = 30

    def __init__(self):
        super().__init__()
        # Historique des PID bruts pour apprentissage (timestamp, valeur)
        self._pid_history: Dict[str, Deque[Tuple[datetime, float]]] = {}
        # Fenêtre glissante des Z-scores récents pour confirmation
        self._zscore_window: Dict[str, Deque[float]] = {}
        # Dernier timestamp d'alerte par zone
        self._last_alert: Dict[str, Optional[datetime]] = {}
        # Stats apprises (mean, std)
        self._learned_mean: Dict[str, float] = {}
        self._learned_std: Dict[str, float] = {}
        self._learning_done: Dict[str, bool] = {}
        # Dernier appel pour respecter intervalle
        self._last_sample_time: Optional[datetime] = None
        self.fond_bottom1_pid_avg_15pts = None
        self.fond_bottom2_pid_avg_15pts = None
        self.fond_bottom1_zscore = None
        self.fond_bottom2_zscore = None
        self.fond_pid_bottom1_std_30min = None
        self.fond_pid_bottom2_std_30min = None
        # Features ML agrégées
        self.max_zscore_pid_fond = None
        self.baseline_pid_fond = None

        for zone, _, _, _ in self.ZONES:
            self._pid_history[zone] = deque(maxlen=5000)
            self._zscore_window[zone] = deque(maxlen=60)  # 60 * 30s = 30 min
            self._last_alert[zone] = None
            self._learned_mean[zone] = 0.0
            self._learned_std[zone] = 0.0
            self._learning_done[zone] = False

    def is_active(self, cache) -> bool:
        """Actif si production active ET pas en préchauffage."""
        run = self._read_bool(cache, self.TAG_RUN)
        preheat = self._read_bool(cache, self.TAG_PREHEAT)
        return run and not preheat

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self, zone: str) -> bool:
        last = self._last_alert.get(zone)
        if last is None:
            return True
        elapsed = (datetime.now() - last).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _update_alert_time(self, zone: str) -> None:
        self._last_alert[zone] = datetime.now()

    def _is_temp_ok(self, temp: float, setpoint: float, margin: float = 8.0) -> bool:
        """Vérifie que l'écart température est inférieur à la marge (PID pertinent)."""
        return abs(temp - setpoint) <= margin

    def _compute_trend(self, zone: str) -> Optional[float]:
        """Pente du PID (en % par heure) sur les 4 dernières heures."""
        now = datetime.now()
        cutoff = now - timedelta(hours=4)
        relevant = [(ts, val) for ts, val in self._pid_history[zone] if ts >= cutoff]
        if len(relevant) < 10:
            return None
        x = [(ts - relevant[0][0]).total_seconds() / 3600.0 for ts, _ in relevant]  # heures
        y = [val for _, val in relevant]
        try:
            slope, _, _, _, _ = stats.linregress(x, y)
            return slope  # % par heure
        except:
            return None

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # Respect de l'intervalle d'échantillonnage (30s)
        if self._last_sample_time is not None:
            if (now - self._last_sample_time).total_seconds() < self.SAMPLE_INTERVAL_SEC:
                return None
        self._last_sample_time = now

        # Alimenter l'historique global des tags
        all_tags = set([self.TAG_RUN, self.TAG_PREHEAT])
        for _, pid_tag, temp_tag, set_tag in self.ZONES:
            all_tags.add(pid_tag)
            all_tags.add(temp_tag)
            all_tags.add(set_tag)
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        best_alert = None
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

        for zone, pid_tag, temp_tag, set_tag in self.ZONES:
            # Lecture valeurs
            pid = self._read_float(cache, pid_tag)
            temp = self._read_float(cache, temp_tag)
            setpoint = self._read_float(cache, set_tag)
            if any(v is None for v in [pid, temp, setpoint]):
                continue

            recent_pids_30min = [val for ts, val in self._pid_history[zone] if ts >= now - timedelta(minutes=30)]
            pid_avg_15pts = np.mean(recent_pids_30min[-15:]) if recent_pids_30min else None
            pid_std_30min = np.std(recent_pids_30min) if recent_pids_30min else None
            if zone.startswith("Bottom1"):
                self.fond_bottom1_pid_avg_15pts = pid_avg_15pts
                self.fond_pid_bottom1_std_30min = pid_std_30min
            elif zone.startswith("Bottom2"):
                self.fond_bottom2_pid_avg_15pts = pid_avg_15pts
                self.fond_pid_bottom2_std_30min = pid_std_30min

            # Stocker historique PID
            self._pid_history[zone].append((now, pid))

            # Vérifier que la température est OK (sinon l'effort PID est normal)
            if not self._is_temp_ok(temp, setpoint):
                continue

            # Phase d'apprentissage (24h glissant)
            if not self._learning_done[zone]:
                cutoff = now - timedelta(hours=self.LEARNING_WINDOW_HOURS)
                recent_pids = [val for ts, val in self._pid_history[zone] if ts >= cutoff]
                if len(recent_pids) >= self.MIN_LEARNING_SAMPLES:
                    self._learned_mean[zone] = np.mean(recent_pids)
                    self._learned_std[zone] = np.std(recent_pids)
                    self._learning_done[zone] = True
                    self._logger.info(f"Zone {zone} apprise: mean={self._learned_mean[zone]:.1f}, std={self._learned_std[zone]:.1f}")
                else:
                    # Pas assez de données, pas d'alerte
                    continue

            # Calcul du Z-score instantané
            if self._learned_std[zone] < 0.1:
                continue
            zscore = (pid - self._learned_mean[zone]) / self._learned_std[zone]
            if zone.startswith("Bottom1"):
                self.fond_bottom1_zscore = zscore
            elif zone.startswith("Bottom2"):
                self.fond_bottom2_zscore = zscore

            # Agrégation ML
            if self.max_zscore_pid_fond is None or zscore > self.max_zscore_pid_fond:
                self.max_zscore_pid_fond = zscore
            if self._learning_done[zone]:
                if self.baseline_pid_fond is None or self._learned_mean[zone] > self.baseline_pid_fond:
                    self.baseline_pid_fond = self._learned_mean[zone]
            self._zscore_window[zone].append(zscore)

            # Moyenne du Z-score sur la fenêtre de confirmation
            if len(self._zscore_window[zone]) < 5:
                continue
            zscore_avg = np.mean(list(self._zscore_window[zone])[-self.CONFIRMATION_WINDOW_MIN:])

            # Déterminer sévérité
            severity = None
            if zscore_avg >= self.ZSCORE_CRITICAL:
                severity = "CRITICAL"
            elif zscore_avg >= self.ZSCORE_WARNING:
                severity = "WARNING"
            else:
                continue

            # Anti-spam
            if not self._can_emit_alert(zone):
                continue
            self._update_alert_time(zone)

            # Calcul de la tendance
            trend = self._compute_trend(zone)
            trend_msg = f" | tendance {trend:+.2f}%/h" if trend is not None else ""

            # Message
            message = (f"⚠️ PID {zone} anormal : valeur={pid:.1f}% (moyenne apprise {self._learned_mean[zone]:.1f}±{self._learned_std[zone]:.1f}) | "
                           f"Régulateur instable{trend_msg} | "
                       f"Pannes possibles : Régulateur de température, Chauffage fond")

            # Créer PredictionResult
            result = PredictionResult(
                scenario_nom=self.scenario_nom,
                module=self.module,
                panne_cible=self.panne_cible,
                composant=zone,
                niveau=self.niveau,
                severite=severity,
                valeur_actuelle=pid,
                valeur_normale=self._learned_mean[zone],
                tendance=trend if trend else 0.0,
                temps_restant_min=None,
                message=message[:500],
                timestamp=now
            )

            if best_alert is None or severity_rank[severity] > severity_rank[best_alert.severite]:
                best_alert = result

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
        msg = "Le régulateur de chauffe fond est instable."
        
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