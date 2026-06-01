"""
app/prediction/scenarios/convoyeur/embrayage_chaine.py

Scénario Niv1 (arrêt complet) : Embrayage sécurité chaîne.

Surveille les déclenchements de l'embrayage (M01013) pour détecter usure,
corrèle avec la lubrification (M00786) et utilise le compteur d'heures R02610.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional

from app.prediction.base_scenario import BaseScenario, PredictionResult


class EmbrayageChaine(BaseScenario):
    scenario_nom = "embrayage_chaine"
    module = "convoyeur"
    panne_cible = "Embrayage sécurité chaîne"
    niveau = "Niv1"

    # Tags PLC
    TAG_CLUTCH_TRIP = "M01013"      # Embrayage déclenché (front montant)
    TAG_WAITING = "M02139"          # Waiting for safety clutch
    TAG_LUBE_DELAY = "M00786"       # No time lubrication (lubrification en retard)
    TAG_HOURS = "R02610"            # Heures de fonctionnement (à adapter selon type)
    TAG_START_LUBE = "M00780"       # Start lubrication (optionnel)
    TAG_LUBE_ACTIVE = "M00787"      # Filling lubrication procedure

    # Paramètres
    WINDOW_HOURS = 8                # Fenêtre glissante pour comptage
    ALERT_COUNT_THRESHOLD = 2       # >2 déclenchements en 8h → WARNING
    CRITICAL_COUNT_THRESHOLD = 4    # >4 → CRITICAL

    URGENT_WINDOW_HOURS = 1
    URGENT_COUNT = 3                # 3 déclenchements en 1h → CRITICAL direct

    MTBF_WINDOW_DAYS = 7            # Pour calcul MTBF récent
    MTBF_HISTORY_DAYS = 30          # Pour référence historique
    MIN_EVENTS_FOR_MTBF = 3
    MTBF_DECREASE_RATIO = 0.3       # Baisse de 30% → alerte

    # Seuils maintenance préventive (heures Galdi)
    HOURS_THRESHOLDS = [5000, 10000, 15000]

    # Anti-spam global
    ALERT_COOLDOWN_MIN = 60

    def __init__(self):
        super().__init__()
        # Historique des timestamps de déclenchement
        self._trip_timestamps: Deque[datetime] = deque(maxlen=500)
        # État précédent de M01013
        self._last_trip_state = False
        # Dernière alerte émise
        self._last_alert_time: Optional[datetime] = None
        self._last_hours_threshold = 0
        # Features ML
        self.freq_embrayage_chaine_1h = None
        self.mtbf_ratio_embrayage_chaine = None
        self.correlation_lubrification_embrayage = None

    def is_active(self, cache) -> bool:
        """Toujours actif (surveillance continue)."""
        return True

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _count_in_window(self, hours: float) -> int:
        now = datetime.now()
        cutoff = now - timedelta(hours=hours)
        return sum(1 for ts in self._trip_timestamps if ts >= cutoff)

    def _compute_mtbf(self, days: float) -> Optional[float]:
        """MTBF en heures sur la fenêtre glissante de `days` jours."""
        now = datetime.now()
        cutoff = now - timedelta(days=days)
        relevant = [ts for ts in self._trip_timestamps if ts >= cutoff]
        if len(relevant) < self.MIN_EVENTS_FOR_MTBF:
            return None
        relevant.sort()
        intervals = [(relevant[i+1] - relevant[i]).total_seconds() / 3600.0
                     for i in range(len(relevant)-1)]
        if not intervals:
            return None
        return sum(intervals) / len(intervals)

    def _get_hours(self, cache) -> Optional[float]:
        """Lit R02610 (heures de fonctionnement)."""
        val = self._read_float(cache, self.TAG_HOURS)
        if val is None:
            # tentative en DINT via _read_float déjà utilisé
            return None
        return val

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter historique tags
        for tag in [self.TAG_CLUTCH_TRIP, self.TAG_WAITING, self.TAG_LUBE_DELAY,
                    self.TAG_HOURS, self.TAG_START_LUBE, self.TAG_LUBE_ACTIVE]:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Détection front montant M01013
        trip = self._read_bool(cache, self.TAG_CLUTCH_TRIP)
        if trip is None:
            trip = False
        if trip and not self._last_trip_state:
            self._trip_timestamps.append(now)
            self._logger.debug(f"Embrayage chaîne déclenché à {now}")
        self._last_trip_state = trip

        # 3. Récupérer état lubrification en retard
        lube_delay = self._read_bool(cache, self.TAG_LUBE_DELAY)

        # 4. Analyser les déclenchements
        severity = None
        message_parts = []
        primary_value = 0.0

        count_8h = self._count_in_window(self.WINDOW_HOURS)
        count_1h = self._count_in_window(self.URGENT_WINDOW_HOURS)
        self.freq_embrayage_chaine_1h = float(count_1h)

        # Règle urgence
        if count_1h >= self.URGENT_COUNT:
            severity = "CRITICAL"
            message_parts.append(f"{count_1h} déclenchements en < {self.URGENT_WINDOW_HOURS}h")
            primary_value = float(count_1h)
        elif count_8h >= self.CRITICAL_COUNT_THRESHOLD:
            severity = "CRITICAL"
            message_parts.append(f"{count_8h} déclenchements en {self.WINDOW_HOURS}h")
            primary_value = float(count_8h)
        elif count_8h >= self.ALERT_COUNT_THRESHOLD:
            severity = "WARNING"
            message_parts.append(f"{count_8h} déclenchements en {self.WINDOW_HOURS}h")
            primary_value = float(count_8h)

        # MTBF
        mtbf_7d = self._compute_mtbf(self.MTBF_WINDOW_DAYS)
        mtbf_30d = self._compute_mtbf(self.MTBF_HISTORY_DAYS)
        if mtbf_7d is not None and mtbf_30d is not None and mtbf_30d > 0:
            self.mtbf_ratio_embrayage_chaine = mtbf_7d / mtbf_30d
            decrease = (mtbf_30d - mtbf_7d) / mtbf_30d
            if decrease >= self.MTBF_DECREASE_RATIO:
                if severity is None:
                    severity = "WARNING"
                message_parts.append(f"MTBF baisse de {decrease*100:.0f}% (30j→7j)")
                if primary_value == 0.0:
                    primary_value = mtbf_7d

        # Corrélation avec lubrification
        self.correlation_lubrification_embrayage = 1.0 if lube_delay else 0.0
        if lube_delay and severity is not None:
            message_parts.append("Lubrification en retard (M00786=1) → usure accélérée")

        # Si aucune anomalie, pas d'alerte mais on peut vérifier les heures
        if severity is None:
            hours = self._get_hours(cache)
            if hours is not None:
                for thresh in self.HOURS_THRESHOLDS:
                    if hours >= thresh and self._last_hours_threshold < thresh:
                        self._last_hours_threshold = thresh
                        if self._can_emit_alert():
                            msg = f"Embrayage chaîne : {hours:.0f}h de marche – préconisation Galdi {thresh}h"
                            return self._build_result("INFO", msg, hours)
            return None

        # Anti-spam
        if not self._can_emit_alert():
            return None
        self._last_alert_time = now

        # Construction message final
        message = "⚠️ EMBRAYAGE CHAÎNE - " + " | ".join(message_parts)
        hours = self._get_hours(cache)
        if hours is not None:
            message += f" | Heures machine {hours:.0f}h"

        return self._build_result(severity, message, primary_value)

    def _build_result(self, severity: str, message: str, value: float) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Embrayage chaîne convoyeur",
            niveau=self.niveau,
            severite=severity,
            valeur_actuelle=value,
            valeur_normale=float(self.ALERT_COUNT_THRESHOLD),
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
        msg = "L'embrayage de la chaîne présente une usure croissante."
        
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