"""
app/prediction/scenarios/chargement/embrayage_mandrin.py

Scénario Niv1 (arrêt complet) : Usure embrayage de sécurité mandrin.

Surveille la fréquence des déclenchements de l'embrayage (capteur / alarme PLC)
pour détecter une usure progressive ou une défaillance imminente.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional, Tuple

from scipy import stats

from app.prediction.base_scenario import BaseScenario, PredictionResult


class EmbrayageMandrin(BaseScenario):
    scenario_nom = "embrayage_mandrin"
    module = "chargement"
    panne_cible = "Usure embrayage sécurité"
    niveau = "Niv1"

    # Tag PLC indiquant l'état de l'embrayage (True = déclenché)
    # Selon la machine : M00976, I00020, ou autre. À configurer.
    TAG_CLUTCH_TRIP = "M00976"      # Alarme embrayage déclenché
    # Tags alternatifs possibles (lecture multiple)
    TAG_CLUTCH_SENSOR = "I00020"    # Capteur direct (optionnel)

    # Tags pour corrélation avec S18 (taux échec chargement)
    # On peut lire le taux d'échec depuis le cache s'il est publié par l'autre scénario.
    # Sinon, on lit directement les compteurs d'échec (optionnel)
    TAG_FAIL_RATE_L1 = "S18_FAIL_RATE_L1"   # Valeur calculée par S18 (publiée dans cache)
    TAG_FAIL_RATE_L2 = "S18_FAIL_RATE_L2"
    # Fallback : lire les bits d'échec pour estimer une tendance
    TAG_FAIL_TYPE1_L1 = "M00952"
    TAG_FAIL_TYPE1_L2 = "M00953"

    # Paramètres de détection
    WINDOW_HOURS = 8                    # Fenêtre glissante pour comptage (heures)
    HIGH_FREQ_THRESHOLD = 3             # Déclenchements > 3 sur 8h → alerte usure
    URGENT_WINDOW_HOURS = 1             # Fenêtre urgence (heures)
    URGENT_COUNT = 3                    # 3 déclenchements en 1h → CRITICAL
    MTBF_WINDOW_DAYS = 7                # Période pour calcul MTBF récent (7 jours)
    MTBF_HISTORY_DAYS = 30              # Période historique pour référence (30 jours)
    MIN_EVENTS_FOR_MTBF = 3             # Nombre mini d'événements pour calcul MTBF

    # Seuil de baisse du MTBF (en pourcentage)
    MTBF_DECREASE_THRESHOLD = 0.3       # Baisse de 30% → alerte

    # Anti-spam (minutes)
    ALERT_COOLDOWN_MINUTES = 30

    def __init__(self):
        super().__init__()
        # Historique des timestamps de déclenchement (tous stockés)
        self._trip_timestamps: Deque[datetime] = deque(maxlen=10000)  # capacité suffisante
        # Dernier état du tag pour détection front montant
        self._last_trip_state = False
        # Timestamp de la dernière alerte émise
        self._last_alert_time: Optional[datetime] = None
        self.freq_embrayage_mandrin_1h = None
        self.freq_embrayage_mandrin_8h = None
        self.mtbf_ratio_embrayage_mandrin = None
        self.correlation_embrayage_chargement = None

    def is_active(self, cache) -> bool:
        """Toujours actif (surveillance embrayage)."""
        return True

    def _read_clutch_tag(self, cache) -> bool:
        """Lit le tag principal d'embrayage. Fallback sur capteur si nécessaire."""
        val = self._read_bool(cache, self.TAG_CLUTCH_TRIP)
        if val is not None:
            return val
        # Fallback sur capteur direct
        val2 = self._read_bool(cache, self.TAG_CLUTCH_SENSOR)
        return val2 if val2 is not None else False

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _get_fail_rate_from_cache(self, cache, line: str) -> Optional[float]:
        """
        Tente de lire le taux d'échec chargement calculé par S18.
        Si non disponible, estime à partir des bits d'échec récents (simplifié).
        """
        # Essayer de lire depuis le cache (si S18 l'y a écrit)
        rate_tag = f"S18_FAIL_RATE_{line}"
        rate = self._read_float(cache, rate_tag)
        if rate is not None:
            return rate
        # Fallback : on ne fait pas d'estimation complexe ici, on retourne None
        return None

    def _compute_frequency(self, window_hours: float) -> float:
        """
        Calcule le nombre de déclenchements dans la dernière fenêtre (heures).
        """
        now = datetime.now()
        cutoff = now - timedelta(hours=window_hours)
        count = sum(1 for ts in self._trip_timestamps if ts >= cutoff)
        return count

    def _compute_mtbf(self, window_days: float) -> Optional[float]:
        """
        Calcule le MTBF (Mean Time Between Failures) en heures sur une fenêtre donnée.
        Retourne None si pas assez d'événements.
        """
        now = datetime.now()
        cutoff = now - timedelta(days=window_days)
        relevant = [ts for ts in self._trip_timestamps if ts >= cutoff]
        if len(relevant) < self.MIN_EVENTS_FOR_MTBF:
            return None
        # Trier par ordre croissant (normalement déjà)
        relevant.sort()
        # Calculer les intervalles entre déclenchements (en heures)
        intervals = [(relevant[i+1] - relevant[i]).total_seconds() / 3600.0
                     for i in range(len(relevant)-1)]
        if not intervals:
            return None
        return sum(intervals) / len(intervals)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MINUTES

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # Alimenter historique global
        for tag in [self.TAG_CLUTCH_TRIP, self.TAG_CLUTCH_SENSOR,
                    self.TAG_FAIL_TYPE1_L1, self.TAG_FAIL_TYPE1_L2,
                    self.TAG_FAIL_RATE_L1, self.TAG_FAIL_RATE_L2]:
            self._feed_tag_history(cache, tag_history, tag)

        # Détection front montant du déclenchement
        current_trip = self._read_clutch_tag(cache)
        if current_trip and not self._last_trip_state:
            # Nouveau déclenchement
            self._trip_timestamps.append(now)
            self._logger.info(f"Embrayage déclenché à {now}")
        self._last_trip_state = current_trip

        # Si aucun déclenchement dans l'historique, pas d'évaluation
        if len(self._trip_timestamps) == 0:
            return None

        # Règle 1: Fréquence sur 8h
        freq_8h = self._compute_frequency(self.WINDOW_HOURS)
        # Règle urgence: 3 déclenchements en 1h
        freq_1h = self._compute_frequency(self.URGENT_WINDOW_HOURS)
        self.freq_embrayage_mandrin_1h = float(freq_1h)
        self.freq_embrayage_mandrin_8h = float(freq_8h)

        if len(self._trip_timestamps) >= 2:
            points = list(self._trip_timestamps)
            x = [(ts - points[0]).total_seconds() / 3600.0 for ts in points]
            y = list(range(len(points)))
            try:
                slope, _, _, _, _ = stats.linregress(x, y)
            except Exception:
                pass

        # Règle MTBF
        mtbf_recent = self._compute_mtbf(self.MTBF_WINDOW_DAYS)
        mtbf_historical = self._compute_mtbf(self.MTBF_HISTORY_DAYS)
        if mtbf_recent is not None and mtbf_historical is not None and mtbf_historical > 0:
            self.mtbf_ratio_embrayage_mandrin = mtbf_recent / mtbf_historical

        severity = None
        message_parts = []
        primary_value = 0.0
        is_correlated = False

        # Urgence (priorité max)
        if freq_1h >= self.URGENT_COUNT:
            severity = "CRITICAL"
            message_parts.append(f"{freq_1h} déclenchements en < {self.URGENT_WINDOW_HOURS}h (urgence)")
            primary_value = freq_1h

        # Fréquence élevée sur 8h
        elif freq_8h >= self.HIGH_FREQ_THRESHOLD:
            severity = "WARNING"
            message_parts.append(f"{freq_8h} déclenchements en {self.WINDOW_HOURS}h (usure suspectée)")
            primary_value = freq_8h

        # MTBF en baisse significative
        if mtbf_recent is not None and mtbf_historical is not None and mtbf_historical > 0:
            decrease_ratio = (mtbf_historical - mtbf_recent) / mtbf_historical
            if decrease_ratio >= self.MTBF_DECREASE_THRESHOLD:
                if severity is None:
                    severity = "WARNING"
                message_parts.append(f"MTBF en baisse de {decrease_ratio*100:.0f}% (historique {mtbf_historical:.1f}h → récent {mtbf_recent:.1f}h)")
                primary_value = mtbf_recent

        # Si aucun des critères n'est déclenché
        if severity is None:
            return None

        # Anti-spam
        if not self._can_emit_alert():
            return None
        self._last_alert_time = now

        # Option : corrélation avec S18 (taux échec chargement)
        fail_rate_l1 = self._get_fail_rate_from_cache(cache, "L1")
        fail_rate_l2 = self._get_fail_rate_from_cache(cache, "L2")
        if fail_rate_l1 is not None and fail_rate_l1 > 1.0:   # >1% de taux d'échec
            is_correlated = True
            self.correlation_embrayage_chargement = fail_rate_l1
            message_parts.append(f"Taux échec chargement L1 élevé ({fail_rate_l1:.1f}%)")
        if fail_rate_l2 is not None and fail_rate_l2 > 1.0:
            is_correlated = True
            self.correlation_embrayage_chargement = max(
                self.correlation_embrayage_chargement or 0.0, fail_rate_l2
            )
            message_parts.append(f"Taux échec chargement L2 élevé ({fail_rate_l2:.1f}%)")

        message = "⚠️ EMRAYAGE MANDIN - " + " | ".join(message_parts)
        if is_correlated:
            message += " | Corrélation avec échecs chargement → vérifier mécanique mandrin"

        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Embrayage sécurité",
            niveau=self.niveau,
            severite=severity,
            valeur_actuelle=primary_value,
            valeur_normale=float(self.HIGH_FREQ_THRESHOLD),
            tendance=0.0,   # On pourrait ajouter une pente de fréquence, mais optionnel
            temps_restant_min=None,
            message=message[:500],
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
        msg = "L'embrayage de sécurité du mandrin déclenche trop souvent. Usure probable."
        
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