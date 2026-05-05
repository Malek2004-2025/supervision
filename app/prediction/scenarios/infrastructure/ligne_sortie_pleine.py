"""
app/prediction/scenarios/infrastructure/ligne_sortie_pleine.py

Scénario Niv2 (pause automatique) : Saturation ligne de sortie.

Détecte une augmentation de la fréquence des saturations (I00061 → M00170)
et anticipe les pauses répétées avant qu'elles ne deviennent continues.

Logique :
    - Surveille les fronts montants de M00170 (ligne pleine confirmée)
    - Calcule la fréquence de saturation sur une fenêtre glissante de 1h
    - Détecte une tendance à la hausse sur plusieurs heures
    - Alerte si la cadence de saturation est anormale
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional

from app.prediction.base_scenario import BaseScenario, PredictionResult


class LigneSortiePleine(BaseScenario):
    scenario_nom = "ligne_sortie_pleine"
    module = "infrastructure"
    panne_cible = "Saturation ligne sortie"
    niveau = "Niv2"

    # Tags PLC
    TAG_LINE_FULL_RAW = "I00061"    # Capteur physique : 1 = ligne pleine
    TAG_LINE_FULL_CONF = "M00170"   # Signal confirmé après temporisation
    TAG_ALARM = "M01017"            # Alarme output line full
    TAG_WAITING = "M02132"          # État machine : en attente ligne pleine
    TAG_INFEED = "M00108"           # Infeed activé (0 = bloqué)
    TAG_PRODUCTION = "M00175"       # Machine en production

    # Paramètres
    FREQ_WINDOW_MINUTES = 60        # Fenêtre glissante pour compter les saturations
    TREND_WINDOW_HOURS = 4          # Fenêtre pour calculer la tendance de fréquence
    FREQ_WARNING = 3                # >3 saturations/heure → WARNING
    FREQ_CRITICAL = 8               # >8 saturations/heure → CRITICAL
    ALERT_COOLDOWN_MIN = 20         # Anti-spam

    def __init__(self):
        super().__init__()
        # Timestamps des débuts de saturation (fronts montants de M00170)
        self._saturation_events: Deque[datetime] = deque(maxlen=200)
        # État précédent de M00170 pour détecter les fronts
        self._last_m00170 = False
        # Historique de fréquence par heure pour tendance
        self._freq_history: Deque[tuple] = deque(maxlen=100)  # (datetime, freq/h)
        self._last_freq_sample: Optional[datetime] = None
        self._last_alert_time: Optional[datetime] = None
        self.ligne_sortie_saturation_ratio = None

    def is_active(self, cache) -> bool:
        """Actif si la machine est en production."""
        return self._read_bool(cache, self.TAG_PRODUCTION)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _count_recent_saturations(self, now: datetime, window_min: float) -> int:
        cutoff = now - timedelta(minutes=window_min)
        return sum(1 for ts in self._saturation_events if ts >= cutoff)

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter l'historique global
        for tag in [self.TAG_LINE_FULL_RAW, self.TAG_LINE_FULL_CONF,
                    self.TAG_ALARM, self.TAG_WAITING,
                    self.TAG_INFEED, self.TAG_PRODUCTION]:
            self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

        # 2. Lecture M00170 et détection front montant (début de saturation)
        m00170 = self._read_bool(cache, self.TAG_LINE_FULL_CONF)
        if m00170 and not self._last_m00170:
            # Nouvelle saturation confirmée
            self._saturation_events.append(now)
            self._logger.debug(f"Saturation ligne sortie détectée à {now}")
        self._last_m00170 = m00170 if m00170 is not None else False

        # 3. Fréquence sur la fenêtre glissante
        freq_1h = self._count_recent_saturations(now, self.FREQ_WINDOW_MINUTES)
        self.ligne_sortie_saturation_ratio = freq_1h / float(self.FREQ_WARNING) if self.FREQ_WARNING else None

        # 4. Enregistrer un point de tendance toutes les 30 min
        if self._last_freq_sample is None or \
                (now - self._last_freq_sample).total_seconds() >= 1800:
            self._freq_history.append((now, freq_1h))
            self._last_freq_sample = now

        # 5. Pas assez d'événements pour analyser
        if freq_1h == 0:
            return None

        # 6. Déterminer sévérité
        if freq_1h >= self.FREQ_CRITICAL:
            severity = "CRITICAL"
        elif freq_1h >= self.FREQ_WARNING:
            severity = "WARNING"
        else:
            return None

        # 7. Anti-spam
        if not self._can_emit_alert():
            return None
        self._last_alert_time = now

        # 8. Calculer tendance de la fréquence (augmente-t-elle ?)
        trend_msg = ""
        if len(self._freq_history) >= 3:
            recent_freqs = [f for _, f in list(self._freq_history)[-6:]]
            if recent_freqs[-1] > recent_freqs[0]:
                trend_msg = " | tendance croissante sur les dernières heures"

        # 9. Dernier événement
        last_event = self._saturation_events[-1] if self._saturation_events else None
        last_event_str = last_event.strftime("%H:%M:%S") if last_event else "?"

        msg = (f"Saturation ligne sortie : {freq_1h} pauses/heure "
               f"(seuil WARNING={self.FREQ_WARNING}, CRITICAL={self.FREQ_CRITICAL}) | "
               f"Dernière saturation : {last_event_str}{trend_msg}")

        return self._build_result(
            composant="Ligne sortie",
            severite=severity,
            valeur_actuelle=float(freq_1h),
            valeur_normale=float(self.FREQ_WARNING),
            message=msg,
            tendance=0.0,
            temps_restant_min=None,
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
        msg = "La ligne de sortie sature. Risque d'arrêt si rien n'est évacué."
        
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