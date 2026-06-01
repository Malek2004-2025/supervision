"""
app/prediction/scenarios/convoyeur/lubrification_convoyeur.py

Scénario Niv1 (arrêt complet) : Surveillance lubrification convoyeur.

Détecte les irrégularités des cycles, l'encrassement progressif,
et anticipe les maintenances via compteur d'heures.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional, Tuple

from app.prediction.base_scenario import BaseScenario, PredictionResult


class LubrificationConvoyeur(BaseScenario):
    scenario_nom = "lubrification_convoyeur"
    module = "convoyeur"
    panne_cible = "Lubrification convoyeur"
    niveau = "Niv1"

    # Tags PLC
    TAG_LUBE_CONFIRM = "I00035"      # Capteur débit/pression OK
    TAG_LUBE_ACTIVE = "M00780"       # Lubrification active
    TAG_LUBE_END = "M00783"          # Fin de lubrification (front montant)
    TAG_PAUSE_TIME_SET = "R00107"    # Intervalle entre lubrifications (min)
    TAG_LUBE_DUR_SET = "R00108"      # Durée de lubrification (s)
    TAG_PAUSE_ELAPSED = "R00573"     # Temps de pause déjà écoulé (min)
    TAG_TIME_REMAINING = "R00109"    # Temps restant avant prochaine lubrification
    TAG_HOURS_TOTAL = "R02603"       # Heures totales fonctionnement arbre
    TAG_NEED_SERVICE = "M02018"      # Need Service Galdi
    TAG_LUBE_ALARM = "M00949"        # Alarme lubrification non confirmée
    TAG_RUN = "M00175"               # Machine en production
    TAG_MANUAL_FILL = "M00791"       # Remplissage manuel réservoir (optionnel)

    # Paramètres
    CYCLE_TOLERANCE = 0.2            # 20% de tolérance sur intervalle
    ENCRASSEMENT_THRESHOLD = 2       # Nombre de fronts descendants I00035 par cycle
    ENCRASSEMENT_CONSECUTIVE = 3     # Cycles consécutifs au-dessus → alerte
    HOURS_SINCE_REFILL_WARNING = 500 # Heures avant alerte vidange
    ALARM_COUNT_WINDOW_DAYS = 30     # Fenêtre pour compter les alarmes M00949
    ALARM_COUNT_WARNING = 5          # 5 alarmes en 30 jours → alerte

    # Seuils alerte F/G
    ALERT_COOLDOWN_MIN = 60          # Anti-spam (1h)

    def __init__(self):
        super().__init__()
        # Historique des fins de lubrification (timestamp)
        self._lube_end_times: Deque[datetime] = deque(maxlen=100)
        # Pour chaque cycle, nombre de fronts descendants I00035
        self._cycle_fault_counts: Deque[int] = deque(maxlen=50)
        # Compteur temporaire pour le cycle en cours
        self._current_cycle_faults = 0
        # État précédent de I00035 (pour détection front descendant)
        self._last_confirm_state = False
        # État précédent de M00783 (pour détection front montant)
        self._last_lube_end_state = False
        # État précédent de M00780 (pour savoir si on est en lubrification)
        self._last_lube_active_state = False
        # Dernière valeur de R02603 lors du dernier remplissage manuel
        self._last_refill_hours = 0.0
        # Flag pour initialisation
        self._refill_initialized = False
        # Compteur de cycles consécutifs anormaux
        self._consecutive_bad_cycles = 0
        # Dernière alerte (timestamp)
        self._last_alert_time: Optional[datetime] = None
        # Features ML
        self.regularite_cycle_lubrification = None
        self.nb_coupures_confirmation = None

    def is_active(self, cache) -> bool:
        """Actif si machine en production (M00175 = 1)."""
        run = self._read_bool(cache, self.TAG_RUN)
        return run

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter historique global
        for tag in [self.TAG_LUBE_CONFIRM, self.TAG_LUBE_ACTIVE, self.TAG_LUBE_END,
                    self.TAG_PAUSE_TIME_SET, self.TAG_LUBE_DUR_SET, self.TAG_PAUSE_ELAPSED,
                    self.TAG_TIME_REMAINING, self.TAG_HOURS_TOTAL, self.TAG_NEED_SERVICE,
                    self.TAG_LUBE_ALARM, self.TAG_RUN, self.TAG_MANUAL_FILL]:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Récupération valeurs
        lube_active = self._read_bool(cache, self.TAG_LUBE_ACTIVE)
        confirm = self._read_bool(cache, self.TAG_LUBE_CONFIRM)
        lube_end = self._read_bool(cache, self.TAG_LUBE_END)
        if lube_active is None or confirm is None or lube_end is None:
            return None

        # 3. Détection fronts descendants de I00035 pendant lubrification active
        if lube_active:
            # Pendant la lubrification, on surveille les pertes de confirmation
            if not confirm and self._last_confirm_state:
                self._current_cycle_faults += 1
        else:
            # Hors lubrification, on reset le compteur quand on passe à inactif
            # On stockera le résultat à la fin du cycle via M00783.
            pass
        self._last_confirm_state = confirm

        # 4. Détection fin de cycle (front montant M00783)
        if lube_end and not self._last_lube_end_state:
            # Fin d'un cycle de lubrification
            # Enregistrer le timestamp
            self._lube_end_times.append(now)
            # Enregistrer le nombre de défauts de ce cycle
            self._cycle_fault_counts.append(self._current_cycle_faults)
            # Logique d'encrassement : checks sur les derniers cycles
            if len(self._cycle_fault_counts) >= self.ENCRASSEMENT_CONSECUTIVE:
                last_counts = list(self._cycle_fault_counts)[-self.ENCRASSEMENT_CONSECUTIVE:]
                # Si tous les cycles consécutifs dépassent le seuil
                if all(cnt >= self.ENCRASSEMENT_THRESHOLD for cnt in last_counts):
                    # Alerte encrassement
                    severity = "WARNING"
                    msg = (f"Encrassement buse/pompe détecté : {last_counts[-1]} coupures "
                           f"sur {self.ENCRASSEMENT_CONSECUTIVE} cycles consécutifs")
                    if self._can_emit_alert():
                        self._last_alert_time = now
                        return self._build_result("WARNING", msg, value=last_counts[-1])

            # Réinitialiser compteur pour le prochain cycle
            self._current_cycle_faults = 0

            # Exposer nb_coupures_confirmation = cumul des coupures du dernier cycle terminé
            self.nb_coupures_confirmation = float(
                self._cycle_fault_counts[-1] if self._cycle_fault_counts else 0
            )

            # Vérification de régularité des cycles
            if len(self._lube_end_times) >= 2:
                last_cycle = self._lube_end_times[-2]
                this_cycle = self._lube_end_times[-1]
                interval_min = (this_cycle - last_cycle).total_seconds() / 60.0
                set_interval = self._read_float(cache, self.TAG_PAUSE_TIME_SET)
                if set_interval is not None and set_interval > 0:
                    # regularite : ratio intervalle_mesuré / consigne (1.0 = parfait)
                    self.regularite_cycle_lubrification = interval_min / set_interval
                    if interval_min > set_interval * (1 + self.CYCLE_TOLERANCE):
                        severity = "WARNING"
                        msg = (f"Cycle de lubrification anormal : intervalle {interval_min:.1f} min "
                               f"> consigne {set_interval:.0f} min (+{self.CYCLE_TOLERANCE*100:.0f}%)")
                        if self._can_emit_alert():
                            self._last_alert_time = now
                            return self._build_result(severity, msg, value=interval_min)
                    elif interval_min < set_interval * (1 - self.CYCLE_TOLERANCE):
                        severity = "WARNING"
                        msg = (f"Cycle trop court : {interval_min:.1f} min < {set_interval:.0f} min")
                        if self._can_emit_alert():
                            self._last_alert_time = now
                            return self._build_result(severity, msg, value=interval_min)

        self._last_lube_end_state = lube_end
        self._last_lube_active_state = lube_active

        # 5. Anticipation par compteur d'heures (R02603)
        hours = self._read_float(cache, self.TAG_HOURS_TOTAL)
        if hours is not None:
            # Détection de remplissage manuel : par tag M00791 ou par intervention IHM
            # Si on dispose d'un tag, on peut le lire ; sinon on peut initialiser la première valeur
            fill_detected = self._read_bool(cache, self.TAG_MANUAL_FILL)
            if not self._refill_initialized:
                # Première exécution : on considère que le réservoir vient d'être rempli
                self._last_refill_hours = hours
                self._refill_initialized = True
            elif fill_detected:
                # Opérateur a rempli le réservoir (front montant non géré ici, on pourrait améliorer)
                self._last_refill_hours = hours
                self._logger.info(f"Remplissage réservoir détecté à {hours} heures")

            # Vérification si plus de 500h depuis dernier remplissage
            if self._refill_initialized and (hours - self._last_refill_hours) > self.HOURS_SINCE_REFILL_WARNING:
                pass  # non requise comme feature ML
                severity = "WARNING"
                msg = (f"Réservoir lubrifiant : plus de {self.HOURS_SINCE_REFILL_WARNING} h "
                       f"depuis dernier remplissage ({self._last_refill_hours:.1f} h) → vidange recommandée")
                if self._can_emit_alert():
                    self._last_alert_time = now
                    return self._build_result(severity, msg, value=hours - self._last_refill_hours)

        # 6. Utilisation du bit Need Service (M02018)
        need_service = self._read_bool(cache, self.TAG_NEED_SERVICE)
        if need_service:
            severity = "WARNING"
            msg = "Maintenance préventive requise (Need Service Galdi) → révision générale"
            if self._can_emit_alert():
                self._last_alert_time = now
                return self._build_result(severity, msg, value=1.0)

        # 7. Surveillance des alarmes M00949 (défaut de confirmation)
        # On peut compter le nombre d'occurrences sur fenêtre glissante
        # Pour simplifier, on lit le bit et on stocke dans un historique si front montant
        lube_alarm = self._read_bool(cache, self.TAG_LUBE_ALARM)
        pass  # non requise comme feature ML
        if not hasattr(self, '_last_alarm_state'):
            self._last_alarm_state = False
        if lube_alarm and not self._last_alarm_state:
            # Nouvelle alarme, on enregistre le timestamp
            if not hasattr(self, '_alarm_timestamps'):
                self._alarm_timestamps = deque(maxlen=100)
            self._alarm_timestamps.append(now)
            # Nettoyer les anciennes (>30 jours)
            cutoff = now - timedelta(days=self.ALARM_COUNT_WINDOW_DAYS)
            while self._alarm_timestamps and self._alarm_timestamps[0] < cutoff:
                self._alarm_timestamps.popleft()
            # Vérifier si plus de 5 alarmes sur 30 jours
            if len(self._alarm_timestamps) >= self.ALARM_COUNT_WARNING:
                severity = "WARNING"
                msg = (f"Multiples alarmes M00949 ({len(self._alarm_timestamps)} en "
                       f"{self.ALARM_COUNT_WINDOW_DAYS} jours) → vérifier capteur I00035")
                if self._can_emit_alert():
                    self._last_alert_time = now
                    return self._build_result(severity, msg, value=len(self._alarm_timestamps))
        self._last_alarm_state = lube_alarm

        return None

    def _build_result(self, severity: str, message: str, value: float = 0.0) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Convoyeur lubrification",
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
        msg = "Le convoyeur n'a pas été lubrifié depuis {X}h. Lubrification recommandée."
        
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