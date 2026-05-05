"""
app/prediction/scenarios/chargement/rupture_stock_cartons.py

Scénario Niv2 (pause auto) : Rupture stock magasin cartons.

Estime le temps restant avant épuisement des cartons lorsque le capteur
de bas niveau (M01010 / M01011) est actif, et alerte l'opérateur.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Optional

from app.prediction.base_scenario import BaseScenario, PredictionResult


class RuptureStockCartons(BaseScenario):
    scenario_nom = "rupture_stock_cartons"
    module = "chargement"
    panne_cible = "Rupture stock cartons"
    niveau = "Niv2"  # pause automatique

    # Tags PLC
    TAG_RUN = "M00175"               # Machine en production (1 = cycle actif)
    TAG_LOW_STOCK_L1 = "M01010"      # Bas niveau magasin L1
    TAG_LOW_STOCK_L2 = "M01011"      # Bas niveau magasin L2
    TAG_EMPTY_STOCK = "M00838"       # Magasin totalement vide
    TAG_WAITING = "M02138"           # En attente de cartons (optionnel)
    TAG_L1_ACTIVE = "M00121"         # Ligne 1 active
    TAG_L2_ACTIVE = "M00122"         # Ligne 2 active

    # Paramètres
    STOCK_LOW_LEVEL_REMAINING = 500   # Nombre de cartons restants quand bas niveau s'active
    CARDBOARDS_PER_CYCLE = 2         # Par défaut, 2 cartons par cycle (L1+L2)
    CADENCE_WINDOW_CYCLES = 10        # Fenêtre glissante pour calculer la cadence
    MIN_CYCLES_FOR_CADENCE = 5        # Nombre minimal de cycles pour calcul valide
    WARNING_MINUTES = 15              # Alerte préventive (< 15 min)
    CRITICAL_MINUTES = 2              # Alerte renforcée (< 2 min)
    ALERT_COOLDOWN_MINUTES = 5        # Anti-spam avant réalerte
    UPDATE_INTERVAL_SECONDS = 10      # Fréquence de mise à jour (évite spam CPU)

    def __init__(self):
        super().__init__()
        # Historique des timestamps des cycles (fronts descendants de M00175)
        self._cycle_timestamps: Deque[datetime] = deque(maxlen=self.CADENCE_WINDOW_CYCLES)
        # État précédent de M00175 pour détection front descendant
        self._last_run_state = False
        # Flags pour éviter les alertes multiples par seuil
        self._low_level_triggered = False   # M01010 ou M01011 déjà passé à 1
        self._last_alert_minutes = None      # Dernier seuil de temps déclenché
        self._last_alert_time = None         # Dernier horodatage d'alerte envoyée
        self._last_update_time = None        # Pour limiter la fréquence de calcul

    def is_active(self, cache) -> bool:
        """
        Le scénario est actif si la machine existe et que le stock n'est pas déjà vide.
        On s'active dès qu'on peut potentiellement détecter un bas niveau.
        """
        empty = self._read_bool(cache, self.TAG_EMPTY_STOCK)
        # S'il est déjà vide, inutile (la machine est arrêtée)
        return not empty

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _compute_cadence_cpm(self) -> Optional[float]:
        """
        Calcule la cadence en cycles par minute à partir des timestamps des derniers cycles.
        Retourne None si pas assez de données.
        """
        if len(self._cycle_timestamps) < self.MIN_CYCLES_FOR_CADENCE:
            return None
        cycles = len(self._cycle_timestamps)
        time_span = (self._cycle_timestamps[-1] - self._cycle_timestamps[0]).total_seconds() / 60.0
        if time_span <= 0:
            return None
        return cycles / time_span

    def _get_active_lines_count(self, cache) -> int:
        """
        Retourne le nombre de lignes actives (1 ou 2) pour ajuster la consommation.
        """
        l1 = self._read_bool(cache, self.TAG_L1_ACTIVE)
        l2 = self._read_bool(cache, self.TAG_L2_ACTIVE)
        count = 0
        if l1 is not None and l1:
            count += 1
        if l2 is not None and l2:
            count += 1
        # Si aucun tag présent, on suppose 2 lignes
        return count if count > 0 else 2

    def _can_send_alert(self, severity: str, remaining_min: float) -> bool:
        """
        Anti-spam : n'alerter que lorsque le seuil franchi change
        ou si le cooldown global est dépassé.
        """
        now = datetime.now()
        # Cooldown global
        if self._last_alert_time:
            elapsed = (now - self._last_alert_time).total_seconds() / 60.0
            if elapsed < self.ALERT_COOLDOWN_MINUTES:
                return False

        # Seuil actuel : on ne veut pas répéter la même sévérité en continu
        current_threshold = None
        if remaining_min < self.CRITICAL_MINUTES:
            current_threshold = "CRITICAL"
        elif remaining_min < self.WARNING_MINUTES:
            current_threshold = "WARNING"
        else:
            current_threshold = "OK"

        if self._last_alert_minutes == current_threshold:
            # Même seuil, on attend le cooldown global (déjà testé)
            # On autorise tout de même si le cooldown est passé
            pass

        self._last_alert_minutes = current_threshold
        self._last_alert_time = now
        return True

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # Limiter la fréquence des calculs lourds pour ne pas surcharger
        if self._last_update_time:
            if (now - self._last_update_time).total_seconds() < self.UPDATE_INTERVAL_SECONDS:
                return None
        self._last_update_time = now

        # 1. Alimenter l'historique des tags pour le modèle global
        for tag in [self.TAG_RUN, self.TAG_LOW_STOCK_L1, self.TAG_LOW_STOCK_L2,
                    self.TAG_EMPTY_STOCK, self.TAG_WAITING, self.TAG_L1_ACTIVE, self.TAG_L2_ACTIVE]:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Détection des cycles de production (front descendant de M00175)
        run_val = self._read_float(cache, self.TAG_RUN)
        if run_val is not None:
            current_run = (run_val != 0)
            if not current_run and self._last_run_state:
                # Fin de cycle : enregistrer le timestamp
                self._cycle_timestamps.append(now)
            self._last_run_state = current_run

        # 3. Vérifier si l'alarme bas niveau (M01010 ou M01011) est active
        low_l1 = self._read_bool(cache, self.TAG_LOW_STOCK_L1)
        low_l2 = self._read_bool(cache, self.TAG_LOW_STOCK_L2)
        low_active = (low_l1 or low_l2)

        if not low_active:
            # Pas d'alerte bas niveau, on reset les flags et on sort
            self._low_level_triggered = False
            self._last_alert_minutes = None
            return None

        # 4. Bas niveau détecté : si c'est la première fois, on initialise
        if not self._low_level_triggered:
            self._low_level_triggered = True
            # Réinitialiser l'historique de cadence pour éviter des valeurs obsolètes
            # (on pourrait aussi conserver, mais au moment du bas niveau, on recalcule)

        # 5. Calcul de la cadence actuelle (cycles/min)
        cadence_cpm = self._compute_cadence_cpm()
        if cadence_cpm is None or cadence_cpm <= 0:
            self._logger.debug("Cadence insuffisante pour estimer le temps restant")
            return None

        # 6. Nombre de cartons consommés par minute
        active_lines = self._get_active_lines_count(cache)
        cards_per_cycle = active_lines  # une ligne consomme 1 carton par cycle
        if cards_per_cycle <= 0:
            cards_per_cycle = 1

        consumption_cards_per_min = cadence_cpm * cards_per_cycle
        if consumption_cards_per_min <= 0:
            return None

        # 7. Temps restant (minutes)
        remaining_min = self.STOCK_LOW_LEVEL_REMAINING / consumption_cards_per_min

        # 8. Déterminer la sévérité
        if remaining_min < self.CRITICAL_MINUTES:
            severity = "CRITICAL"
        elif remaining_min < self.WARNING_MINUTES:
            severity = "WARNING"
        else:
            # Pas d'alerte si plus de 15 minutes
            return None

        # 9. Anti-spam
        if not self._can_send_alert(severity, remaining_min):
            return None

        # 10. Construire le message et le résultat
        message = (f"⚠️ STOCK CARTONS BAS - Ligne(s) active(s): {active_lines} | "
                   f"Cadence: {cadence_cpm:.1f} cycles/min | "
                   f"Consommation: {consumption_cards_per_min:.1f} cartons/min | "
                   f"Stock restant estimé: {self.STOCK_LOW_LEVEL_REMAINING} cartons | "
                   f"Autonomie: {remaining_min:.0f} min")

        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant="Magasin cartons",
            niveau=self.niveau,
            severite=severity,
            valeur_actuelle=remaining_min,
            valeur_normale=float(self.WARNING_MINUTES),
            tendance=0.0,
            temps_restant_min=remaining_min,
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
        msg = "Le stock de cartons approche du seuil critique."
        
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