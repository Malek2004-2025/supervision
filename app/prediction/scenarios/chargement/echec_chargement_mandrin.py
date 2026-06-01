"""
app/prediction/scenarios/chargement/echec_chargement_mandrin.py

Scénario Niv1 : Taux d'échec chargement mandrin (cartons)

Surveille les échecs de chargement des cartons sur les mandrins (L1/L2),
calcule un taux glissant (200 cycles) et détecte les dérives.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

from app.prediction.base_scenario import BaseScenario, PredictionResult


class EchecChargementMandrin(BaseScenario):
    scenario_nom = "echec_chargement_mandrin"
    module = "chargement"
    panne_cible = "Échec chargement mandrin"
    niveau = "Niv1"

    # Tags PLC
    TAG_PHASE_FILL = "M00642"          # Phase de remplissage (1 = cycle actif)
    TAG_FAIL_TYPE1_L1 = "M00952"       # Carton bloqué L1
    TAG_FAIL_TYPE1_L2 = "M00953"       # Carton bloqué L2
    TAG_FAIL_TYPE2_L1 = "M00958"       # Absence carton L1
    TAG_FAIL_TYPE2_L2 = "M00959"       # Absence carton L2
    TAG_OK_CYCLES_L1 = "R01498"        # Compteur OK L1 (optionnel)
    TAG_OK_CYCLES_L2 = "R01500"        # Compteur OK L2
    TAG_RUN = "M00175"                 # Machine en production
    TAG_L1_ACTIVE = "M00121"           # RG250 (L1 active)
    TAG_L2_ACTIVE = "M00122"           # L2 active (à confirmer, sinon on déduit)

    # Fenêtre glissante pour taux d'échec (nombre de cycles)
    SLIDING_WINDOW_CYCLES = 200
    # Seuil d'alerte pour taux d'échec (%)
    FAIL_RATE_WARNING_PERCENT = 1.0    # 1% → WARNING
    FAIL_RATE_CRITICAL_PERCENT = 3.0   # 3% → CRITICAL
    # Seuil de déséquilibre (ratio)
    IMBALANCE_RATIO = 2.0              # taux_L1 > taux_L2 * 2
    # Nombre de périodes consécutives pour tendance (jours ou tranches)
    TREND_PERIODS = 3
    # Période d'échantillonnage pour la tendance (en cycles)
    TREND_SAMPLE_CYCLES = 100
    # Capacité de stockage des taux pour tendance
    TREND_HISTORY_SIZE = 30

    # Anti-spam (minutes)
    ALERT_COOLDOWN_MINUTES = 15

    def __init__(self):
        super().__init__()
        # État précédent de M00642 pour détection front descendant
        self._last_phase_state = False
        # Compteurs absolus (si tags compteurs OK non utilisés)
        self._cycle_counter = {"L1": 0, "L2": 0}
        # Fenêtre glissante des résultats (True = échec, False = succès) pour chaque ligne
        self._sliding_window: Dict[str, Deque[bool]] = {
            "L1": deque(maxlen=self.SLIDING_WINDOW_CYCLES),
            "L2": deque(maxlen=self.SLIDING_WINDOW_CYCLES),
        }
        # Stockage des taux pour tendance (échantillonnage tous les TREND_SAMPLE_CYCLES cycles)
        self._trend_samples: Dict[str, Deque[Tuple[datetime, float]]] = {
            "L1": deque(maxlen=self.TREND_HISTORY_SIZE),
            "L2": deque(maxlen=self.TREND_HISTORY_SIZE),
        }
        # Dernier compteur de cycles pour savoir quand échantillonner
        self._last_trend_cycle: Dict[str, int] = {"L1": 0, "L2": 0}
        # Détection des échecs pendant le cycle (on lit les bits à la fin)
        # Pas besoin d'état intermédiaire car on lit directement à la fin du cycle
        # Dernière alerte
        self._last_alert_time: Optional[datetime] = None
        self.taux_echec_L1 = None
        self.taux_echec_L2 = None
        self.desequilibre_L1_L2 = None
        self.tendance_echec = None

    def is_active(self, cache) -> bool:
        """Actif si machine en production (M00175 = 1)."""
        run = self._read_bool(cache, self.TAG_RUN)
        return run

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        """Alimente l'historique des tags bruts."""
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _is_l2_active(self, cache) -> bool:
        """Détermine si la ligne 2 est active (selon M00122 ou par défaut)."""
        # Si le tag M00122 existe, on l'utilise, sinon on suppose L2 active si RG250 et autre condition
        l2 = self._read_bool(cache, "M00122")
        if l2 is not None:
            return l2
        # Fallback : on considère L2 active par défaut (car machine RG250 double ligne)
        # On peut aussi regarder la présence de compteurs, mais on simplifie
        return True

    def _get_failure_bits(self, cache, line: str) -> Tuple[bool, bool]:
        """
        Retourne (type1_failure, type2_failure) pour la ligne donnée.
        Type1 = carton bloqué, Type2 = absence carton.
        """
        if line == "L1":
            fail_type1 = self._read_bool(cache, self.TAG_FAIL_TYPE1_L1)
            fail_type2 = self._read_bool(cache, self.TAG_FAIL_TYPE2_L1)
        else:  # L2
            fail_type1 = self._read_bool(cache, self.TAG_FAIL_TYPE1_L2)
            fail_type2 = self._read_bool(cache, self.TAG_FAIL_TYPE2_L2)
        return (fail_type1, fail_type2)

    def _compute_fail_rate(self, line: str) -> float:
        """Calcule le taux d'échec (%) sur la fenêtre glissante."""
        window = self._sliding_window[line]
        if len(window) == 0:
            return 0.0
        fail_count = sum(1 for x in window if x)
        return (fail_count / len(window)) * 100.0

    def _compute_separate_rates(self, line: str, type1_history: List[bool], type2_history: List[bool]) -> Tuple[float, float]:
        """
        Calcule les taux séparés pour type1 et type2 sur l'historique.
        On ne stocke pas séparément dans ce scénario par simplicité, on peut calculer
        à partir des flags stockés. On va stocker une tuple (type1, type2) dans une autre deque.
        Pour ne pas surcharger, on stockera éventuellement dans un attribut supplémentaire.
        """
        # Option : on pourrait stocker les types dans une deque séparée. Ici on retourne juste des valeurs
        # Par défaut, on ne fait pas la distinction fine (on pourrait l'ajouter)
        # On laisse pour l'instant simple
        return (0.0, 0.0)

    def _update_trend(self, line: str, current_rate: float, now: datetime, total_cycles: int) -> None:
        """Échantillonne le taux tous les TREND_SAMPLE_CYCLES cycles pour analyse de tendance."""
        cycles_since_last = total_cycles - self._last_trend_cycle[line]
        if cycles_since_last >= self.TREND_SAMPLE_CYCLES:
            self._trend_samples[line].append((now, current_rate))
            self._last_trend_cycle[line] = total_cycles

    def _detect_trend(self, line: str) -> bool:
        """
        Détecte si le taux d'échec augmente sur TREND_PERIODS échantillons consécutifs.
        Retourne True si tendance haussière confirmée.
        """
        samples = list(self._trend_samples[line])
        if len(samples) < self.TREND_PERIODS:
            return False
        # Prendre les 3 derniers
        last_three = samples[-self.TREND_PERIODS:]
        rates = [r for _, r in last_three]
        # Vérifier augmentation stricte
        return all(rates[i] < rates[i+1] for i in range(len(rates)-1))

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MINUTES

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # Alimenter historique global
        for tag in [self.TAG_PHASE_FILL, self.TAG_FAIL_TYPE1_L1, self.TAG_FAIL_TYPE1_L2,
                    self.TAG_FAIL_TYPE2_L1, self.TAG_FAIL_TYPE2_L2, self.TAG_RUN,
                    self.TAG_OK_CYCLES_L1, self.TAG_OK_CYCLES_L2, "M00121", "M00122"]:
            self._feed_tag_history(cache, tag_history, tag)

        # Lire phase de remplissage
        phase_tv = cache.get_with_metadata(self.TAG_PHASE_FILL)
        if phase_tv is None:
            return None
        current_phase = (phase_tv.value != 0)

        # Détection front descendant (fin de cycle)
        if not current_phase and self._last_phase_state:
            # Fin d'un cycle. Il faut déterminer pour quelle(s) ligne(s) ce cycle était actif.
            # Sur RG250, les deux lignes peuvent être actives simultanément. On va traiter L1 et L2 indépendamment.
            # On considère qu'un cycle vient de se terminer pour les lignes actives.
            # L'idéal serait de savoir quelle ligne vient de finir. Mais dans le PLC, M00642 est commun ?
            # À défaut, on va utiliser les compteurs de cycles OK pour incrémenter cycliquement.
            # Méthode simple : utiliser les compteurs R01498/R01500 pour détecter incrémentation.
            # Ou bien on ignore la notion de cycle par ligne et on traite toute fin de cycle commune.
            # On va adopter une approche plus robuste : on lit les compteurs OK (si disponibles) et on détecte
            # leur incrémentation. Sinon, on utilise M00642 avec l'hypothèse que chaque front descendant
            # correspond à un cycle pour toutes les lignes actives.
            # Pour simplifier, on utilise les compteurs OK.
            ok_l1 = self._read_float(cache, self.TAG_OK_CYCLES_L1)
            ok_l2 = self._read_float(cache, self.TAG_OK_CYCLES_L2)
            # Si les compteurs sont absents, on incrémente manuellement à chaque front.
            if ok_l1 is not None:
                # Détecter incrémentation depuis dernier appel
                if not hasattr(self, '_last_ok_l1'):
                    self._last_ok_l1 = ok_l1
                if ok_l1 > self._last_ok_l1:
                    # Un cycle L1 s'est produit
                    self._register_cycle("L1", cache)
                self._last_ok_l1 = ok_l1
            else:
                # Pas de compteur, on considère que chaque front descendant est un cycle pour L1 si active
                if self._is_l2_active(cache):  # On considère L1 toujours active? ou via M00121
                    self._register_cycle("L1", cache)

            if ok_l2 is not None and self._is_l2_active(cache):
                if not hasattr(self, '_last_ok_l2'):
                    self._last_ok_l2 = ok_l2
                if ok_l2 > self._last_ok_l2:
                    self._register_cycle("L2", cache)
                self._last_ok_l2 = ok_l2
            elif self._is_l2_active(cache):
                # Pas de compteur, on utilise front descendant aussi pour L2
                self._register_cycle("L2", cache)

        self._last_phase_state = current_phase

        # Évaluer les taux et générer alerte si besoin
        return self._evaluate_alerts(cache, now)

    def _register_cycle(self, line: str, cache) -> None:
        """Enregistre un cycle pour une ligne, vérifie les échecs."""
        # Lire les bits d'échec pour cette ligne
        fail_type1, fail_type2 = self._get_failure_bits(cache, line)
        is_failure = fail_type1 or fail_type2
        # Stocker dans fenêtre glissante
        self._sliding_window[line].append(is_failure)
        # Mettre à jour compteur absolu
        self._cycle_counter[line] += 1
        # Échantillonner pour tendance (tous les N cycles)
        current_rate = self._compute_fail_rate(line)
        self._update_trend(line, current_rate, datetime.now(), self._cycle_counter[line])

    def _evaluate_alerts(self, cache, now: datetime) -> Optional[PredictionResult]:
        """Évalue les conditions d'alerte pour les deux lignes."""
        l2_active = self._is_l2_active(cache)
        rates = {"L1": self._compute_fail_rate("L1"),
                 "L2": self._compute_fail_rate("L2") if l2_active else 0.0}
        self.taux_echec_L1 = rates["L1"]
        self.taux_echec_L2 = rates["L2"]
        # déséquilibre : ratio max/min entre les deux lignes, 0 si non calculable
        if l2_active and rates["L2"] > 0:
            self.desequilibre_L1_L2 = rates["L1"] / rates["L2"]
        elif l2_active and rates["L1"] > 0:
            self.desequilibre_L1_L2 = rates["L2"] / rates["L1"]
        else:
            self.desequilibre_L1_L2 = 0.0
        # tendance haussière confirmée sur au moins une ligne
        self.tendance_echec = 1.0 if any(
            self._detect_trend(ln) for ln in (["L1", "L2"] if l2_active else ["L1"])
        ) else 0.0
        primary_line = None
        severity = None
        message = ""
        details = []

        # Règle 1: taux d'échec absolu
        for line, rate in rates.items():
            if line == "L2" and not l2_active:
                continue
            if rate >= self.FAIL_RATE_CRITICAL_PERCENT:
                sev = "CRITICAL"
                details.append(f"{line}: taux échec {rate:.2f}% (critique)")
            elif rate >= self.FAIL_RATE_WARNING_PERCENT:
                sev = "WARNING"
                details.append(f"{line}: taux échec {rate:.2f}% (warning)")
            else:
                continue
            # Retenir la ligne avec la sévérité la plus haute
            if primary_line is None or (sev == "CRITICAL" and severity != "CRITICAL"):
                primary_line = line
                severity = sev

        # Règle 2: déséquilibre entre lignes
        if l2_active and rates["L1"] > 0 and rates["L2"] > 0:
            if rates["L1"] >= self.FAIL_RATE_WARNING_PERCENT and rates["L1"] > self.IMBALANCE_RATIO * rates["L2"]:
                details.append(f"Déséquilibre: L1={rates['L1']:.2f}% > {self.IMBALANCE_RATIO}x L2={rates['L2']:.2f}%")
                if primary_line is None:
                    primary_line = "L1"
                    severity = "WARNING"
            elif rates["L2"] >= self.FAIL_RATE_WARNING_PERCENT and rates["L2"] > self.IMBALANCE_RATIO * rates["L1"]:
                details.append(f"Déséquilibre: L2={rates['L2']:.2f}% > {self.IMBALANCE_RATIO}x L1={rates['L1']:.2f}%")
                if primary_line is None:
                    primary_line = "L2"
                    severity = "WARNING"

        # Règle 3: tendance haussière confirmée
        for line in ["L1", "L2"]:
            if line == "L2" and not l2_active:
                continue
            if self._detect_trend(line):
                trend_rate = self._trend_samples[line][-1][1] if self._trend_samples[line] else 0.0
                details.append(f"Tendance haussière confirmée sur {line} (taux actuel {trend_rate:.2f}%)")
                if primary_line is None:
                    primary_line = line
                    severity = "WARNING"  # ou INFO selon préférence
                elif severity == "INFO":
                    severity = "WARNING"

        # Si aucune anomalie
        if not details:
            return None

        # Anti-spam
        if not self._can_emit_alert():
            self._logger.debug("Alerte bloquée par cooldown")
            return None
        self._last_alert_time = now

        # Construire le message
        message = f"⚠️ ÉCHEC CHARGEMENT MANDRIN - {primary_line} | " + " | ".join(details)
        # Prendre la valeur la plus représentative : taux d'échec de la ligne primaire
        value = rates.get(primary_line, 0.0)

        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant=f"Mandrin {primary_line}",
            niveau=self.niveau,
            severite=severity or "WARNING",
            valeur_actuelle=value,
            valeur_normale=self.FAIL_RATE_WARNING_PERCENT,
            tendance=0.0,  # pas de tendance unique ici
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
        msg = "Le taux d'échec de chargement carton augmente sur la ligne {L}."
        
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