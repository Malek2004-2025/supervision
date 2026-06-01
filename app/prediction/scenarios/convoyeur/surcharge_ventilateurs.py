"""
app/prediction/scenarios/convoyeur/surcharge_ventilateurs.py

Scénario Niv1 (arrêt complet) : Surcharge ventilateurs et auxiliaires.

Surveille la fréquence de déclenchement des relais de surcharge thermique
(pas de mesure analogique, uniquement binaire) pour anticiper l'usure.
"""

from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

from app.prediction.base_scenario import BaseScenario, PredictionResult


class SurchargeVentilateurs(BaseScenario):
    scenario_nom = "surcharge_ventilateurs"
    module = "convoyeur"
    panne_cible = "Surcharge ventilateurs"
    niveau = "Niv1"

    # Mapping des ventilateurs : (tag_entree, bit_alarme, description)
    VENTILATEURS = [
        ("I00056", "M00934", "Ventilateur chauffage fond"),
        ("I00011", "M00936", "Ventilateur chauffage général"),
        ("I00012", "M00937", "Ventilateur stérilisation"),
        ("I00057", "M00938", "Ventilateur chauffage sommet"),
        ("I00076", "M00973", "Ventilateur tunnel"),
        ("I00010", "M00935", "Pompe à vide"),
        ("I00055", "M00940", "Moteur rail inférieur"),
        ("I00058", "M00970", "Moteur chaîne sortie"),
        ("I00049", "M00980", "Pompe CIP"),
        ("I00009", "M00933", "Moteur principal (variateur)"),
    ]

    # Tag température ambiante (optionnel, à configurer selon capteur disponible)
    TAG_TEMP_AMBIANTE = "R10001"      # Exemple, à adapter

    # Fenêtres de comptage et seuils
    COUNT_WINDOW_HOURS = 24            # Fenêtre glissante de 24h
    COUNT_ALERT_THRESHOLD = 3          # >3 déclenchements en 24h → WARNING
    COUNT_CRITICAL_THRESHOLD = 6       # >6 → CRITICAL

    # Fenêtre MTBF (jours)
    MTBF_WINDOW_DAYS = 7               # Intervalle moyen sur 7 jours
    MIN_EVENTS_FOR_MTBF = 3
    MTBF_DECREASE_RATIO = 0.3          # Baisse de 30% par rapport à historique 30j

    # Règle métier – urgence
    URGENT_WINDOW_HOURS = 4
    URGENT_COUNT = 2                   # 2 déclenchements en 4h → CRITICAL

    # Seuil température pour corrélation (au‑dessus, on considère chaleur externe)
    TEMP_HIGH_THRESHOLD = 35.0         # °C

    # Anti-spam global
    ALERT_COOLDOWN_MIN = 60            # Une alerte par heure max

    def __init__(self):
        super().__init__()
        # Historique des déclenchements par ventilateur : list of datetime
        self._trips: Dict[str, Deque[datetime]] = {}
        for name in self._get_names():
            self._trips[name] = deque(maxlen=500)

        # Dernier état de chaque alarme pour détection front montant
        self._last_state: Dict[str, bool] = {}
        for name in self._get_names():
            self._last_state[name] = False

        # Dernière alerte émise (timestamp)
        self._last_alert_time: Optional[datetime] = None
        # Features ML
        self.max_freq_declench_ventilateurs = None
        self.mtbf_ratio_ventilateurs = None

    def _get_names(self) -> List[str]:
        """Retourne la liste des noms des ventilateurs (description)."""
        return [desc for _, _, desc in self.VENTILATEURS]

    def _get_tag_info(self, desc: str) -> Tuple[str, str]:
        """Retourne (input_tag, alarm_tag) pour un ventilateur donné."""
        for inp, alm, dsc in self.VENTILATEURS:
            if dsc == desc:
                return inp, alm
        return ("", "")

    def is_active(self, cache) -> bool:
        """Toujours actif – surveille en permanence les déclenchements."""
        return True

    def _feed_tag_history(self, cache, tag_history, tag: str) -> None:
        self._feed_history_from_cache(cache, tag_history, tag, window_seconds=86400)

    def _can_emit_alert(self) -> bool:
        if self._last_alert_time is None:
            return True
        elapsed = (datetime.now() - self._last_alert_time).total_seconds() / 60.0
        return elapsed >= self.ALERT_COOLDOWN_MIN

    def _count_in_window(self, name: str, hours: float) -> int:
        """Nombre de déclenchements dans les dernières `hours` heures."""
        now = datetime.now()
        cutoff = now - timedelta(hours=hours)
        return sum(1 for ts in self._trips[name] if ts >= cutoff)

    def _compute_mtbf(self, name: str, days: float) -> Optional[float]:
        """MTBF en heures sur la fenêtre glissante de `days` jours."""
        now = datetime.now()
        cutoff = now - timedelta(days=days)
        relevant = [ts for ts in self._trips[name] if ts >= cutoff]
        if len(relevant) < self.MIN_EVENTS_FOR_MTBF:
            return None
        relevant.sort()
        intervals = [(relevant[i+1] - relevant[i]).total_seconds() / 3600.0
                     for i in range(len(relevant)-1)]
        if not intervals:
            return None
        return sum(intervals) / len(intervals)

    def _get_temp_ambiance(self, cache) -> Optional[float]:
        """Lit la température ambiante si le tag existe."""
        return self._read_float(cache, self.TAG_TEMP_AMBIANTE)

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        now = datetime.now()

        # 1. Alimenter l’historique de tous les tags
        all_tags = set()
        for inp, alm, _ in self.VENTILATEURS:
            all_tags.add(inp)
            all_tags.add(alm)
        all_tags.add(self.TAG_TEMP_AMBIANTE)
        for tag in all_tags:
            self._feed_tag_history(cache, tag_history, tag)

        # 2. Lecture des états et détection des fronts montants
        for inp, alm, desc in self.VENTILATEURS:
            # On lit l’entrée TOR (Ixxxx). On peut aussi lire l’alarme Mxxxx.
            # Ixxxx = 1 signifie que le relais thermique est ouvert (défaut).
            value = self._read_bool(cache, inp)
            if value is None:
                # Fallback sur le bit d’alarme si l’entrée n’existe pas
                value = self._read_bool(cache, alm)
            if value is not None and value and not self._last_state[desc]:
                # Nouveau déclenchement
                self._trips[desc].append(now)
                self._logger.debug(f"Déclenchement {desc} à {now}")
            self._last_state[desc] = value if value is not None else False

        # 3. Analyser chaque ventilateur
        best_alert = None
        severity_rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}
        temp = self._get_temp_ambiance(cache)
        is_hot = temp is not None and temp > self.TEMP_HIGH_THRESHOLD

        for desc in self._get_names():
            count_24h = self._count_in_window(desc, self.COUNT_WINDOW_HOURS)
            if count_24h == 0:
                continue

            # Agrégation ML : max freq parmi tous les ventilateurs
            if self.max_freq_declench_ventilateurs is None or count_24h > self.max_freq_declench_ventilateurs:
                self.max_freq_declench_ventilateurs = float(count_24h)

            severity = None
            reason = ""

            count_4h = self._count_in_window(desc, self.URGENT_WINDOW_HOURS)
            if count_4h >= self.URGENT_COUNT:
                severity = "CRITICAL"
                reason = f"{count_4h} déclenchements en < {self.URGENT_WINDOW_HOURS}h"
            elif count_24h >= self.COUNT_CRITICAL_THRESHOLD:
                severity = "CRITICAL"
                reason = f"{count_24h} déclenchements en {self.COUNT_WINDOW_HOURS}h"
            elif count_24h >= self.COUNT_ALERT_THRESHOLD:
                severity = "WARNING"
                reason = f"{count_24h} déclenchements en {self.COUNT_WINDOW_HOURS}h"

            # MTBF
            mtbf_7d = self._compute_mtbf(desc, self.MTBF_WINDOW_DAYS)
            mtbf_30d = self._compute_mtbf(desc, 30)
            if mtbf_7d is not None and mtbf_30d is not None and mtbf_30d > 0:
                ratio = mtbf_7d / mtbf_30d
                # Garder le ratio le plus dégradé (le plus petit) parmi tous les ventilateurs
                if self.mtbf_ratio_ventilateurs is None or ratio < self.mtbf_ratio_ventilateurs:
                    self.mtbf_ratio_ventilateurs = ratio
                decrease = (mtbf_30d - mtbf_7d) / mtbf_30d
                if decrease >= self.MTBF_DECREASE_RATIO:
                    if severity is None:
                        severity = "WARNING"
                    reason = (reason + ", " if reason else "") + \
                             f"MTBF en baisse de {decrease*100:.0f}% (30j→7j)"

            # Corrélation température : si déclenchement par forte chaleur, on atténue
            if severity is not None and is_hot:
                # On ne rétrograde pas une alerte CRITICAL déjà déclarée,
                # mais on peut ajouter un commentaire dans le message final
                reason += " (forte chaleur ambiante, possible atténuation)"

            if severity is not None:
                # Construire un nom de composant lisible
                comp = desc
                message = f"⚠️ VENTILATEUR/AUXILIAIRE - {comp} | {reason}"
                if temp is not None:
                    message += f" | Température ambiante {temp:.1f}°C"

                # On ne garde que l’alerte la plus sévère parmi tous les ventilateurs
                if best_alert is None or severity_rank[severity] > severity_rank[best_alert.severite]:
                    best_alert = self._build_result(severity, comp, message, count_24h)

        # 4. Anti-spam global
        if best_alert is None:
            return None
        if not self._can_emit_alert():
            return None
        self._last_alert_time = now
        return best_alert

    def _build_result(self, severity: str, composant: str, message: str, count: int) -> PredictionResult:
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant=composant,
            niveau=self.niveau,
            severite=severity,
            valeur_actuelle=float(count),
            valeur_normale=float(self.COUNT_ALERT_THRESHOLD),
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
        msg = "Moins de ventilateurs que prévu sont en marche. Vérifier les ventilateurs."
        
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