"""
app/prediction/base_scenario.py

Classe abstraite commune à tous les scénarios de maintenance prédictive.

Rôle :
    Définit le contrat que chaque scénario doit respecter.
    Fournit les utilitaires communs (lecture cache, alimentation historique,
    formatage alertes) pour éviter toute redondance entre scénarios.

Chaque scénario hérite de BaseScenario et implémente uniquement :
    - is_active()  : conditions d'activation (ex: M01246=1 pour stérilisation)
    - compute()    : logique métier de détection

Le reste (lecture cache, alimentation tag_history, logging, format alerte)
est fourni par la classe de base.

Niveaux :
    Niv1 — arrêt complet machine confirmé dans le code PLC
    Niv2 — pause automatique, machine attend condition
    Niv3 — dérive silencieuse, aucun arrêt PLC
    Niv0 — casse brutale sans alarme PLC préalable

Sévérités :
    INFO     — dérive détectée, temps long avant impact
    WARNING  — seuil intermédiaire dépassé, surveiller
    CRITICAL — intervention requise rapidement
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """
    Résultat retourné par compute() d'un scénario.
    None retourné par compute() = pas d'alerte à émettre.
    """
    # Identification
    scenario_nom: str           # 'derive_thermique_sommet'
    module: str                 # 'soudure_sommet'
    composant: str              # 'Chaufferette Top1 L1'
    panne_cible: str            # 'Chauffage sommet' (nom encadrant)

    # Niveau et sévérité
    niveau: str                 # 'Niv1', 'Niv2', 'Niv3', 'Niv0'
    severite: str               # 'INFO', 'WARNING', 'CRITICAL'

    # Valeurs mesurées
    valeur_actuelle: float = 0.0
    valeur_normale: float = 0.0
    tendance: float = 0.0       # pente calculée (unité/seconde ou /minute)
    temps_restant_min: Optional[float] = None  # None si Niv3

    # Message lisible pour le superviseur
    message: str = ""

    # Timestamp du calcul
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Métadonnées pour build_message_simple (zone, ligne, doseur, minutes, etc.)
    meta: dict = field(default_factory=dict)


class BaseScenario(ABC):
    """
    Classe de base pour tous les scénarios de maintenance prédictive.

    Chaque scénario fils doit définir :
        scenario_nom   : identifiant unique du scénario
        module         : module auquel il appartient
        panne_cible    : nom de la panne (terminologie encadrant)
        niveau         : Niv1 / Niv2 / Niv3 / Niv0
        tags_required  : liste des tags PLC nécessaires

    Et implémenter :
        is_active()    : retourne True si le scénario doit s'exécuter
        compute()      : retourne PredictionResult ou None
    """

    # À définir dans chaque scénario fils
    scenario_nom: str = ""
    module: str = ""
    panne_cible: str = ""
    niveau: str = "Niv3"
    tags_required: List[str] = []

    FEATURE_SNAPSHOT_KEYS: List[str] = [
        "sommet_top1_slope_30min",
        "sommet_top2_slope_30min",
        "sommet_top1_pid_avg_15pts",
        "sommet_top2_pid_avg_15pts",
        "sommet_top1_zscore",
        "sommet_top2_zscore",
        "sommet_pid_top1_std_30min",
        "sommet_pid_top2_std_30min",
        "sommet_temp_minus_setpoint_top1",
        "sommet_temp_minus_setpoint_top2",
        "sommet_pression_warning_active",
        "sommet_overtemp_top1_active",
        "sommet_overtemp_top2_active",
        "sonotrode_energy_l1_slope",
        "sonotrode_energy_l2_slope",
        "sonotrode_power_l1_mean",
        "fond_bottom1_slope_30min",
        "fond_bottom2_slope_30min",
        "fond_bottom1_pid_avg_15pts",
        "fond_bottom2_pid_avg_15pts",
        "fond_bottom1_zscore",
        "fond_bottom2_zscore",
        "fond_pid_bottom1_std_30min",
        "fond_pid_bottom2_std_30min",
        "fond_temp_minus_setpoint_bottom1",
        "fond_temp_minus_setpoint_bottom2",
        "steril_zone_n_slope_30min",
        "steril_zone_n_zscore",
        "steril_stabilisation_active",
        "h2o2_pump_cmd_feedback_delta",
        "h2o2_alarm_active",
        "h2o2_pression_slope",
        "h2o2_pression_zscore",
        "ddf_vide_slope",
        "ddf_cip_active",
        "flowmetre_d_delta_std",
        "flowmetre_d_trend_slope",
        "flowmetre_interline_variance_ratio",
        "dosage_reject_rate_l1",
        "dosage_reject_rate_l2",
        "dosage_weight_error_l1",
        "dosage_weight_error_l2",
        "dosage_correction_l1",
        "dosage_correction_l2",
        "vanne_d_feedback_latency_mean",
        "vanne_d_feedback_latency_trend",
        "cuve_level_current",
        "cuve_level_slope",
        "doseur_compensation_l1",
        "doseur_compensation_l2",
        "doseur_compensation_delta_l1l2",
        "conv_speed_vs_cycle_ratio",
        "conv_lube_alarm_active",
        "conv_hours_since_last_lube",
        "rail_position_vs_setpoint",
        "rail_position_slope",
        "vent_run_ratio",
        "mandrin_fail_rate_l1",
        "mandrin_fail_rate_l2",
        "embrayage_trip_rate_trend",
        "chiller_temp_top_slope",
        "ligne_sortie_saturation_ratio",
    ]

    def __init__(self):
        self._logger = logging.getLogger(
            f"app.prediction.{self.module}.{self.scenario_nom}"
        )
        for feature_key in self.FEATURE_SNAPSHOT_KEYS:
            setattr(self, feature_key, None)

    # =========================================================================
    # MÉTHODES ABSTRAITES — à implémenter dans chaque scénario
    # =========================================================================

    @abstractmethod
    def is_active(self, cache) -> bool:
        """
        Vérifie si le scénario doit s'exécuter dans le contexte actuel.

        Exemples :
            - S14 stérilisation : cache.get("M01246") == 1
            - S8 sonotrode      : cache.get("M04006") == 1 or cache.get("M04016") == 1
            - Scénarios généraux: cache.get("M00175") == 1 (production active)

        Returns:
            True si le scénario doit calculer, False sinon.
        """
        ...

    @abstractmethod
    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        """
        Logique métier de détection du scénario.

        Args:
            cache       : instance CacheManager (lecture valeurs courantes)
            tag_history : instance TagHistoryManager (historique + stats)

        Returns:
            PredictionResult si une alerte doit être émise, None sinon.
        """
        ...

    # =========================================================================
    # UTILITAIRES — utilisés dans compute() des scénarios fils
    # =========================================================================

    def _read(self, cache, tag: str) -> Optional[Any]:
        """
        Lit une valeur depuis le cache.
        Retourne None si le tag est absent — le scénario doit gérer ce cas.
        """
        val = cache.get(tag)
        if val is None:
            self._logger.debug(f"[{self.scenario_nom}] Tag absent du cache : {tag}")
        return val

    def _read_float(self, cache, tag: str) -> Optional[float]:
        """
        Lit une valeur et la convertit en float.
        Retourne None si absent ou non convertible.
        """
        val = self._read(cache, tag)
        if val is None:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            self._logger.warning(
                f"[{self.scenario_nom}] Impossible de convertir {tag}={val} en float"
            )
            return None

    def _read_bool(self, cache, tag: str) -> bool:
        """
        Lit un tag BOOL depuis le cache.
        Retourne False si absent (sécurité par défaut).
        """
        val = cache.get(tag)
        if val is None:
            return False
        return bool(val) and val != 0

    def _normalize_snapshot_value(self, value: Optional[Any]) -> Optional[float]:
        """
        Normalise une valeur de snapshot sans recalcul métier.
        Les booléens sont convertis en float, les autres valeurs numériques sont
        simplement renvoyées telles quelles.
        """
        if value is None:
            return None
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def get_features_snapshot(self) -> dict:
        """
        Retourne le snapshot courant des 62 features prédictives.

        Les valeurs sont lues depuis les attributs d'instance déjà calculés par
        compute(). Aucune recomputation n'est effectuée ici.
        """
        return {
            feature_key: self._normalize_snapshot_value(getattr(self, feature_key, None))
            for feature_key in self.FEATURE_SNAPSHOT_KEYS
        }

    def _feed_history(
        self,
        tag_history,
        tag: str,
        value: float,
        timestamp: datetime,
        window_seconds: int,
    ) -> None:
        """
        Alimente l'historique d'un tag.
        Centralise l'appel à tag_history_manager.add().
        """
        tag_history.add(tag, value, timestamp, window_seconds=window_seconds)

    def _feed_history_from_cache(
        self,
        cache,
        tag_history,
        tag: str,
        window_seconds: int,
    ) -> Optional[float]:
        """
        Lit un tag depuis le cache ET alimente l'historique en une seule opération.
        Retourne la valeur lue, ou None si tag absent.

        Usage typique dans compute() :
            val = self._feed_history_from_cache(cache, tag_history, "R00360", 1800)
            if val is None:
                return None
        """
        tv = cache.get_with_metadata(tag)
        if tv is None:
            self._logger.debug(
                f"[{self.scenario_nom}] Tag absent pour historique : {tag}"
            )
            return None

        tag_history.add(tag, float(tv.value), tv.timestamp, window_seconds=window_seconds)
        return float(tv.value)

    def _tags_available(self, cache, tags: List[str]) -> bool:
        """
        Vérifie que tous les tags d'une liste sont présents dans le cache.
        Utilisé en début de compute() pour éviter les calculs partiels.
        """
        missing = [t for t in tags if cache.get(t) is None]
        if missing:
            self._logger.debug(
                f"[{self.scenario_nom}] Tags manquants : {missing}"
            )
            return False
        return True

    def _build_result(
        self,
        composant: str,
        severite: str,
        valeur_actuelle: float,
        valeur_normale: float,
        message: str,
        tendance: float = 0.0,
        temps_restant_min: Optional[float] = None,
    ) -> PredictionResult:
        """
        Construit un PredictionResult avec les champs communs pré-remplis.
        Évite la répétition de scenario_nom, module, panne_cible, niveau
        dans chaque scénario.
        """
        return PredictionResult(
            scenario_nom=self.scenario_nom,
            module=self.module,
            panne_cible=self.panne_cible,
            composant=composant,
            niveau=self.niveau,
            severite=severite,
            valeur_actuelle=round(valeur_actuelle, 4),
            valeur_normale=round(valeur_normale, 4),
            tendance=round(tendance, 6),
            temps_restant_min=round(temps_restant_min, 1) if temps_restant_min else None,
            message=message,
            timestamp=datetime.now(),
        )

    def _estimate_time_remaining(
        self,
        current_value: float,
        threshold: float,
        slope_per_second: float,
        direction: str = "toward_threshold",
    ) -> Optional[float]:
        """
        Estime le temps restant avant qu'une valeur atteigne un seuil.

        Args:
            current_value    : valeur actuelle
            threshold        : seuil à atteindre (alarme PLC)
            slope_per_second : pente de la dérive (valeur/seconde)
            direction        : 'toward_threshold' (défaut) ou 'away'

        Returns:
            Temps en minutes, ou None si la dérive ne va pas vers le seuil.
        """
        if abs(slope_per_second) < 1e-9:
            return None

        distance = threshold - current_value

        # La dérive doit aller vers le seuil pour avoir un temps positif
        if (slope_per_second > 0 and distance > 0) or \
           (slope_per_second < 0 and distance < 0):
            seconds_remaining = abs(distance / slope_per_second)
            return seconds_remaining / 60.0

        return None

    # =========================================================================
    # POINT D'ENTRÉE — appelé par scenario_runner
    # =========================================================================

    def run(self, cache, tag_history) -> List[PredictionResult]:
        """
        Point d'entrée appelé par scenario_runner à chaque cycle.

        Séquence :
        1. Vérifie is_active() — si False, retourne liste vide silencieusement
        2. Appelle compute() — logique métier du scénario
        3. Normalise le/les résultat(s) en `List[PredictionResult]` et les retourne

        Les exceptions sont capturées pour ne jamais bloquer le pipeline.
        """
        try:
            if not self.is_active(cache):
                return []

            result = self.compute(cache, tag_history)

            alerts: List[PredictionResult] = []

            # compute() may return None, a single PredictionResult, or a list
            if result is None:
                alerts = []
            elif isinstance(result, list):
                alerts = result
            else:
                # single PredictionResult
                alerts = [result]

            for r in alerts:
                try:
                    self._logger.info(
                        f"[{self.scenario_nom}] Alerte {r.severite} | {r.composant} | {r.message[:80]}"
                    )
                except Exception:
                    # protect logging from malformed results
                    pass

            return alerts

        except Exception as e:
            self._logger.error(
                f"[{self.scenario_nom}] Erreur dans compute() : {e}",
                exc_info=True,
            )
            return []