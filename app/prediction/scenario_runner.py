"""
app/prediction/scenario_runner.py

Orchestrateur de tous les scénarios de maintenance prédictive.

Rôle :
    Charge tous les scénarios au démarrage.
    Appelle chaque scénario à chaque cycle via tick().
    Transmet les résultats à alert_manager.
    Isole les erreurs — un scénario qui plante ne bloque pas les autres.

Intégration dans main.py (une seule ligne à ajouter) :
    # Après les triggers SMTP existants
    await scenario_runner.tick(cache_manager, tag_history_manager, machine_id)

Le tick() est async pour rester cohérent avec la boucle asyncio du projet,
mais les calculs internes des scénarios sont synchrones (pas d'I/O).
"""

import logging
from typing import List

from app.prediction.base_scenario import BaseScenario
from app.prediction.alert_manager import alert_manager
from app.prediction import features_cache
from app.ml import ml_filter
from app.ml.ml_independent_runner import ml_independent_runner
from app.ml.ml_predictor import get_ml_predictor

# Import des scénarios retenus
# Dosage
from app.prediction.scenarios.dosage.niveau_produit_cuve import NiveauProduitCuve
from app.prediction.scenarios.dosage.derive_flowmetre import DeriveFlowmetre

# Soudure sommet
from app.prediction.scenarios.soudure_sommet.derive_thermique_sommet import DeriveThermiqueSommet
from app.prediction.scenarios.soudure_sommet.pid_anormal_sommet import PidAnormalSommet
from app.prediction.scenarios.soudure_sommet.pression_air_general import PressionAirGeneral

# Soudure fond
from app.prediction.scenarios.soudure_fond.derive_thermique_fond import DeriveThermiqueFond
from app.prediction.scenarios.soudure_fond.pid_anormal_fond import PidAnormalFond

# Stérilisation
from app.prediction.scenarios.sterilisation.derive_thermique_steril import DeriveThermiqueSteril
from app.prediction.scenarios.sterilisation.pression_h2o2 import PressionH2O2
from app.prediction.scenarios.sterilisation.pompe_h2o2 import PompeH2O2
from app.prediction.scenarios.sterilisation.vide_ddf import VideDdf
from app.prediction.scenarios.sterilisation.pid_anormal_steril import PidAnormalSteril

# Chargement
from app.prediction.scenarios.chargement.echec_chargement_mandrin import EchecChargementMandrin
from app.prediction.scenarios.chargement.embrayage_mandrin import EmbrayageMandrin

# Convoyeur
from app.prediction.scenarios.convoyeur.lubrification_convoyeur import LubrificationConvoyeur
from app.prediction.scenarios.convoyeur.surcharge_ventilateurs import SurchargeVentilateurs
from app.prediction.scenarios.convoyeur.embrayage_chaine import EmbrayageChaine
from app.prediction.scenarios.convoyeur.derive_rail_inferieur import DeriveRailInferieur

logger = logging.getLogger(__name__)


class ScenarioRunner:
    """
    Orchestre l'exécution de tous les scénarios de maintenance prédictive.
    Singleton global.
    """

    def __init__(self):
        self._scenarios: List[BaseScenario] = []
        self._total_runs = 0
        self._total_alerts = 0
        self._loaded = False
        self._ml_predictor = get_ml_predictor()
        self._ml_runner = ml_independent_runner

    def _extract_features(self, cache, machine_id: str) -> dict:
        """
        Extrait le snapshot des features dans l'ordre attendu par le modèle ML.

        Priorité:
            1. snapshot prédictif partagé via features_cache
            2. cache passé si c'est déjà un dict de features
        """
        snapshot = {}

        try:
            snapshot = features_cache.get_snapshot(machine_id)
        except Exception:
            snapshot = {}

        if not snapshot and isinstance(cache, dict):
            snapshot = cache

        return {
            feature_key: snapshot.get(feature_key)
            for feature_key in BaseScenario.FEATURE_SNAPSHOT_KEYS
        }

    def load_scenarios(self) -> None:
        """
        Instancie les scénarios activés.
        Appelé une seule fois au démarrage depuis main.py.
        """
        self._scenarios = [
            # Dosage
            NiveauProduitCuve(),
            DeriveFlowmetre(),

            # Soudure sommet
            DeriveThermiqueSommet(),
            PidAnormalSommet(),
            PressionAirGeneral(),

            # Soudure fond
            DeriveThermiqueFond(),
            PidAnormalFond(),

            # Stérilisation
            DeriveThermiqueSteril(),
            PressionH2O2(),
            PompeH2O2(),
            VideDdf(),
            PidAnormalSteril(),

            # Chargement
            EchecChargementMandrin(),
            EmbrayageMandrin(),

            # Convoyeur
            LubrificationConvoyeur(),
            SurchargeVentilateurs(),
            EmbrayageChaine(),
            DeriveRailInferieur(),
        ]

        self._loaded = True
        logger.info(
            f"[SCENARIO_RUNNER] {len(self._scenarios)} scénarios chargés : "
            f"{[s.scenario_nom for s in self._scenarios]}"
        )

    async def tick(self, cache, tag_history, machine_id: str) -> None:
        """
        Exécute tous les scénarios actifs et traite leurs résultats.
        Appelé à chaque cycle depuis main.py.

        Args:
            cache       : instance CacheManager
            tag_history : instance TagHistoryManager
            machine_id  : identifiant machine (ex: 'RG250')
        """
        if not self._loaded:
            logger.warning("[SCENARIO_RUNNER] Scénarios non chargés — appeler load_scenarios() au démarrage")
            return

        self._total_runs += 1
        alerts_this_tick = 0
        features_dict = self._extract_features(cache, machine_id)

        for scenario in self._scenarios:
            try:
                results = scenario.run(cache, tag_history) or []

                for result in results:
                    try:
                        # Générer le message simplifié via build_message_simple
                        if hasattr(scenario, 'build_message_simple'):
                            try:
                                simple_message = scenario.build_message_simple(result)
                                result.message = simple_message
                            except Exception as e:
                                logger.warning(
                                    f"[SCENARIO_RUNNER] Erreur build_message_simple "
                                    f"({scenario.scenario_nom}): {e} — utilisation du message par défaut"
                                )
                        
                        filtered = ml_filter.filter_and_enrich(
                            result,
                            features_dict,
                            self._ml_predictor,
                        )

                        if filtered is not None:
                            prediction_id = alert_manager.process(filtered, machine_id)
                            if prediction_id:
                                alerts_this_tick += 1
                                self._total_alerts += 1
                    except Exception as e:
                        logger.error(
                            f"[SCENARIO_RUNNER] Erreur en traitant alerte {scenario.scenario_nom}: {e}",
                            exc_info=True,
                        )

            except Exception as e:
                # Isolation stricte : un scénario planté ne bloque pas les autres
                logger.error(
                    f"[SCENARIO_RUNNER] Erreur scénario {scenario.scenario_nom} : {e}",
                    exc_info=True,
                )

        if alerts_this_tick > 0:
            logger.info(
                f"[SCENARIO_RUNNER] Cycle {self._total_runs} : "
                f"{alerts_this_tick} alerte(s) émise(s)"
            )

        try:
            await self._ml_runner.run(
                features_dict,
                machine_id,
                self._ml_predictor,
                alert_manager,
            )
        except Exception as e:
            logger.error(
                f"[SCENARIO_RUNNER] Erreur runner ML indépendant : {e}",
                exc_info=True,
            )

    def get_stats(self) -> dict:
        return {
            "scenarios_loaded": len(self._scenarios),
            "total_runs": self._total_runs,
            "total_alerts": self._total_alerts,
            "scenarios": [s.scenario_nom for s in self._scenarios],
        }


# Singleton global
scenario_runner = ScenarioRunner()