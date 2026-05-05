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

# Import de tous les scénarios
# Dosage
from app.prediction.scenarios.dosage.derive_compensation_doseur import DeriveCompensationDoseur
from app.prediction.scenarios.dosage.desequilibre_rejet_ligne import DesequilibreRejetLigne
from app.prediction.scenarios.dosage.niveau_produit_cuve import NiveauProduitCuve
from app.prediction.scenarios.dosage.timeout_vanne_dosage import TimeoutVanneDosage
from app.prediction.scenarios.dosage.derive_flowmetre import DeriveFlowmetre

# Soudure sommet
from app.prediction.scenarios.soudure_sommet.derive_thermique_sommet import DeriveThermiqueSommet
from app.prediction.scenarios.soudure_sommet.pid_anormal_sommet import PidAnormalSommet
from app.prediction.scenarios.soudure_sommet.usure_sonotrode import UsureSonotrode
from app.prediction.scenarios.soudure_sommet.pression_air_sommet import PressionAirSommet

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
from app.prediction.scenarios.chargement.rupture_stock_cartons import RuptureStockCartons
from app.prediction.scenarios.chargement.embrayage_mandrin import EmbrayageMandrin

# Convoyeur
from app.prediction.scenarios.convoyeur.lubrification_convoyeur import LubrificationConvoyeur
from app.prediction.scenarios.convoyeur.surcharge_moteur_principal import SurchargeMoteurPrincipal
from app.prediction.scenarios.convoyeur.surcharge_ventilateurs import SurchargeVentilateurs
from app.prediction.scenarios.convoyeur.embrayage_chaine import EmbrayageChaine
from app.prediction.scenarios.convoyeur.derive_rail_inferieur import DeriveRailInferieur

# Infrastructure
from app.prediction.scenarios.infrastructure.water_chiller import WaterChiller
from app.prediction.scenarios.infrastructure.ligne_sortie_pleine import LigneSortiePleine
from app.prediction.scenarios.infrastructure.pression_air_comprime import PressionAirComprime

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

    def load_scenarios(self) -> None:
        """
        Instancie tous les scénarios.
        Appelé une seule fois au démarrage depuis main.py.
        """
        self._scenarios = [
            # Dosage
            DeriveCompensationDoseur(),
            DesequilibreRejetLigne(),
            NiveauProduitCuve(),
            TimeoutVanneDosage(),
            DeriveFlowmetre(),

            # Soudure sommet
            DeriveThermiqueSommet(),
            PidAnormalSommet(),
            UsureSonotrode(),
            PressionAirSommet(),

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
            RuptureStockCartons(),
            EmbrayageMandrin(),

            # Convoyeur
            LubrificationConvoyeur(),
            SurchargeMoteurPrincipal(),
            SurchargeVentilateurs(),
            EmbrayageChaine(),
            DeriveRailInferieur(),

            # Infrastructure
            WaterChiller(),
            LigneSortiePleine(),
            PressionAirComprime(),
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
                        
                        prediction_id = alert_manager.process(result, machine_id)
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

    def get_stats(self) -> dict:
        return {
            "scenarios_loaded": len(self._scenarios),
            "total_runs": self._total_runs,
            "total_alerts": self._total_alerts,
            "scenarios": [s.scenario_nom for s in self._scenarios],
        }


# Singleton global
scenario_runner = ScenarioRunner()