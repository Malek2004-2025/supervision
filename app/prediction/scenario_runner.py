"""
app/prediction/scenario_runner.py  — VERSION CORRIGÉE

Corrections appliquées :
  #1  — features_cache.update() appelé après chaque scénario (dataset d'entraînement alimenté)
  #9  — imports protégés par try/except pour éviter ImportError bloquant au démarrage
"""

import importlib
import logging
from typing import List

from app.prediction.base_scenario import BaseScenario
from app.prediction.alert_manager import alert_manager
from app.prediction import features_cache

logger = logging.getLogger(__name__)


# Catalogue de tous les scénarios (module_path, class_name)
# On tente chaque import — les scénarios manquants sont simplement ignorés
_SCENARIO_CATALOGUE = [
    # Dosage
    ("app.prediction.scenarios.dosage.derive_compensation_doseur", "DeriveCompensationDoseur"),
    ("app.prediction.scenarios.dosage.desequilibre_rejet_ligne",   "DesequilibreRejetLigne"),
    ("app.prediction.scenarios.dosage.niveau_produit_cuve",        "NiveauProduitCuve"),
    ("app.prediction.scenarios.dosage.timeout_vanne_dosage",       "TimeoutVanneDosage"),
    ("app.prediction.scenarios.dosage.derive_flowmetre",           "DeriveFlowmetre"),
    # Soudure sommet
    ("app.prediction.scenarios.soudure_sommet.derive_thermique_sommet", "DeriveThermiqueSommet"),
    ("app.prediction.scenarios.soudure_sommet.pid_anormal_sommet",      "PidAnormalSommet"),
    ("app.prediction.scenarios.soudure_sommet.usure_sonotrode",         "UsureSonotrode"),
    ("app.prediction.scenarios.soudure_sommet.pression_air_sommet",     "PressionAirSommet"),
    # Soudure fond
    ("app.prediction.scenarios.soudure_fond.derive_thermique_fond", "DeriveThermiqueFond"),
    ("app.prediction.scenarios.soudure_fond.pid_anormal_fond",      "PidAnormalFond"),
    # Stérilisation
    ("app.prediction.scenarios.sterilisation.derive_thermique_steril", "DeriveThermiqueSteril"),
    ("app.prediction.scenarios.sterilisation.pression_h2o2",           "PressionH2O2"),
    ("app.prediction.scenarios.sterilisation.pompe_h2o2",              "PompeH2O2"),
    ("app.prediction.scenarios.sterilisation.vide_ddf",                "VideDdf"),
    ("app.prediction.scenarios.sterilisation.pid_anormal_steril",      "PidAnormalSteril"),
    # Chargement
    ("app.prediction.scenarios.chargement.echec_chargement_mandrin", "EchecChargementMandrin"),
    ("app.prediction.scenarios.chargement.rupture_stock_cartons",     "RuptureStockCartons"),
    ("app.prediction.scenarios.chargement.embrayage_mandrin",         "EmbrayageMandrin"),
    # Convoyeur
    ("app.prediction.scenarios.convoyeur.lubrification_convoyeur",    "LubrificationConvoyeur"),
    ("app.prediction.scenarios.convoyeur.surcharge_moteur_principal", "SurchargeMoteurPrincipal"),
    ("app.prediction.scenarios.convoyeur.surcharge_ventilateurs",     "SurchargeVentilateurs"),
    ("app.prediction.scenarios.convoyeur.embrayage_chaine",           "EmbrayageChaine"),
    ("app.prediction.scenarios.convoyeur.derive_rail_inferieur",      "DeriveRailInferieur"),
    # Infrastructure
    ("app.prediction.scenarios.infrastructure.water_chiller",        "WaterChiller"),
    ("app.prediction.scenarios.infrastructure.ligne_sortie_pleine",  "LigneSortiePleine"),
    ("app.prediction.scenarios.infrastructure.pression_air_comprime","PressionAirComprime"),
]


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
        Instancie tous les scénarios disponibles.
        Les scénarios dont le module n'existe pas encore sont ignorés avec un WARNING.
        Appelé une seule fois au démarrage depuis main.py.
        """
        self._scenarios = []
        skipped = []

        for module_path, class_name in _SCENARIO_CATALOGUE:
            try:
                mod = importlib.import_module(module_path)
                cls = getattr(mod, class_name)
                self._scenarios.append(cls())
            except ImportError as e:
                skipped.append(class_name)
                logger.warning(
                    f"[SCENARIO_RUNNER] Scénario non disponible (fichier manquant) : "
                    f"{class_name} — {e}"
                )
            except Exception as e:
                skipped.append(class_name)
                logger.error(
                    f"[SCENARIO_RUNNER] Erreur instanciation {class_name} : {e}",
                    exc_info=True,
                )

        self._loaded = True
        logger.info(
            f"[SCENARIO_RUNNER] {len(self._scenarios)} scénarios chargés | "
            f"{len(skipped)} ignorés : {skipped or 'aucun'}"
        )

    async def tick(self, cache, tag_history, machine_id: str) -> None:
        """
        Exécute tous les scénarios actifs et traite leurs résultats.
        Appelé à chaque cycle depuis main.py.

        Séquence par scénario :
          1. scenario.run()               → compute() + alimentation historiques
          2. features_cache.update()      → snapshot des features du scénario  ← FIX #1
          3. build_message_simple()       → message lisible superviseur
          4. alert_manager.process()      → anti-spam + INSERT t_predictions + SMTP
        """
        if not self._loaded:
            logger.warning(
                "[SCENARIO_RUNNER] Scénarios non chargés — appeler load_scenarios() au démarrage"
            )
            return

        self._total_runs += 1
        alerts_this_tick = 0

        for scenario in self._scenarios:
            try:
                results = scenario.run(cache, tag_history) or []

                # ✅ FIX #1 : alimenter le cache des features après chaque cycle scénario
                # get_features_snapshot() lit les attributs calculés par compute()
                # sans recomputer quoi que ce soit.
                try:
                    snapshot = scenario.get_features_snapshot()
                    if any(v is not None for v in snapshot.values()):
                        features_cache.update(machine_id, snapshot)
                except Exception as snap_err:
                    logger.debug(
                        f"[SCENARIO_RUNNER] features_cache.update ignoré "
                        f"({scenario.scenario_nom}): {snap_err}"
                    )

                for result in results:
                    try:
                        # Message lisible superviseur
                        if hasattr(scenario, "build_message_simple"):
                            try:
                                result.message = scenario.build_message_simple(result)
                            except Exception as msg_err:
                                logger.warning(
                                    f"[SCENARIO_RUNNER] build_message_simple échoué "
                                    f"({scenario.scenario_nom}): {msg_err}"
                                )

                        prediction_id = alert_manager.process(result, machine_id)
                        if prediction_id:
                            alerts_this_tick += 1
                            self._total_alerts += 1

                    except Exception as e:
                        logger.error(
                            f"[SCENARIO_RUNNER] Erreur traitement alerte "
                            f"{scenario.scenario_nom}: {e}",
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