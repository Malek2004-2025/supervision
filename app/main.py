"""
Pipeline d'orchestration - Acquisition, validation et classification ML en continu.

Rôle:
    Coordonne l'intégralité du pipeline de traitement des données machine RG250.
    Gère le démarrage/arrêt de la boucle d'acquisition et expose les endpoints FastAPI.

Fonctionnalités principales:
    - Initialisation et configuration du contexte d'application FastAPI
    - Boucle d'acquisition périodique (lecture fichier PME)
    - Parsing et validation des données
    - Calcul dynamique des features métier
    - Classification ML et prédictions de criticité
    - Health checks et monitoring
    - Gestion précise du cycle de cleanup (tous les 60 cycles)

Architecture du pipeline:
    Étape 1 : Lecture fichier PME              [FileReader]
    Étape 2 : Parsing & enrichissement         [Parser]
    Étape 3A: Validation structure/doublons    [Validator, DuplicateDetector, FlipFlopFilter]
    Étape 3B: Cache + Trackers + Features ML   [FeatureAssembler + Managers]
    Étape 3C: Classification ML                [MLClassifier]
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI

from app.acquisition.file_reader import FileReader
from app.core.config import settings
from app.core.logging_config import configure_logging
from app.parsing.parser import parse_lines

from app.validation.validator import validator
from app.validation.duplicate_detector import duplicate_detector
from app.validation.flipflop_filter import flipflop_filter

from app.core.event_codes import event_code_mapper
from app.features.cache_manager import cache_manager
from app.features.state_manager import state_manager
from app.features.occurrence_tracker import occurrence_tracker
from app.features.alarm_tracker import alarm_tracker
from app.features.history_manager import history_manager
from app.features.tag_history_manager import tag_history_manager
from app.features.feature_assembler import feature_assembler

from app.ml.model_loader import model_loader
from app.ml.classifier import ml_classifier

from app.prediction.scenario_runner import scenario_runner
from app.writer.router import route
from app.writer.batch_manager import batch_manager
from app.oee.state_tracker import state_tracker
from app.oee.downtime_tracker import downtime_tracker
from app.oee.calcul_trs import trs_calculator
from app.oee.shift_summarizer import shift_summarizer
from app.oee.reliability_calculator import reliability_calculator
from app.smtp.trigger_manager import trigger_manager
from app.monitor_router import router as monitor_router
from app.chat.chat_router import router as chat_router
from app.oee.arrets_router import router as arrets_router
from app.oee.reliability_router import router as reliability_router
from app.prediction.supervisor_router import router as supervisor_router

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

configure_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Démarre et arrête la boucle d'acquisition avec le cycle de vie FastAPI."""
    logger.info("Serveur FastAPI démarre — lancement acquisition...")
    task = asyncio.create_task(acquisition_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            batch_manager.force_flush()
            logger.info("Boucle d'acquisition arrêtée proprement")


app = FastAPI(title="Supervision RG250", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.include_router(chat_router)
app.include_router(arrets_router)
app.include_router(reliability_router)
app.include_router(supervisor_router)
app.include_router(monitor_router)

@app.get("/")
def index():
    return FileResponse("static/index.html")

async def acquisition_loop():
    """
    Boucle principale d'acquisition.
    Pipeline complet : Étape 1 → 2 → 3A → 3B → 3C
    """
    # Lecture PME via un seul fichier configuré dans settings.PME_FILE_PATH.
    # Le FileReader lit de manière incrémentale ce fichier unique et
    # fournit toutes les lignes brutes du pipeline.
    reader = FileReader()

    # ═══════════════════════════════════════════════════════════
    # INITIALISATION AU DÉMARRAGE
    # ═══════════════════════════════════════════════════════════

    # Charger le mapping event_code → entier pour le ML
    # Charger le modèle ML
    model_loaded = model_loader.load_model()
    if model_loaded:
        metadata = model_loader.get_metadata()
        event_code_mapping = metadata.get("event_code_mapping", {})
        if event_code_mapping:
            event_code_mapper.load_from_mapping(event_code_mapping)
        else:
            event_code_mapper.load_from_dict(reader.event_codes)
        logger.info("[INIT] Modèle ML chargé et prêt")
        # Initialize OOD Guard with the loaded pipeline if available
        try:
            from app.ml.ood_guard import ood_guard
            ood_guard.initialize(pipeline=model_loader.get_model())
            logger.info("[INIT] OODGuard initialisé")
        except Exception as e:
            logger.warning(f"[INIT] OODGuard non initialisé: {e}")
    else:
        event_code_mapper.load_from_dict(reader.event_codes)
        logger.warning("[INIT] Modèle ML non chargé — fallback actif")

    scenario_runner.load_scenarios()

    # Préchargement XGBoost au démarrage
    from app.ml.xgboost_guard import xgboost_guard
    xgboost_guard._load_artifacts()

    logger.info("[INIT] Démarrage de la boucle d'acquisition")

    cycle_count = 0

    while True:
        try:
            cycle_count += 1

            # ───────────────────────────────────────────────────
            # CLEANUP PÉRIODIQUE — toutes les 60 cycles
            # Indépendant du flux : tourne même si lignes présentes
            # ───────────────────────────────────────────────────
            if cycle_count % 60 == 0:
                cache_manager.cleanup_expired()
                occurrence_tracker.cleanup_expired()
                history_manager.cleanup_expired()
                alarm_tracker.cleanup_resolved()
                logger.debug(f"[CLEANUP] Cycle {cycle_count} — nettoyage effectué")

            # ═══════════════════════════════════════════════════
            # ÉTAPE 1 : LECTURE FICHIER PME (fichier unique)
            # ═══════════════════════════════════════════════════
            lines = reader.run_cycle()

            if not lines:
                await asyncio.sleep(settings.BOOL_READ_INTERVAL)
                continue

            logger.info(f"[CYCLE {cycle_count}] {len(lines)} ligne(s) lues depuis PME")

            # ═══════════════════════════════════════════════════
            # ÉTAPE 2 : PARSING & ENRICHISSEMENT
            # ═══════════════════════════════════════════════════
            enriched_objects = parse_lines(lines, reader.event_codes)

            if not enriched_objects:
                await asyncio.sleep(settings.BOOL_READ_INTERVAL)
                continue

            logger.info(
                f"[CYCLE {cycle_count}] {len(enriched_objects)} objet(s) parsé(s)"
            )

            # ═══════════════════════════════════════════════════
            # ÉTAPE 3A : VALIDATION
            # ═══════════════════════════════════════════════════
            validated_objects = []

            for obj in enriched_objects:

                # Validation structure + timestamp + type/valeur
                is_valid, error = validator.validate(obj)
                if not is_valid:
                    continue

                # Détection doublons
                is_duplicate = duplicate_detector.is_duplicate(
                    tag=obj['tag'],
                    timestamp=obj['timestamp'],
                    machine_id=obj['machine_id'],
                )
                if is_duplicate:
                    continue

                # Filtre flip-flop BOOL
                is_noise, stable_value = flipflop_filter.check_and_stabilize(
                    tag=obj['tag'],
                    timestamp_str=obj['timestamp'],
                    value=obj['value'],
                    data_type=obj['data_type'],
                )
                if is_noise:
                    obj['value'] = stable_value
                    obj['raw_value'] = str(stable_value)

                validated_objects.append(obj)

            logger.info(
                f"[CYCLE {cycle_count}] VALIDATION : "
                f"{len(validated_objects)}/{len(enriched_objects)} objets validés"
            )

            if not validated_objects:
                await asyncio.sleep(settings.BOOL_READ_INTERVAL)
                continue

            # ═══════════════════════════════════════════════════
            # MISE À JOUR CACHE + TRACKERS
            # ═══════════════════════════════════════════════════

            for obj in validated_objects:
                # Mettre à jour le cache (et _last_known pour prefetch)
                cache_manager.set(
                    tag=obj['tag'],
                    value=obj['value'],
                    timestamp=datetime.fromisoformat(obj['timestamp']),
                    data_type=obj['data_type'],
                )

            # Prefetch ML tags — timer interne 5 sec géré par CacheManager
            cache_manager.maybe_prefetch()

            for obj in validated_objects:
                event_code = obj.get('event_code', '')
                event_type = obj.get('event_type', '')
                timestamp  = datetime.fromisoformat(obj['timestamp'])
                value      = obj['value']

                # Tracker occurrences
                if event_code:
                    occurrence_tracker.add(event_code, timestamp)

                # Tracker alarmes (uniquement BOOL de type ALARM)
                if event_type == 'ALARM' and obj['data_type'] == 'BOOL':
                    alarm_tracker.update(event_code, value, timestamp)

                # Historique vitesse
                if event_code == 'PROCESS_SPEED':
                    history_manager.add_speed(timestamp, float(value))

            # ═══════════════════════════════════════════════════
            # ÉTAPE 3B : CALCUL FEATURES ML
            # ═══════════════════════════════════════════════════
            ml_ready_objects = []

            for obj in validated_objects:
                ml_obj = feature_assembler.build_features(obj)
                ml_ready_objects.append(ml_obj)

            logger.info(
                f"[CYCLE {cycle_count}] FEATURES : "
                f"{len(ml_ready_objects)} objets ML-ready"
            )

            # ═══════════════════════════════════════════════════
            # ÉTAPE 3C : CLASSIFICATION ML
            # ═══════════════════════════════════════════════════
            classified_objects = []

            for ml_obj in ml_ready_objects:
                classified_obj = ml_classifier.classify(ml_obj)
                classified_objects.append(classified_obj)

            logger.info(
                f"[CYCLE {cycle_count}] CLASSIFICATION : "
                f"{len(classified_objects)} objets classifiés"
            )

            await scenario_runner.tick(cache_manager, tag_history_manager, "RG250")

            # ÉTAPE 3D — Routage + écriture SQL
            for classified_obj in classified_objects:
                route(classified_obj)

            # ÉTAPE 3E — Tick batch (flush si 2s ou 50 objets)
            batch_manager.tick()

            # ÉTAPE 3F — OEE + Notifications
            state_tracker.tick()
            downtime_tracker.tick()
            trs_calculator.tick()
            shift_summarizer.tick()
            reliability_calculator.tick()

            for classified_obj in classified_objects:
                logger.info(
                    f"[ALERT_DEBUG] before notify_alarm | "
                    f"event_code={classified_obj.get('event_code')} | "
                    f"predicted_criticality={classified_obj.get('predicted_criticality')}"
                )
                trigger_manager.notify_alarm(classified_obj)

            # Log sample toutes les 10 cycles
            if classified_objects and cycle_count % 10 == 0:
                sample = classified_objects[0]
                logger.info(
                    f"[SAMPLE] {sample.get('event_code')} | "
                    f"criticality={sample.get('predicted_criticality')} | "
                    f"confidence={sample.get('prediction_confidence')} | "
                    f"method={sample.get('classification_method')}"
                )

            # Statistiques toutes les 10 cycles
            if cycle_count % 10 == 0:
                logger.info(f"[STATS VALIDATION] {validator.get_stats()}")
                logger.info(f"[STATS CACHE] {cache_manager.get_stats()}")
                logger.info(f"[STATS ML] {ml_classifier.get_stats()}")

        except Exception as e:
            logger.error(
                f"[CYCLE {cycle_count}] Erreur boucle principale : {e}",
                exc_info=True,
            )

        await asyncio.sleep(settings.BOOL_READ_INTERVAL)
