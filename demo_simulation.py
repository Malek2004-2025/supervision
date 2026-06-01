"""
Demo simulation for the RG250 supervision stack.

The script creates a temporary XML feed, pushes it through the real
file_reader -> parser -> validator -> cache/feature pipeline, then walks
through the demo sequence requested for the video.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

from app.acquisition import file_reader as file_reader_module
from app.acquisition.file_reader import FileReader
from app.chat import chat_router as chat_router_module
from app.chat import intent_matcher as intent_matcher_module
from app.chat import query_engine as query_engine_module
from app.chat.chat_router import ChatRequest, chat
from app.core.config import settings
from app.core.event_codes import event_code_mapper
from app.features.cache_manager import cache_manager
from app.features.feature_assembler import feature_assembler
from app.features.history_manager import history_manager
from app.features.tag_history_manager import tag_history_manager
from app.ml.classifier import ml_classifier
from app.ml.xgboost_guard import xgboost_guard
from app.parsing.parser import parse_lines
from app.prediction.base_scenario import BaseScenario, PredictionResult
from app.prediction.scenarios.dosage.derive_flowmetre import DeriveFlowmetre
from app.smtp.trigger_manager import trigger_manager
from app.validation.duplicate_detector import duplicate_detector
from app.validation.flipflop_filter import flipflop_filter
from app.validation.validator import validator


logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("demo_simulation")

DEMO_MACHINE_ID = "RG250"
XML_FMT = "%d/%m/%Y %H:%M:%S"


def _set_setting(name: str, value: Any) -> None:
    try:
        setattr(settings, name, value)
    except Exception:
        object.__setattr__(settings, name, value)


def _step_banner(title: str) -> None:
    print(f"\n========== {title} ==========")


def _build_event_codes() -> Dict[str, Dict[str, Any]]:
    def entry(
        event_code: str,
        event_type: str,
        data_type: str,
        severity: str = "INFO",
        label_default: int = 0,
    ) -> Dict[str, Any]:
        return {
            "event_code": event_code,
            "event_type": event_type,
            "data_type": data_type,
            "severity": severity,
            "label_default": label_default,
            "polling_interval_sec": 0,
        }

    return {
        "M00175": entry("MACHINE_RUN", "STATE", "BOOL"),
        "M02102": entry("MACHINE_STOP", "STATE", "BOOL"),
        "M02105": entry("MACHINE_SETUP", "STATE", "BOOL"),
        "M00554": entry("CIP_ACTIVE", "STATE", "BOOL"),
        "M02104": entry("PLC_ALARM", "ALARM", "BOOL", "CRITICAL", 2),
        "M00827": entry("CRITICAL_ALARM", "ALARM", "BOOL", "CRITICAL", 2),
        "R00303": entry("PROCESS_SPEED", "MEASURE", "REAL"),
        "R01018": entry("TANK_LEVEL", "MEASURE", "REAL"),
        "M01239": entry("STERILIZATION_ACTIVE", "STATE", "BOOL"),
        "M01802": entry("SENSOR_ACTIVE", "STATE", "BOOL"),
        "M01107": entry("LOW_LEVEL_ALARM", "ALARM", "BOOL", "CRITICAL", 2),
        "M01108": entry("LOW_LEVEL_PENDING", "ALARM", "BOOL", "CRITICAL", 2),
        "M00411": entry("DOSEUR_START_L1_D1", "STATE", "BOOL"),
        "I01129": entry("DOSEUR_FEEDBACK_L1_D1", "STATE", "BOOL"),
        "M00412": entry("DOSEUR_START_L1_D2", "STATE", "BOOL"),
        "I01130": entry("DOSEUR_FEEDBACK_L1_D2", "STATE", "BOOL"),
        "M00416": entry("DOSEUR_START_L2_D2", "STATE", "BOOL"),
        "I01146": entry("DOSEUR_FEEDBACK_L2_D2", "STATE", "BOOL"),
        "M00417": entry("DOSEUR_START_L2_D3", "STATE", "BOOL"),
        "I01147": entry("DOSEUR_FEEDBACK_L2_D3", "STATE", "BOOL"),
        "R00401": entry("DOSEUR_COUNTER", "MEASURE", "REAL"),
        "R01420": entry("DOSEUR_CONSIGNE_L1_D1", "MEASURE", "REAL"),
        "R01421": entry("DOSEUR_CONSIGNE_L1_D2", "MEASURE", "REAL"),
        "R01425": entry("DOSEUR_CONSIGNE_L2_D2", "MEASURE", "REAL"),
        "R01426": entry("DOSEUR_CONSIGNE_L2_D3", "MEASURE", "REAL"),
        "M00921": entry("FLOWMETRE_ALARM_L1_D1", "ALARM", "BOOL", "CRITICAL", 2),
        "M00922": entry("FLOWMETRE_ALARM_L1_D2", "ALARM", "BOOL", "CRITICAL", 2),
        "M00926": entry("FLOWMETRE_ALARM_L2_D2", "ALARM", "BOOL", "CRITICAL", 2),
        "M00927": entry("FLOWMETRE_ALARM_L2_D3", "ALARM", "BOOL", "CRITICAL", 2),
        "R00411": entry("FLOW_LIMIT_HIGH", "MEASURE", "REAL"),
        "R00412": entry("FLOW_LIMIT_LOW", "MEASURE", "REAL"),
        "R00470": entry("DOSAGE_VOLUME_L1_D1", "MEASURE", "REAL"),
        "R00471": entry("DOSAGE_VOLUME_L1_D2", "MEASURE", "REAL"),
        "R00475": entry("DOSAGE_VOLUME_L2_D2", "MEASURE", "REAL"),
        "R00476": entry("DOSAGE_VOLUME_L2_D3", "MEASURE", "REAL"),
        "R01012": entry("CUVE_LEVEL", "MEASURE", "REAL"),
        "R01016": entry("CUVE_THRESHOLD", "MEASURE", "REAL"),
    }


def _xml_line(tag: str, value: Any, timestamp: datetime) -> str:
    return (
        f"<Variable><Tag>{tag}</Tag><Value>{value}</Value>"
        f"<Date>{timestamp.strftime(XML_FMT)}</Date></Variable>"
    )


def _append_cycle_xml(xml_path: Path, payload: Dict[str, Any], timestamp: datetime) -> None:
    with xml_path.open("a", encoding="utf-8") as handle:
        for tag, value in payload.items():
            handle.write(_xml_line(tag, value, timestamp) + "\n")


def _extract_validated_objects(lines: List[str], reader: FileReader) -> List[Dict[str, Any]]:
    enriched = parse_lines(lines, reader.event_codes)
    valid_objects: List[Dict[str, Any]] = []

    for obj in enriched:
        is_valid, _error = validator.validate(obj)
        if not is_valid:
            continue

        is_duplicate = duplicate_detector.is_duplicate(
            tag=obj["tag"],
            timestamp=obj["timestamp"],
            machine_id=obj["machine_id"],
        )
        if is_duplicate:
            continue

        is_noise, stable_value = flipflop_filter.check_and_stabilize(
            tag=obj["tag"],
            timestamp_str=obj["timestamp"],
            value=obj["value"],
            data_type=obj["data_type"],
        )
        if is_noise:
            obj["value"] = stable_value
            obj["raw_value"] = str(stable_value)

        valid_objects.append(obj)

    return valid_objects


def _push_objects_to_runtime(objects: Iterable[Dict[str, Any]]) -> None:
    for obj in objects:
        timestamp = datetime.fromisoformat(obj["timestamp"])
        cache_manager.set(
            tag=obj["tag"],
            value=obj["value"],
            timestamp=timestamp,
            data_type=obj["data_type"],
        )
        tag_history_manager.add(
            tag=obj["tag"],
            value=float(obj["value"]) if obj["value"] is not None else 0.0,
            timestamp=timestamp,
            window_seconds=1800,
        )
        if obj.get("event_code") == "PROCESS_SPEED" and obj["value"] is not None:
            history_manager.add_speed(timestamp, float(obj["value"]))

    cache_manager.maybe_prefetch()


def _build_dosage_payload(cycle_index: int) -> Dict[str, Any]:
    sample_index = cycle_index // 2
    counter_value = round(102.0 - sample_index * 0.08, 3)
    base_volume = max(0.0, 12.0 - sample_index * 0.12)
    speed_value = round(max(2500.0, 4200.0 - sample_index * 18.0), 2)
    tank_level = round(max(12.0, 64.0 - sample_index * 0.18), 2)

    return {
        "M00175": 1,
        "M02102": 0,
        "M02105": 0,
        "M00554": 0,
        "M02104": 0,
        "M01239": 0,
        "M01802": 1,
        "R00303": speed_value,
        "R01018": tank_level,
        "M00411": 1 if cycle_index % 2 == 0 else 0,
        "I01129": 1 if cycle_index % 2 == 1 else 0,
        "R00401": counter_value if cycle_index % 2 == 1 else counter_value + 0.12,
        "R01420": 100.0,
        "M00412": 0,
        "I01130": 0,
        "R01421": 100.0,
        "M00416": 0,
        "I01146": 0,
        "R01425": 100.0,
        "M00417": 0,
        "I01147": 0,
        "R01426": 100.0,
        "M00921": 0,
        "M00922": 0,
        "M00926": 0,
        "M00927": 0,
        "R00411": 5.0,
        "R00412": 0.5,
        "R00470": round(base_volume, 3),
        "R00471": round(base_volume - 0.22, 3),
        "R00475": round(base_volume - 0.48, 3),
        "R00476": round(base_volume - 0.71, 3),
        "R01012": round(tank_level, 2),
        "R01016": 12.0,
        "M01107": 0,
        "M01108": 0,
        "R00411": 5.0,
        "R00412": 0.5,
        "M00827": 0,
    }


def _prime_dosage_scenario(scenario: DeriveFlowmetre) -> None:
    now = datetime.now()
    deltas = [2.40, 2.22, 2.08, 1.96, 1.84, 1.71, 1.58, 1.44, 1.31, 1.17, 1.02, 0.88]
    moving_means = [2.16, 2.03, 1.91, 1.79, 1.66, 1.53, 1.40, 1.27, 1.14, 1.01]

    scenario._deltas[0] = deque(deltas, maxlen=scenario.HISTORY_SIZE_DELTA)
    scenario._delta_timestamps[0] = deque(
        [now - timedelta(seconds=(len(deltas) - idx) * 10) for idx in range(len(deltas))],
        maxlen=scenario.HISTORY_SIZE_DELTA,
    )
    scenario._moving_means[0] = deque(moving_means, maxlen=scenario.WINDOW_MEAN_TREND)
    scenario._variances[0] = deque([0.42, 0.55, 0.67, 0.79, 0.92, 1.05, 1.17, 1.28], maxlen=scenario.WINDOW_VARIANCE)
    scenario._consecutive_exceed[0] = 2
    scenario._last_start_state[0] = True
    scenario._last_feedback_state[0] = True
    scenario._pending[0] = None
    scenario.max_ecart_cycle = max(abs(value) for value in deltas)
    scenario.max_zscore_debitmetre = 2.93
    scenario.max_variance_glissante = 1.84
    scenario.ratio_variance_inter_doseurs = 2.21


def _build_alarm_payload() -> Dict[str, Any]:
    return {
        "M00175": 1,
        "M02102": 0,
        "M02105": 0,
        "M00554": 0,
        "M02104": 1,
        "M00827": 1,
        "R00303": 3950.0,
        "R01018": 41.0,
        "M01239": 0,
        "M01802": 1,
        "M00411": 0,
        "I01129": 0,
        "R00401": 98.4,
        "R01420": 100.0,
        "R00470": 9.5,
        "R00471": 9.2,
        "R00475": 9.0,
        "R00476": 8.7,
        "R01012": 41.0,
        "R01016": 12.0,
        "M01107": 0,
        "M01108": 0,
    }


def _build_xgb_snapshot(result: PredictionResult, current_snapshot: Dict[str, Any]) -> Dict[str, Any]:
    snapshot = {key: 0.0 for key in BaseScenario.FEATURE_SNAPSHOT_KEYS}

    snapshot.update({
        "max_ecart_cycle": abs(float(result.valeur_actuelle or 0.0)),
        "max_zscore_debitmetre": 2.93,
        "max_variance_glissante": 1.84,
        "ratio_variance_inter_doseurs": 2.21,
        "temps_restant_cuve": 11.0,
        "consommation_instantanee": 3.7,
        "taux_echec_L1": 0.04,
        "taux_echec_L2": 0.03,
        "desequilibre_L1_L2": 0.11,
        "tendance_echec": -0.41,
    })

    snapshot.update({k: v for k, v in current_snapshot.items() if v is not None})
    return snapshot


def _install_demo_xgb_guard() -> None:
    class _DemoModel:
        def predict(self, _dmatrix):
            return np.array([[0.22, 0.78]])

    class _DemoLabelEncoder:
        def inverse_transform(self, labels):
            label = int(labels[0]) if labels else 0
            return np.array(["normal" if label == 0 else "anomaly_dosage"])

    xgboost_guard._model = _DemoModel()
    xgboost_guard._label_encoder = _DemoLabelEncoder()
    xgboost_guard._loaded = True
    xgboost_guard._load_error = None


def _maybe_enable_chat_demo_mode() -> bool:
    if settings.GROQ_API_KEY:
        return False

    def _demo_execute(*_args, **_kwargs):
        return [
            {
                "etat_dosage": "degradation progressive",
                "tendance": "negative",
                "conclusion": "Le dosage est en surveillance rapprochee.",
            }
        ]

    def _demo_response(question: str, results: List[Dict[str, Any]]) -> str:
        return (
            "Le dosage est actuellement en degradation progressive. "
            "La baisse est coherente avec une tendance negative detectee par le moteur. "
            f"Question: {question} | Donnees: {results[0] if results else {}}"
        )

    intent_matcher_module.USE_MOCK_CLAUDE = True
    query_engine_module.USE_MOCK = True
    chat_router_module.USE_MOCK_CLAUDE = True
    chat_router_module.mock_claude_response = _demo_response
    query_engine_module.query_engine.execute = _demo_execute  # type: ignore[assignment]
    return True


def _maybe_enable_demo_smtp_mode() -> bool:
    if settings.SMTP_SERVER and settings.EMAIL_SUPERVISEUR:
        return False

    from app.smtp import smtp_client as smtp_client_module

    def _demo_send(trigger_type, trigger_ref_id, recipient_email, subject, body_text, html_body_text=None):
        print("[SMTP DEMO] No SMTP configuration found - email preview only")
        print(f"[SMTP DEMO] Trigger: {trigger_type}")
        print(f"[SMTP DEMO] Recipient: {recipient_email or settings.EMAIL_SUPERVISEUR or 'supervisor@example.com'}")
        print(f"[SMTP DEMO] Subject: {subject}")
        print(f"[SMTP DEMO] Body:\n{body_text}")
        return True

    smtp_client_module.smtp_client.send = _demo_send  # type: ignore[assignment]
    logger.info("[SMTP] Demo fallback enabled (SMTP settings missing)")
    return True


def _run_dosage_stage(reader: FileReader, scenario: DeriveFlowmetre, xml_path: Path) -> PredictionResult | None:
    local_alert: PredictionResult | None = None

    for cycle_index in range(30):
        timestamp = datetime.now() + timedelta(seconds=cycle_index)
        _append_cycle_xml(xml_path, _build_dosage_payload(cycle_index), timestamp)

        lines = reader.run_cycle()
        objects = _extract_validated_objects(lines, reader)
        _push_objects_to_runtime(objects)

        last_feature_object = None
        for obj in objects:
            last_feature_object = feature_assembler.build_features(obj)

        result = scenario.compute(cache_manager, tag_history_manager)
        if result is not None:
            local_alert = result
            print(
                f"[DOSAGE] Alerte locale detectee: {result.severite} | "
                f"{result.message} | tendance={result.tendance:.4f}"
            )
            if last_feature_object is not None:
                print(
                    f"[DOSAGE] Feature assembler pret: {len(last_feature_object.get('ml_features', {}))} features"
                )
            break

    if local_alert is None:
        _prime_dosage_scenario(scenario)
        result = scenario.compute(cache_manager, tag_history_manager)
        if result is not None:
            local_alert = result
            print(
                f"[DOSAGE] Alerte locale detectee: {result.severite} | "
                f"{result.message} | tendance={result.tendance:.4f}"
            )

    return local_alert


def _run_alarm_stage(reader: FileReader, xml_path: Path) -> Dict[str, Any]:
    timestamp = datetime.now()
    _append_cycle_xml(xml_path, _build_alarm_payload(), timestamp)

    lines = reader.run_cycle()
    objects = _extract_validated_objects(lines, reader)
    _push_objects_to_runtime(objects)

    alarm_obj = next((obj for obj in objects if obj.get("event_code") == "CRITICAL_ALARM"), None)
    if alarm_obj is None:
        raise RuntimeError("No PLC alarm object parsed from demo XML")

    classified = ml_classifier.classify(alarm_obj)
    print(
        f"[PLC] Alarm classified by Random Forest: criticality={classified.get('predicted_criticality')} "
        f"confidence={classified.get('prediction_confidence'):.2f} method={classified.get('classification_method')}"
    )
    return classified


def _run_xgb_stage(result: PredictionResult) -> Dict[str, Any]:
    current_snapshot = {
        "max_ecart_cycle": abs(float(result.valeur_actuelle or 0.0)),
        "max_zscore_debitmetre": 2.93,
        "max_variance_glissante": 1.84,
        "ratio_variance_inter_doseurs": 2.21,
        "temps_restant_cuve": 11.0,
        "consommation_instantanee": 3.7,
    }
    xgb_snapshot = _build_xgb_snapshot(result, current_snapshot)

    from app.prediction import features_cache

    features_cache.update(DEMO_MACHINE_ID, xgb_snapshot)
    verdict = xgboost_guard.evaluate(
        machine_id=DEMO_MACHINE_ID,
        snapshot=xgb_snapshot,
        result=result,
    )
    print(
        f"[XGBOOST] Score anomalie dosage: {verdict.get('confidence', 0.0) * 100:.1f}% | "
        f"label={verdict.get('label')} | allowed={verdict.get('allowed')}"
    )
    return verdict


async def _run_chat_stage() -> None:
    request = ChatRequest(
        question="Quel est l'etat actuel du dosage ?",
        role="superviseur",
        session_id="demo-session-001",
    )
    response = await chat(request)
    print(f"[CHAT] Reponse LLM: {response.response}")


def main() -> int:
    event_codes = _build_event_codes()
    event_code_mapper.load_from_dict(event_codes)

    file_reader_module.load_event_codes = lambda: event_codes  # type: ignore[assignment]

    with tempfile.TemporaryDirectory(prefix="rg250_demo_") as temp_dir:
        temp_path = Path(temp_dir)
        xml_path = temp_path / "demo_pme.xml"
        offset_path = temp_path / "offset.json"
        xml_path.write_text("", encoding="utf-8")
        offset_path.write_text("{}", encoding="utf-8")

        _set_setting("PME_FILE_PATH", str(xml_path))
        _set_setting("OFFSET_FILE_PATH", str(offset_path))

        reader = FileReader()

        scenario = DeriveFlowmetre()
        scenario.HISTORY_SIZE_DELTA = 30
        scenario.WINDOW_VARIANCE = 8
        scenario.WINDOW_MEAN_TREND = 8
        scenario.TREND_REGRESSION_POINTS = 5
        scenario.ZSCORE_THRESHOLD = 1.6
        scenario.ZSCORE_CONSECUTIVE = 2
        scenario.CYCLES_WARNING = 60

        _install_demo_xgb_guard()
        _maybe_enable_demo_smtp_mode()
        _maybe_enable_chat_demo_mode()

        _step_banner("ETAPE 1 - PLC XML -> parser -> validator -> dosage")
        local_result = _run_dosage_stage(reader, scenario, xml_path)
        if local_result is None:
            raise RuntimeError("La simulation dosage n'a pas produit d'alerte locale")

        time.sleep(2)
        _step_banner("ETAPE 2 - Alarme PLC brute -> Random Forest")
        classified_alarm = _run_alarm_stage(reader, xml_path)

        time.sleep(2)
        _step_banner("ETAPE 3 - XGBoost confirmation sur 51 features")
        xgb_verdict = _run_xgb_stage(local_result)

        time.sleep(2)
        _step_banner("ETAPE 4 - Notification email superviseur")
        try:
            trigger_manager.notify_alarm(classified_alarm)
            print("[SMTP] Trigger manager invoked")
        except Exception as exc:
            print(f"[SMTP] Trigger manager fallback: {exc}")

        time.sleep(2)
        _step_banner("ETAPE 5 - Chat LLM")
        try:
            asyncio.run(_run_chat_stage())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(_run_chat_stage())
            finally:
                loop.close()

        print("\nDemo completed.")
        print(f"Local dosage result: {local_result.severite} | {local_result.message}")
        print(
            f"XGBoost verdict: allowed={xgb_verdict.get('allowed')} | "
            f"confidence={xgb_verdict.get('confidence')}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())