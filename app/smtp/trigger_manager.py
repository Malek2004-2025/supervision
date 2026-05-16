"""
Trigger Manager - Détection des déclencheurs et envoi des notifications.

Rôle:
    Écoute les événements du pipeline et déclenche les emails
    via smtp_client selon le type d'alerte.

Fonctionnalités principales:
    - Déclencheurs ALARM_CRITICAL / ALARM_WARNING : predicted_criticality = 2 ou 1
    - Déclencheur OEE_LOW : OEE < OEE_ALERT_THRESHOLD
    - Déclencheur SHIFT_SUMMARY : fin de shift depuis t_shift_summary
    - Anti-spam : délai minimum entre deux emails du même type

Points d'implémentation clés:
    - notify_alarm() appelé depuis main.py après classification ML
    - notify_oee() appelé depuis oee_calculator après chaque calcul SHIFT
    - notify_shift_summary() appelé depuis shift_summarizer après INSERT
    - Anti-spam via _last_sent dict — un email par type par heure minimum
    - Destinataires : utilisateurs connectés depuis t_sessions
    - Utilise smtp_client singleton et template_builder singleton
"""

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Dict, Optional

from app.smtp.smtp_client import smtp_client
from app.smtp.template_builder import template_builder
from app.smtp.session_service import get_connected_emails

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from app.prediction.base_scenario import PredictionResult

# Délai minimum entre deux emails du même type
ANTI_SPAM_DELAY = timedelta(minutes=60)


class TriggerManager:
    """
    Détecte les déclencheurs et envoie les notifications email.
    """

    def __init__(self):
        self._last_sent: Dict[str, Optional[datetime]] = {
            "ALARM_CRITICAL": None,
            "ALARM_WARNING": None,
            "OEE_LOW": None,
            "SHIFT_SUMMARY": None,
        }

    def notify_alarm(
        self,
        obj: Dict[str, Any],
        trigger_ref_id: Optional[int] = None,
    ) -> None:
        pc = obj.get("predicted_criticality")
        if pc not in (1, 2):
            return

        trigger_key = "ALARM_CRITICAL" if pc == 2 else "ALARM_WARNING"
        if not self._can_send(trigger_key):
            logger.debug("[TRIGGER] %s anti-spam — ignoré", trigger_key)
            return

        raw_timestamp = obj.get("timestamp")
        if isinstance(raw_timestamp, str):
            timestamp = datetime.fromisoformat(raw_timestamp)
        elif isinstance(raw_timestamp, datetime):
            timestamp = raw_timestamp
        else:
            timestamp = datetime.now()

        subject, body_html = template_builder.build_alarm_ml_classification(
            event_code=obj.get("event_code", "INCONNU"),
            timestamp=timestamp,
            predicted_criticality=int(pc),
            machine_state=obj.get("features_metadata", {}).get("machine_state"),
            prediction_confidence=obj.get("prediction_confidence"),
            alarm_name=obj.get("alarm_name"),
        )

        recipients = get_connected_emails()
        if not recipients:
            logger.warning("[TRIGGER] Aucun utilisateur connecté — alerte non envoyée")
            return
        any_sent = False
        for recipient in recipients:
            sent = smtp_client.send(
                trigger_type=trigger_key,       # ✅ trigger_key
                trigger_ref_id=trigger_ref_id,  # ✅ trigger_ref_id
                recipient_email=recipient,
                subject=subject,
                body_html=body_html,
            )
            any_sent = any_sent or sent
        if any_sent:
            self._last_sent[trigger_key] = datetime.now()  # ✅ trigger_key


    def notify_prediction(
        self,
        prediction_id: int,
        subject: Optional[str] = None,
        body_text: Optional[str] = None,
        prediction: Optional["PredictionResult"] = None,
    ) -> None:
        trigger_type = f"PREDICTIVE_ALERT_{prediction_id}"
        if not self._can_send(trigger_type):
            logger.debug("[TRIGGER] Alerte prédictive anti-spam — ignorée")
            return

        if prediction is not None:
            subject, body_html = template_builder.build_predictive_alert_html(
                prediction,
                f"PRED-{prediction_id}",
            )
        else:
            if subject is None or body_text is None:
                logger.warning(
                    "[TRIGGER] subject/body_text manquants sans PredictionResult — alerte non envoyée"
                )
                return
            body_html = template_builder.plain_text_to_html_email(body_text)

        recipients = get_connected_emails()
        if not recipients:
            logger.warning("[TRIGGER] Aucun utilisateur connecté — alerte non envoyée")
            return
        any_sent = False
        for recipient in recipients:
            sent = smtp_client.send(
                trigger_type=trigger_type,      # ✅ trigger_type
                trigger_ref_id=prediction_id,   # ✅ prediction_id
                recipient_email=recipient,
                subject=subject,
                body_html=body_html,
            )
            any_sent = any_sent or sent
        if any_sent:
            self._last_sent[trigger_type] = datetime.now()  # ✅ trigger_type
            logger.info(f"[TRIGGER] Alerte prédictive {prediction_id} envoyée")

    def _can_send(self, trigger_type: str) -> bool:
        last = self._last_sent.get(trigger_type)
        if last is None:
            return True
        return datetime.now() - last >= ANTI_SPAM_DELAY


# Singleton global
trigger_manager = TriggerManager()