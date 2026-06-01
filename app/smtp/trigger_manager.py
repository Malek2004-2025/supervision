"""
Trigger Manager - Détection des déclencheurs et envoi des notifications.

Rôle:
    Écoute les événements du pipeline et déclenche les emails
    via smtp_client selon le type d'alerte.

Fonctionnalités principales:
    - Déclencheur ALARM_CRITICAL : predicted_criticality = 2
    - Déclencheur OEE_LOW : OEE < OEE_ALERT_THRESHOLD
    - Déclencheur SHIFT_SUMMARY : fin de shift depuis t_shift_summary
    - Anti-spam : délai minimum entre deux emails du même type

Points d'implémentation clés:
    - notify_alarm() appelé depuis main.py après classification ML
    - notify_oee() appelé depuis oee_calculator après chaque calcul SHIFT
    - notify_shift_summary() appelé depuis shift_summarizer après INSERT
    - Anti-spam via _last_sent dict — un email par type par heure minimum
    - Destinataire unique : EMAIL_SUPERVISEUR depuis settings
    - Utilise smtp_client singleton et template_builder singleton
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from app.core.config import settings
from app.smtp.smtp_client import smtp_client
from app.smtp.template_builder import template_builder
from app.smtp.session_recipients import get_recipients_from_session

logger = logging.getLogger(__name__)

# Délai minimum entre deux emails du même type
ANTI_SPAM_DELAY = timedelta(minutes=2)


class TriggerManager:
    """
    Détecte les déclencheurs et envoie les notifications email.
    """

    def __init__(self):
        # Dernière heure d'envoi par type de déclencheur
        self._last_sent: Dict[str, Optional[datetime]] = {
            "ALARM_CRITICAL": None,
            "OEE_LOW":        None,
            "SHIFT_SUMMARY":  None,
        }

    def notify_alarm(
        self,
        obj: Dict[str, Any],
        trigger_ref_id: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """
        Appelé depuis main.py après classification ML.
        Déclenche un email si predicted_criticality = 2.

        Args:
            obj            : objet classifié depuis le pipeline
            trigger_ref_id : id dans t_events après insertion
        """
        if obj.get("predicted_criticality") != 2:
            return

        if not self._can_send("ALARM_CRITICAL"):
            logger.debug("[TRIGGER] ALARM_CRITICAL anti-spam — ignoré")
            return

        timestamp = datetime.fromisoformat(obj["timestamp"]) \
            if isinstance(obj["timestamp"], str) else obj["timestamp"]

        subject, body_text, body_html = template_builder.build_alarm_critical(
            event_code=obj.get("event_code", "INCONNU"),
            tag_plc=obj.get("tag", ""),
            timestamp=timestamp,
            predicted_criticality=obj.get("predicted_criticality", 2),
            classification_method=obj.get("classification_method", ""),
            machine_state=obj.get("features_metadata", {}).get("machine_state"),
        )

        # Si session_id fourni, tenter de récupérer la liste des recipients
        if session_id:
            recipients = get_recipients_from_session(session_id)
            logger.debug(f"[TRIGGER] recipients from session {session_id} = {recipients}")
            recipient_param = recipients or settings.EMAIL_SUPERVISEUR
        else:
            recipient_param = settings.EMAIL_SUPERVISEUR

        sent = smtp_client.send(
            trigger_type="ALARM_CRITICAL",
            trigger_ref_id=trigger_ref_id,
            recipient_email=recipient_param,
            subject=subject,
            body_text=body_text,
            html_body_text=body_html,
        )

        if sent:
            self._last_sent["ALARM_CRITICAL"] = datetime.now()

    def notify_oee(
        self,
        oee: float,
        disponibilite: float,
        performance: float,
        qualite: float,
        shift: str,
        trigger_ref_id: Optional[int] = None,
    ) -> None:
        """
        Appelé depuis oee_calculator après chaque calcul SHIFT.
        Déclenche un email si OEE < OEE_ALERT_THRESHOLD.

        Args:
            oee            : valeur OEE calculée
            disponibilite  : disponibilité calculée
            performance    : performance calculée
            qualite        : qualité calculée
            shift          : shift courant
            trigger_ref_id : id dans t_oee après insertion
        """
        if oee >= settings.OEE_ALERT_THRESHOLD:
            return

        if not self._can_send("OEE_LOW"):
            logger.debug("[TRIGGER] OEE_LOW anti-spam — ignoré")
            return

        subject, body = template_builder.build_oee_low(
            oee_value=oee,
            disponibilite=disponibilite,
            performance=performance,
            qualite=qualite,
            shift=shift,
            timestamp=datetime.now(),
        )

        sent = smtp_client.send(
            trigger_type="OEE_LOW",
            trigger_ref_id=trigger_ref_id,
            recipient_email=settings.EMAIL_SUPERVISEUR,
            subject=subject,
            body_text=body,
        )

        if sent:
            self._last_sent["OEE_LOW"] = datetime.now()

    def notify_shift_summary(
        self,
        shift: str,
        shift_date,
        summary_text: str,
        oee: float,
        nb_arrets: int,
        temps_arret_minutes: float,
        count_good_total: int,
        count_reject_total: int,
        top_cause_arret: Optional[str],
        trigger_ref_id: Optional[int] = None,
    ) -> None:
        """
        Appelé depuis shift_summarizer après INSERT dans t_shift_summary.
        Envoie toujours le résumé de shift — pas d'anti-spam.

        Args:
            shift              : label shift (MATIN, SOIR, NUIT)
            shift_date         : date du shift
            summary_text       : texte narratif généré par Claude
            oee                : OEE du shift
            nb_arrets          : nombre d'arrêts
            temps_arret_minutes: durée totale arrêts
            count_good_total   : cartons bons
            count_reject_total : cartons rejetés
            top_cause_arret    : cause principale arrêt
            trigger_ref_id     : id dans t_shift_summary
        """
        subject, body = template_builder.build_shift_summary(
            shift=shift,
            shift_date=shift_date,
            summary_text=summary_text,
            oee=oee,
            nb_arrets=nb_arrets,
            temps_arret_minutes=temps_arret_minutes,
            count_good_total=count_good_total,
            count_reject_total=count_reject_total,
            top_cause_arret=top_cause_arret,
        )

        sent = smtp_client.send(
            trigger_type="SHIFT_SUMMARY",
            trigger_ref_id=trigger_ref_id,
            recipient_email=settings.EMAIL_SUPERVISEUR,
            subject=subject,
            body_text=body,
        )

        if sent:
            self._last_sent["SHIFT_SUMMARY"] = datetime.now()
            logger.info(f"[TRIGGER] Résumé shift {shift} envoyé")

    def notify_predictive_alert(
        self,
        module_id: str,
        severity: str,
        anomaly_type: str,
        message: str,
        metrics: Dict[str, Any],
        alert_id: int,
        machine_id: str,
        incident_id: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """
        Envoie un email pour une alerte prédictive WARNING/CRITICAL.
        """
        trigger_type = f"PREDICTIVE_{module_id}_{anomaly_type}"
        if not self._can_send(trigger_type):
            logger.debug("[TRIGGER] %s anti-spam — ignoré", trigger_type)
            return

        base_url = "http://localhost:8000"
        incident_url = (
            f"{base_url}/incidents/{incident_id}"
            if incident_id is not None
            else f"{base_url}/incidents"
        )

        subject, body = template_builder.build_predictive_alert(
            module_id=module_id,
            severity=severity,
            anomaly_type=anomaly_type,
            message=message,
            alert_id=alert_id,
            machine_id=machine_id,
            incident_url=incident_url,
            metrics=metrics,
        )

        # Récupérer destinataires depuis la session si fournie
        if session_id:
            recipients = get_recipients_from_session(session_id)
            logger.debug(f"[TRIGGER] recipients from session {session_id} = {recipients}")
            recipient_param = recipients or settings.EMAIL_SUPERVISEUR
        else:
            recipient_param = settings.EMAIL_SUPERVISEUR

        if not recipient_param:
            logger.warning("[TRIGGER] Aucun destinataire configuré — predictive alert non envoyée")
            return

        sent = smtp_client.send(
            trigger_type=trigger_type,
            trigger_ref_id=alert_id,
            recipient_email=recipient_param,
            subject=subject,
            body_text=body,
        )

        if sent:
            self._last_sent[trigger_type] = datetime.now()

    def notify_prediction(
        self,
        prediction_id: int,
        subject: str,
        body_text: str,
        session_id: Optional[str] = None,
    ) -> None:
        """
        Envoie un email pour une alerte prédictive CRITICAL depuis alert_manager.

        Args:
            prediction_id : id de la ligne dans t_predictions
            subject       : sujet de l'email
            body_text     : corps de l'email
        """
        trigger_type = f"PREDICTIVE_ALERT_{prediction_id}"
        if not self._can_send(trigger_type):
            logger.debug("[TRIGGER] Alerte prédictive anti-spam — ignorée")
            return

        if session_id:
            recipients = get_recipients_from_session(session_id)
            logger.debug(f"[TRIGGER] recipients from session {session_id} = {recipients}")
            recipient_param = recipients or settings.EMAIL_SUPERVISEUR
        else:
            recipient_param = settings.EMAIL_SUPERVISEUR

        if not recipient_param:
            logger.warning("[TRIGGER] Aucun destinataire configuré — alerte prédictive non envoyée")
            return

        sent = smtp_client.send(
            trigger_type=trigger_type,
            trigger_ref_id=prediction_id,
            recipient_email=recipient_param,
            subject=subject,
            body_text=body_text,
        )

        if sent:
            self._last_sent[trigger_type] = datetime.now()
            logger.info(f"[TRIGGER] Alerte prédictive {prediction_id} envoyée")

    def _can_send(self, trigger_type: str) -> bool:
        """
        Vérifie si le délai anti-spam est écoulé pour ce type de déclencheur.

        Returns:
            True si l'envoi est autorisé, False sinon.
        """
        last = self._last_sent.get(trigger_type)
        if last is None:
            return True
        return datetime.now() - last >= ANTI_SPAM_DELAY


# Singleton global
trigger_manager = TriggerManager()