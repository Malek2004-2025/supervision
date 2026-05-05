"""
Template Builder - Construction du contenu des emails de notification.

Rôle:
    Construit le sujet et le corps des emails selon le type de déclencheur.
    Produit des messages clairs et actionnables pour le superviseur.

Fonctionnalités principales:
    - Template ALARM_CRITICAL : nom alarme, heure, criticité, contexte ML
    - Template OEE_LOW : valeur OEE, seuil, comparaison shift précédent
    - Template SHIFT_SUMMARY : résumé shift depuis summary_text

Points d'implémentation clés:
    - Retourne toujours (subject, body_text) en français
    - Pas de HTML — texte plain uniquement
    - Données formatées lisibles par un opérateur non technique
    - Heure locale dans tous les templates
"""

import logging
from datetime import datetime
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


class TemplateBuilder:
    """
    Construit les emails de notification selon le type de déclencheur.
    """

    def build_alarm_critical(
        self,
        event_code: str,
        tag_plc: str,
        timestamp: datetime,
        predicted_criticality: int,
        classification_method: str,
        machine_state: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Template alarme critique.

        Returns:
            (subject, body_text)
        """
        subject = f"🔴 ALARME CRITIQUE — {event_code} — RG250"

        body = f"""
SUPERVISION RG250 — ALARME CRITIQUE
=====================================

Machine      : RG250
Alarme       : {event_code}
Tag PLC      : {tag_plc}
Heure        : {timestamp.strftime("%d/%m/%Y %H:%M:%S")}
Criticité    : {predicted_criticality} / 2
Méthode      : {classification_method}
État machine : {machine_state or "INCONNU"}

ACTION REQUISE : Vérifier immédiatement l'état de la machine.

---
Notification automatique — Supervision RG250
        """.strip()

        return subject, body

    def build_oee_low(
        self,
        oee_value: float,
        disponibilite: float,
        performance: float,
        qualite: float,
        shift: str,
        timestamp: datetime,
    ) -> tuple[str, str]:
        """
        Template OEE bas.

        Returns:
            (subject, body_text)
        """
        subject = f"⚠️ OEE BAS — {oee_value:.1%} — RG250 shift {shift}"

        body = f"""
SUPERVISION RG250 — OEE BAS
=====================================

Machine      : RG250
Shift        : {shift}
Heure        : {timestamp.strftime("%d/%m/%Y %H:%M:%S")}
Seuil OEE    : {settings.OEE_ALERT_THRESHOLD:.1%}

INDICATEURS :
  OEE          : {oee_value:.1%}
  Disponibilité: {disponibilite:.1%}
  Performance  : {performance:.1%}
  Qualité      : {qualite:.1%}

ACTION REQUISE : Analyser les causes de dégradation de performance.

---
Notification automatique — Supervision RG250
        """.strip()

        return subject, body

    def build_shift_summary(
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
    ) -> tuple[str, str]:
        """
        Template résumé fin de shift.

        Returns:
            (subject, body_text)
        """
        subject = f"📋 RÉSUMÉ SHIFT {shift} — {shift_date} — RG250"

        reject_rate = (
            count_reject_total / (count_good_total + count_reject_total)
            if (count_good_total + count_reject_total) > 0
            else 0.0
        )

        body = f"""
SUPERVISION RG250 — RÉSUMÉ SHIFT {shift}
=====================================

Machine      : RG250
Date         : {shift_date}
Shift        : {shift}

RÉSUMÉ :
{summary_text}

INDICATEURS CLÉS :
  OEE              : {oee:.1%}
  Arrêts           : {nb_arrets}
  Durée arrêts     : {temps_arret_minutes:.0f} min
  Cartons bons     : {count_good_total}
  Cartons rejetés  : {count_reject_total}
  Taux de rejet    : {reject_rate:.1%}
  Cause principale : {top_cause_arret or "Aucune"}

---
Notification automatique — Supervision RG250
        """.strip()

        return subject, body

    def build_predictive_alert(
        self,
        module_id: str,
        severity: str,
        anomaly_type: str,
        message: str,
        alert_id: int,
        machine_id: str,
        incident_url: str,
        metrics: Optional[dict] = None,
    ) -> tuple[str, str]:
        """
        Template alerte predictive.

        Returns:
            (subject, body_text)
        """
        _ = metrics
        subject = f"[{severity}] {machine_id} | {anomaly_type} (module {module_id})"

        body = f"""
SUPERVISION {machine_id} — ALERTE PREDICTIVE
=====================================

Machine      : {machine_id}
Module       : {module_id}
Severite     : {severity}
Type         : {anomaly_type}
Alert ID     : {alert_id}

Message:
{message}

Voir et confirmer l'incident:
{incident_url}

---
Notification automatique — Supervision {machine_id}
        """.strip()

        return subject, body


# Singleton global
template_builder = TemplateBuilder()