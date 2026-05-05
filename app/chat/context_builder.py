"""
Context Builder - Construction du contexte système envoyé à Claude.

Rôle:
    Construit le contexte complet envoyé à Claude à chaque appel.
    Adapte le contexte selon le rôle de l'utilisateur.

Fonctionnalités principales:
    - Schéma SQL filtré selon le rôle (opérateur / superviseur)
    - État machine actuel depuis state_manager
    - Shift actuel depuis get_shift()
    - Dernières alarmes actives depuis t_events
    - Historique conversation depuis history_manager
    - Instructions comportement Claude en français

Points d'implémentation clés:
    - Opérateur : t_machine_state, t_measures, t_events uniquement
    - Superviseur : toutes tables sauf t_chat_history et t_notifications
    - Contexte reconstruit à chaque appel — pas de cache
    - Historique limité aux 5 derniers messages
    - machine_id toujours 'RG250' dans les requêtes SQL
    - Utilise get_connection() depuis core/database.py
"""

import logging
from datetime import datetime
from typing import List, Dict, Any

from app.core.database import get_connection
from app.core.utils import get_shift
from app.features.state_manager import state_manager

logger = logging.getLogger(__name__)

# Schéma tables par rôle
SCHEMA_OPERATEUR = """
Tables disponibles :

t_machine_state :
  id, machine_id, timestamp, state, previous_state, duration_seconds, shift, created_at
  state values : 'STATE_RUN', 'STATE_STOP', 'STATE_ALARM', 'STATE_CIP', 'STATE_SETUP', 'STATE_UNKNOWN'

t_events :
  id, machine_id, timestamp, tag_plc, event_code, event_type, valeur,
  severity, predicted_criticality, classification_method, shift, created_at
  event_type values : 'ALARM', 'STATE'
  severity values : 'CRITICAL', 'WARNING', 'INFO'

t_measures :
  id, machine_id, timestamp, tag_plc, event_code, event_type, valeur,
  data_type, shift, created_at
  event_type values : 'TEMP', 'PRODUCTION', 'PROCESS', 'SETPOINT', 'ANALOG'

Tags importants :
  R00303  : vitesse machine (cartons/heure)
  R01018  : niveau réservoir (%)
  R01073  : stock cartons faible L1 (BOOL)
  R01074  : stock cartons faible L2 (BOOL)
  R00360, R00361 : température chauffage haut 1 et 2
  R00260, R00261 : température chauffage bas L1, L2
  R00362, R00363 : température stérilisation 1 et 2
  R00364, R00365 : consigne chauffage haut 1 et 2
  R00366, R00367 : consigne stérilisation 1 et 2
  R01498, R01490 : cartons bons / rejetés L1
  R01500, R01492 : cartons bons / rejetés L2
  R01502 : total cartons bons (GL)
  R01504 : total cartons rejetés (GL)
"""

SCHEMA_SUPERVISEUR = SCHEMA_OPERATEUR + """
t_downtime :
  id, machine_id, start_time, end_time, duration_minutes,
  cause_event_code, cause_criticality, shift, created_at

t_oee :
  id, machine_id, timestamp, periode, disponibilite, performance, qualite, oee,
  temps_run_minutes, temps_arret_minutes, count_good_total, count_reject_total,
  speed_avg, shift, created_at
  periode values : '5MIN', 'SHIFT', 'JOUR'

t_shift_summary :
  id, machine_id, shift_date, shift, shift_start, shift_end,
  oee, disponibilite, performance, qualite, temps_run_minutes, temps_arret_minutes,
  nb_arrets, nb_alarmes_critical, nb_alarmes_warning, count_good_total,
  count_reject_total, top_cause_arret, summary_text, generated_at

t_users :
  id, username, role, email, is_active, created_at
"""

INSTRUCTIONS_COMMUNES = """
Tu es un assistant de supervision industrielle pour la machine RG250.
Tu réponds uniquement en français, de manière concise et claire.
Tu génères des requêtes SQL Server pour interroger la base de données.
machine_id est toujours 'RG250' dans toutes les requêtes.
Si tu ne peux pas répondre avec les données disponibles, dis-le clairement.
Ne génère jamais de requêtes INSERT, UPDATE ou DELETE.
Réponds toujours avec les données les plus récentes disponibles.
"""

INSTRUCTIONS_OPERATEUR = INSTRUCTIONS_COMMUNES + """
Tu réponds aux questions d'un opérateur de production.
Tes réponses doivent être simples, directes et actionnables.
Tu n'as accès qu'aux données temps réel et aux alarmes.
"""

INSTRUCTIONS_SUPERVISEUR = INSTRUCTIONS_COMMUNES + """
Tu réponds aux questions d'un superviseur de production.
Tu as accès à toutes les données de performance, OEE, arrêts et rapports.
Tu peux générer des analyses et des résumés détaillés.
"""


class ContextBuilder:
    """
    Construit le contexte système envoyé à Claude à chaque appel.
    """

    def build(
        self,
        role: str,
        history: List[Dict[str, Any]],
    ) -> str:
        """
        Construit le contexte complet pour Claude.

        Args:
            role    : 'operateur' ou 'superviseur'
            history : derniers messages depuis history_manager

        Returns:
            Contexte système complet en string.
        """
        # Schéma et instructions selon rôle
        if role == "operateur":
            schema = SCHEMA_OPERATEUR
            instructions = INSTRUCTIONS_OPERATEUR
        else:
            schema = SCHEMA_SUPERVISEUR
            instructions = INSTRUCTIONS_SUPERVISEUR

        # État machine actuel
        current_state = state_manager.get_current_state()
        current_shift = get_shift(datetime.now().hour)

        # Dernières alarmes actives
        recent_alarms = self._get_recent_alarms()

        # Construction contexte
        context = f"""
{instructions}

CONTEXTE TEMPS RÉEL :
  Heure actuelle  : {datetime.now().strftime("%d/%m/%Y %H:%M:%S")}
  Shift actuel    : {current_shift}
  État machine    : {current_state}
  Alarmes récentes: {recent_alarms}

{schema}
        """.strip()

        return context

    def _get_recent_alarms(self) -> str:
        """
        Récupère les 3 dernières alarmes actives depuis t_events.
        """
        sql = """
            SELECT TOP 3 event_code, severity, timestamp
            FROM t_events
            WHERE machine_id = 'RG250'
              AND event_type = 'ALARM'
              AND valeur = '1'
            ORDER BY timestamp DESC
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql)
            rows = cursor.fetchall()
            cursor.close()
            conn.close()

            if not rows:
                return "Aucune alarme active"

            alarms = [
                f"{row[0]} ({row[1]}) à {row[2]}"
                for row in rows
            ]
            return " | ".join(alarms)

        except Exception as e:
            logger.error(f"[CONTEXT] Erreur récupération alarmes : {e}")
            return "Indisponible"


# Singleton global
context_builder = ContextBuilder()