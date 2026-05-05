"""
Intent Matcher - Identification de l'intention depuis la question utilisateur.

Rôle:
    Identifie l'intention de la question parmi les 61 intentions connues.
    Retourne l'intention identifiée ou UNKNOWN pour le fallback SQL dynamique.

Fonctionnalités principales:
    - Envoi question + liste intentions à Claude
    - Retourne intention identifiée ou UNKNOWN
    - Intentions filtrées selon le rôle (opérateur / superviseur)
    - Logging intention identifiée avec confiance

Points d'implémentation clés:
    - Appel Claude API léger — max_tokens=50 (juste le nom de l'intention)
    - Claude retourne uniquement le nom de l'intention en majuscules
    - UNKNOWN si aucune intention ne correspond
    - Intentions opérateur : sous-ensemble des 61 intentions
    - Utilise httpx pour appel API
"""

import logging
from typing import Optional
from app.core.config import settings

import httpx

logger = logging.getLogger(__name__)

USE_MOCK_CLAUDE = False
def mock_intent(question):
    q = question.lower()
    # Anglais/français heuristiques simples
    if "alarm" in q or "alarme" in q:
        return "ALARM_ACTIVE"
    if "production" in q or "pièces" in q or "pièce" in q:
        return "PRODUCTION_SHIFT_COUNT"
    if "trs" in q or "tr s" in q or "oee" in q:
        if "jour" in q or "today" in q or "aujourd" in q:
            return "OEE_TODAY"
        if "semaine" in q or "week" in q:
            return "OEE_WEEK"
        if "mois" in q or "month" in q:
            return "OEE_MONTH"
        return "OEE_SHIFT_NOW"
    if "temp" in q or "température" in q:
        return "TEMP_STATUS"
    if "état" in q or "etat" in q or "machine" in q:
        return "MACHINE_STATE"
    if "réservoir" in q or "reservoir" in q or "niveau" in q:
        return "TANK_LEVEL"
    return "UNKNOWN"

def mock_claude_response(question, results):
    return f"Voici ce que j'ai trouvé pour '{question}' : {results[:2]}"

# Use central settings for GROQ configuration

# Intentions opérateur — 17 questions V1
INTENTIONS_OPERATEUR = {
    "MACHINE_IS_RUNNING",
    "MACHINE_STATE",
    "MACHINE_STATE_DURATION",
    "ALARM_ACTIVE",
    "ALARM_LAST",
    "PRODUCTION_SHIFT_COUNT",
    "REJECT_RATE_NOW",
    "CURRENT_SPEED",
    "REJECT_COUNT_TODAY",
    "TANK_LEVEL",
    "TANK_TIME_REMAINING",
    "CARTON_STOCK",
    "TEMP_STATUS",
    "TEMP_STERIL_NOW",
    "TEMP_OUT_OF_RANGE",
    "ALARM_EXPLAIN",
    "ALARM_ACTION",
    "ALARM_SEVERITY",
    "ALARM_TODAY",
}

# Intentions superviseur — toutes les 61 questions V1
INTENTIONS_SUPERVISEUR = INTENTIONS_OPERATEUR | {
    "OEE_SHIFT_NOW",
    "OEE_TODAY",
    "OEE_WEEK",
    "OEE_MONTH",
    "OEE_BEST_SHIFT",
    "OEE_VS_LAST_WEEK",
    "PROD_COUNT_TODAY",
    "PROD_COUNT_WEEK",
    "PROD_COUNT_MONTH",
    "REJECT_RATE_TODAY",
    "REJECT_RATE_WEEK",
    "PROD_LOST_STOPS_WEEK",
    "STOPS_COUNT_TODAY",
    "STOPS_DURATION_SHIFT",
    "STOPS_TOP_CAUSE_MONTH",
    "STOPS_WORST_SHIFT",
    "REPORT_SHIFT",
    "REPORT_DAY",
    "REPORT_WEEK",
    "REPORT_MONTH",
    "REPORT_BETWEEN_DATES",
    "PROBLEMS_RECURRING_MONTH",
    "NOTIF_ALL_SENT",
    "NOTIF_LAST_CRITICAL",
    "DIAG_BEFORE_STOP",
    "DIAG_ALARM_ORDER",
    "DIAG_SPEED_AT_ALARM",
    "DIAG_TEMP_AT_ALARM",
    "DIAG_ALARM_PROGRESSIVE",
    "ALARM_FREQ_MONTH",
    "ALARM_SAME_HOUR",
    "ALARM_SAME_STATE",
    "ALARM_TOGETHER",
    "ALARM_MOST_FREQUENT",
    "ALARM_MOST_DOWNTIME",
    "ALARM_FIRST_OCCURRENCE",
    "ALARM_TOTAL_LOST_MONTH",
    "ALARM_MTBF",
    "MTBF_MONTH",
    "MTTR_MONTH",
    "COMPONENT_MOST_STOPS",
    "TEMP_STERIL_STABLE",
    "TEMP_RISING_TODAY",
    "TEMP_DEVIATION_WEEK",
}


class IntentMatcher:
    """
    Identifie l'intention de la question via Claude API.
    """

    def match(
        self,
        question: str,
        role: str,
    ) -> Optional[str]:
        """
        Identifie l'intention depuis la question.

        Args:
            question : question en langage naturel
            role     : 'operateur' ou 'superviseur'

        Returns:
            Nom de l'intention en majuscules ou 'UNKNOWN'.
        """
        intentions = (
            INTENTIONS_OPERATEUR
            if role == "operateur"
            else INTENTIONS_SUPERVISEUR
        )

        # Si mode mock activé, retourner une intention simulée
        if USE_MOCK_CLAUDE:
            intent = mock_intent(question)
            logger.debug(f"[INTENT][MOCK] Question={question!r} → Intent={intent}")
            # Si la valeur générée par le mock correspond déjà à une intention valide
            if intent in intentions:
                return intent
            # Sinon mapper quelques anciens labels vers les intentions actuelles
            legacy_mapping = {
                "GET_ALARMS": "ALARM_ACTIVE",
                "GET_PRODUCTION": "PRODUCTION_SHIFT_COUNT",
            }
            return legacy_mapping.get(intent, "UNKNOWN")

        q = question.lower()
        if "trs" in q or "tr s" in q or "oee" in q:
            if "jour" in q or "today" in q or "aujourd" in q:
                return "OEE_TODAY"
            if "semaine" in q or "week" in q:
                return "OEE_WEEK"
            if "mois" in q or "month" in q:
                return "OEE_MONTH"
            return "OEE_SHIFT_NOW"

        intentions_list = "\n".join(sorted(intentions))

        prompt = f"""
Tu es un système de classification d'intentions.
Identifie l'intention de la question parmi la liste suivante.
Réponds UNIQUEMENT avec le nom de l'intention en majuscules.
Si aucune intention ne correspond, réponds UNKNOWN.

INTENTIONS DISPONIBLES :
{intentions_list}

QUESTION : {question}
        """.strip()

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    settings.GROQ_API_URL,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
                    },
                    json={
                        "model": settings.GROQ_MODEL,
                        "max_tokens": 500,
                        "messages": [
                            {
                                "role": "system",
                                "content": "Tu es un système de classification d'intentions.",
                            },
                            {
                                "role": "user",
                                "content": prompt,
                            },
                        ],
                    },
                )
            if response.is_error:
                logger.error(
                    f"[INTENT] Groq API HTTP {response.status_code}: {response.text}"
                )
            response.raise_for_status()
            data = response.json()
            intent = data["choices"][0]["message"]["content"].strip().upper()

            # Vérifier que l'intention retournée est valide
            if intent not in intentions and intent != "UNKNOWN":
                logger.warning(
                    f"[INTENT] Intention invalide retournée : {intent!r} — "
                    f"fallback UNKNOWN"
                )
                return "UNKNOWN"

            logger.debug(f"[INTENT] Question={question!r} → Intent={intent}")
            return intent

        except httpx.HTTPStatusError as e:
            logger.error(
                f"[INTENT] Groq HTTPStatusError {e.response.status_code}: {e.response.text}"
            )
            return "UNKNOWN"
        except httpx.RequestError as e:
            logger.error(f"[INTENT] Groq RequestError: {e}")
            return "UNKNOWN"
        except Exception as e:
            logger.error(f"[INTENT] Erreur appel Groq API : {e}")
            return "UNKNOWN"


# Singleton global
intent_matcher = IntentMatcher()