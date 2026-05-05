"""
Chat Router - Endpoint FastAPI /chat pour le chatbot de supervision.

Rôle:
    Orchestre le pipeline complet du chatbot :
    contexte → intention → requête SQL → réponse Claude.
    Expose l'endpoint POST /chat consommé par le frontend.

Fonctionnalités principales:
    - Endpoint POST /chat
    - Orchestration context_builder → intent_matcher → query_engine → Claude
    - Sauvegarde conversation dans t_chat_history via history_manager
    - Adaptation réponse selon rôle (opérateur / superviseur)
    - Gestion erreurs avec messages clairs

Points d'implémentation clés:
    - Reçoit : question (str), role (str), session_id (str)
    - role : 'operateur' ou 'superviseur' — transmis par le frontend
    - session_id : généré côté frontend — opaque pour le backend
    - Historique : 5 derniers messages injectés dans le contexte
    - Claude reçoit : contexte système + historique + données SQL + question
    - Retourne : réponse (str), intent (str), session_id (str)
    - Utilise httpx pour appel Claude API final
"""

import logging
import json
from typing import Any, Dict, List, Optional

import httpx
import os
from dotenv import load_dotenv

from fastapi import APIRouter
from pydantic import BaseModel

from app.chat.context_builder import context_builder, SCHEMA_OPERATEUR, SCHEMA_SUPERVISEUR
from app.chat.history_manager import history_manager
from app.chat.intent_matcher import intent_matcher, USE_MOCK_CLAUDE, mock_claude_response
from app.chat.query_engine import query_engine

from app.core.config import settings

load_dotenv()
logger = logging.getLogger(__name__)


router = APIRouter(prefix="/chat", tags=["chat"])


# ─── Modèles Pydantic ─────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question:   str
    role:       str         # 'operateur' ou 'superviseur'
    session_id: str


class ChatResponse(BaseModel):
    response:   str
    intent:     str
    session_id: str


# ─── Endpoint ─────────────────────────────────────────────────────────────────

@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Endpoint principal du chatbot.

    Pipeline :
        1. Charger historique conversation
        2. Construire contexte système selon rôle
        3. Identifier intention
        4. Exécuter requête SQL
        5. Appeler Claude avec contexte + données + question
        6. Sauvegarder conversation
        7. Retourner réponse
    """
    question   = request.question.strip()
    role       = request.role.lower()
    session_id = request.session_id

    logger.info(f"[CHAT] question={question!r} role={role} session={session_id}")

    # Valider rôle
    if role not in ("operateur", "superviseur"):
        role = "operateur"

    # ── Étape 1 — Historique ──────────────────────────────────────────────────
    history = history_manager.get_history(session_id, limit=5)

    # ── Étape 2 — Contexte système ────────────────────────────────────────────
    system_context = context_builder.build(role=role, history=history)

    # ── Étape 3 — Intention ───────────────────────────────────────────────────
    intent = intent_matcher.match(question=question, role=role)
    logger.debug(f"[CHAT] intent={intent}")

    # ── Étape 4 — Requête SQL ─────────────────────────────────────────────────
    schema = SCHEMA_OPERATEUR if role == "operateur" else SCHEMA_SUPERVISEUR
    sql_results = query_engine.execute(
        intent=intent,
        question=question,
        schema=schema,
    )

    

    # ── Étape 5 — Appel Claude ────────────────────────────────────────────────
    response_text = await _call_claude(
        system_context=system_context,
        history=history,
        question=question,
        sql_results=sql_results,
        intent=intent,
    )

    # ── Étape 6 — Sauvegarde conversation ────────────────────────────────────
    history_manager.save_message(session_id, "user", question)
    history_manager.save_message(session_id, "assistant", response_text)

    return ChatResponse(
        response=response_text,
        intent=intent,
        session_id=session_id,
    )


# ─── Appel Claude final ───────────────────────────────────────────────────────

async def _call_claude(
    system_context: str,
    history: List[Dict[str, Any]],
    question: str,
    sql_results: List[Dict[str, Any]],
    intent: str,
) -> str:
    """
    Appelle Claude API avec contexte + historique + données SQL + question.

    Returns:
        Réponse en langage naturel en français.
    """
    # Construction message utilisateur avec données SQL
    if sql_results:
        data_block = f"\nDONNÉES SQL :\n{_format_results(sql_results)}\n"
    else:
        data_block = "\nDONNÉES SQL : Aucune donnée disponible.\n"

    user_message = f"{data_block}\nQUESTION : {question}"

    # Construit une liste de messages Claude valide même si l'historique BD est vide/invalide.
    messages: List[Dict[str, Any]] = []
    for item in history or []:
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append(
                {
                    "role": role,
                    "content": [{"type": "text", "text": content}],
                }
            )

    messages.append(
        {
            "role": "user",
            "content": [{"type": "text", "text": user_message}],
        }
    )

    # Si les mocks sont activés, retourner une réponse simulée sans appeler l'API
    try:
        if USE_MOCK_CLAUDE:
            # Utiliser le helper mock_claude_response défini dans intent_matcher
            try:
                return mock_claude_response(question, sql_results)
            except Exception:
                return "(MOCK) Réponse simulée indisponible."
        logger.info(f"[CHAT] Payload messages : {json.dumps(messages, ensure_ascii=False)}")
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                settings.GROQ_API_URL,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {settings.GROQ_API_KEY}",
                },
                json={
                    "model": settings.GROQ_MODEL,
                    "max_tokens": 500,
                    "messages": [{"role": "system", "content": system_context}] + messages,
                },
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()

    except httpx.HTTPStatusError as e:
        logger.error(
            f"[CHAT] Claude HTTPStatusError {e.response.status_code}: {e.response.text}"
        )
        return "Je suis désolé, une erreur est survenue. Veuillez réessayer."
    except httpx.RequestError as e:
        logger.error(f"[CHAT] Claude RequestError: {e}")
        return "Je suis désolé, une erreur est survenue. Veuillez réessayer."
    except Exception as e:
        logger.error(f"[CHAT] Erreur appel Claude API : {e}", exc_info=True)
        return f"Erreur: {str(e)}"


def _format_results(results: List[Dict[str, Any]]) -> str:
    """
    Formate les résultats SQL en texte lisible pour Claude.
    """
    if not results:
        return "Aucun résultat."

    lines = []
    for i, row in enumerate(results[:20], 1):  # Limite 20 lignes
        line = " | ".join(f"{k}={v}" for k, v in row.items())
        lines.append(f"  {i}. {line}")

    return "\n".join(lines)