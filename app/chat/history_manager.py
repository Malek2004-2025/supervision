"""
History Manager - Gestion de l'historique des conversations dans t_chat_history.

Rôle:
    Lit et écrit l'historique des conversations dans t_chat_history.
    Fournit les derniers messages au context_builder pour la mémoire conversationnelle.

Fonctionnalités principales:
    - Lecture des N derniers messages par session
    - Écriture message utilisateur et réponse assistant
    - Association shift actuel à chaque message
    - Nettoyage automatique des sessions expirées

Points d'implémentation clés:
    - Limite à 5 messages par défaut (configurable)
    - session_id généré côté frontend — opaque pour le backend
    - role : 'user' ou 'assistant' uniquement
    - Utilise get_connection() depuis core/database.py
    - get_shift() depuis core/utils.py
"""

import logging
from datetime import datetime
from typing import Any, Dict, List

from app.core.database import get_connection
from app.core.utils import get_shift

logger = logging.getLogger(__name__)

DEFAULT_HISTORY_LIMIT = 5


class HistoryManager:
    """
    Lit et écrit l'historique des conversations dans t_chat_history.
    """

    def get_history(
        self,
        session_id: str,
        limit: int = DEFAULT_HISTORY_LIMIT,
    ) -> List[Dict[str, Any]]:
        """
        Récupère les derniers messages d'une session.

        Args:
            session_id : identifiant de session
            limit      : nombre maximum de messages à retourner

        Returns:
            Liste de dicts {role, message} ordonnés du plus ancien au plus récent.
        """
        sql = """
            SELECT TOP (?) role, message
            FROM t_chat_history
            WHERE session_id = ? AND machine_id = 'RG250'
            ORDER BY timestamp DESC
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (limit, session_id))
            rows = cursor.fetchall()
            cursor.close()
            conn.close()

            # Inverser pour ordre chronologique
            history = [
                {"role": row[0], "content": row[1]}
                for row in reversed(rows)
            ]

            logger.debug(
                f"[HISTORY] {len(history)} message(s) chargés "
                f"pour session {session_id}"
            )
            return history

        except Exception as e:
            logger.error(f"[HISTORY] Erreur lecture t_chat_history : {e}")
            return []

    def save_message(
        self,
        session_id: str,
        role: str,
        message: str,
    ) -> None:
        """
        Sauvegarde un message dans t_chat_history.

        Args:
            session_id : identifiant de session
            role       : 'user' ou 'assistant'
            message    : contenu du message
        """
        shift = get_shift(datetime.now().hour)

        sql = """
            INSERT INTO t_chat_history (
                session_id,
                machine_id,
                timestamp,
                role,
                message,
                shift,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, GETDATE())
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (
                session_id,
                "RG250",
                datetime.now(),
                role,
                message,
                shift,
            ))
            conn.commit()
            cursor.close()
            conn.close()

            logger.debug(
                f"[HISTORY] Message sauvegardé — "
                f"session={session_id} role={role}"
            )

        except Exception as e:
            logger.error(f"[HISTORY] Erreur INSERT t_chat_history : {e}")


# Singleton global
history_manager = HistoryManager()