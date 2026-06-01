"""
Helper pour récupérer la liste d'adresses associées à une session
depuis la table `t_session`.
"""

import logging
from typing import List, Optional

from app.core.database import get_connection

logger = logging.getLogger(__name__)


def get_recipients_from_session(session_id: str) -> List[str]:
    """Retourne la liste d'adresses email liées à une session.

    Args:
        session_id: identifiant de session (clé dans t_session)

    Returns:
        Liste d'adresses email (vide si aucune trouvée).
    """
    sql = "SELECT email " \
    "FROM t_session " \
    "WHERE session_id = ? " \
    "AND email IS NOT NULL"

    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(sql, (session_id,))
        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        emails = []
        for row in rows:
            if not row:
                continue
            email = str(row[0]).strip()
            if email:
                # Si plusieurs adresses sont stockées dans une cellule séparées par des virgules,
                # splitter et nettoyer.
                if "," in email:
                    parts = [p.strip() for p in email.split(",") if p.strip()]
                    emails.extend(parts)
                else:
                    emails.append(email)

        # Dédupliquer
        unique_emails = list(dict.fromkeys(emails))
        return unique_emails

    except Exception as e:
        logger.error(f"[SMTP] Erreur lecture t_session pour session_id={session_id}: {e}")
        return []
