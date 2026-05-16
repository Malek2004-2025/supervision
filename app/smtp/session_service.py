# app/services/session_service.py

import logging
from app.core.database import get_connection

logger = logging.getLogger(__name__)


def get_connected_emails():
    """Retourne les emails des utilisateurs connectés en ce moment."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT email 
            FROM t_sessions
            WHERE is_active = 1
            AND expires_at > GETDATE()
            AND role IN ('OPERATEUR', 'SUPERVISEUR')
        """)
        return [row[0] for row in cursor.fetchall()]
    except Exception as e:
        logger.error(f"[SESSION] Erreur get_connected_emails : {e}")
        return []
    finally:
        conn.close()


def ouvrir_session(email: str, role: str):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO t_sessions (ad_username, email, role, is_active, expires_at)
            VALUES (?, ?, ?, 1, DATEADD(HOUR, 8, GETDATE()))
        """, (email, email, role))          # ✅ tuple
        conn.commit()
    except Exception as e:
        logger.error(f"[SESSION] Erreur ouvrir_session : {e}")
    finally:
        conn.close()


def fermer_session(email: str):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE t_sessions 
            SET is_active = 0
            WHERE email = ? AND is_active = 1   -- ✅ filtre sur email
        """, (email,))                          # ✅ tuple
        conn.commit()
    except Exception as e:
        logger.error(f"[SESSION] Erreur fermer_session : {e}")
    finally:
        conn.close()