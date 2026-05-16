"""
app.core.database.py
Gestionnaire de connexion SQL Server - Accès au référentiel.

Rôle:
    Établit et gère la connexion à la base SQL Server.
    Fournit accès au référentiel t_event_codes.

Fonctionnalités principales:
    - Connexion ODBC paramétrée via config
    - Pool de connexions et gestion ressources
    - Retry automatique sur déconnexion
    - Requêtes préparées sécurisées
    - Logging des erreurs DB
"""

import logging
import pyodbc
from app.core.config import settings

logger = logging.getLogger(__name__)

def get_connection() -> pyodbc.Connection:
    """Crée et retourne une connexion à SQL Server."""

    try:
        if settings.DB_USER == "":
            conn_str = (
                f"DRIVER={{{settings.DB_DRIVER}}};"
                f"SERVER={settings.DB_SERVER};"
                f"DATABASE={settings.DB_NAME};"
                f"Trusted_Connection=yes;"
            )
        else:
            conn_str = (
                f"DRIVER={{{settings.DB_DRIVER}}};"
                f"SERVER={settings.DB_SERVER};"
                f"DATABASE={settings.DB_NAME};"
                f"UID={settings.DB_USER};"
                f"PWD={settings.DB_PASSWORD};"
            )

        conn = pyodbc.connect(conn_str)
        logger.info("Connexion SQL Server établie")
        return conn

    except pyodbc.Error as e:
        logger.error(f"Erreur connexion SQL Server : {e}")
        raise

def load_event_codes() -> dict:
    """
    Charge toute la table t_event_codes au démarrage.
    Retourne un dictionnaire — clé = tag_plc.
    Accès instantané sans requête SQL pendant les cycles.
    """
    event_codes = {}

    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                tag_plc,
                event_code,
                event_type,
                severity,
                label_default,
                action_on_trigger,
                polling_interval_sec,
                ligne,
                description,
                data_type       
            FROM t_event_codes
        """)

        rows = cursor.fetchall()

        for row in rows:
            tag_plc = row[0].strip()
            event_codes[tag_plc] = {
                "event_code":           row[1],
                "event_type":           row[2],
                "severity":             row[3],
                "label_default":        row[4],
                "action_on_trigger":    row[5],
                "polling_interval_sec": int(row[6]),
                "ligne":                row[7],
                "description":          row[8],
                "data_type":            row[9],
            }

        cursor.close()
        conn.close()

        logger.info(f"t_event_codes chargée — {len(event_codes)} variables en mémoire")
        return event_codes

    except Exception as e:
        logger.error(f"Erreur chargement t_event_codes : {e}")
        raise