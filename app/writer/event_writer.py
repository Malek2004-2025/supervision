"""
Writer t_events - Insertion batch des événements discrets.

Rôle:
    Insère les événements classifiés (ALARM, STATE) dans t_events.
    Appelé par batch_manager au moment du flush.

Fonctionnalités principales:
    - Insert batch via executemany (une seule connexion par flush)
    - Mapping champs objet Python → colonnes t_events
    - Gestion erreurs insert avec logging détaillé
    - Connexion ouverte/fermée à chaque flush (pas de pool persistant)

Points d'implémentation clés:
    - Utilise get_connection() depuis core/database.py
    - shift calculé depuis get_shift() avant d'arriver ici
    - predicted_criticality peut être None (STORE_ONLY)
    - machine_id toujours "RG250" (constante)
    - En cas d'erreur partielle : log + skip, pas de crash pipeline
"""
import logging
from typing import List, Dict, Any
from app.core.database import get_connection

logger = logging.getLogger(__name__)


def insert_events(events: List[Dict[str, Any]]) -> None:
    """
    Insère un batch d'événements dans t_events.

    Args:
        events : liste d'objets classifiés de type ALARM ou STATE
    """
    if not events:
        return

    sql = """
        INSERT INTO t_events (
            machine_id,
            timestamp,
            tag_plc,
            event_code,
            event_type,
            valeur,
            severity,
            predicted_criticality,
            classification_method,
            shift,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, GETDATE())
    """

    rows = [
        (
            obj["machine_id"],
            obj["timestamp"],
            obj["tag"],
            obj.get("event_code"),
            obj.get("event_type"),
            str(obj["raw_value"]),
            obj.get("severity"),
            obj.get("predicted_criticality"),
            obj.get("classification_method"),
            obj.get("shift"),
        )
        for obj in events
    ]

    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.executemany(sql, rows)
        conn.commit()
        cursor.close()
        conn.close()
        logger.info(f"[EVENT_WRITER] {len(rows)} événement(s) insérés dans t_events")

    except Exception as e:
        logger.error(f"[EVENT_WRITER] Erreur insertion t_events : {e}")
        raise