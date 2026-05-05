import logging
from typing import List, Dict, Any
from app.core.database import get_connection

logger = logging.getLogger(__name__)


def insert_measures(measures: List[Dict[str, Any]]) -> None:
    """
    Insère un batch de mesures dans t_measures.

    Args:
        measures : liste d'objets classifiés de type TEMP, PRODUCTION,
                   PROCESS, SETPOINT ou ANALOG
    """
    if not measures:
        return

    sql = """
        INSERT INTO t_measures (
            machine_id,
            timestamp,
            tag_plc,
            event_code,
            event_type,
            valeur,
            data_type,
            shift,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, GETDATE())
    """

    rows = [
        (
            obj["machine_id"],
            obj["timestamp"],
            obj["tag"],
            obj.get("event_code"),
            obj.get("event_type"),
            obj.get("value"),
            obj.get("data_type"),
            obj.get("shift"),
        )
        for obj in measures
    ]

    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.executemany(sql, rows)
        conn.commit()
        cursor.close()
        conn.close()
        logger.info(f"[MEASURE_WRITER] {len(rows)} mesure(s) insérée(s) dans t_measures")

    except Exception as e:
        logger.error(f"[MEASURE_WRITER] Erreur insertion t_measures : {e}")
        raise