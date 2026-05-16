"""
app/parsing/parser.py :
Parser et enrichisseur de données PME - Normalisation et réconciliation.

Rôle:
    Transforme les lignes brutes du PME en objets structurés.
    Enrichit les données via le référentiel d'événements (t_event_codes).

Fonctionnalités principales:
    - Parse format texte PME (Tag, Valeur, Date/Horodatage)
    - Validation et nettoyage des timestamps
    - Enrichissement via mappage t_event_codes (DB)
    - Ignorance gracieuse de tags inconnus
    - Gestion des erreurs de format et type
    - Output objets normalisés prêts à validation

Points d'implémentation clés:
    - Utilise extract_fields depuis line_format.py (contrat unique)
    - data_type lu depuis event_codes (chargé depuis SQL)
    - machine_id = "RG250" constante (une seule machine)
    - Log uniquement des batch traités non-vides
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.parsing.line_format import extract_fields

logger = logging.getLogger(__name__)


def _convert_value(raw_value: str, data_type: str) -> tuple[Any, Any]:
    """
    Conversion de la valeur selon data_type.
    Retourne (valeur_interpretee, valeur_numerique) où :
    - valeur_interpretee : la valeur brute conservée telle quelle
    - valeur_numerique   : forme numérique pour SQL/ML, ou None si non convertible
    """
    dt = (data_type or "BOOL").upper()

    if dt == "BOOL":
        v = raw_value.strip().lower()
        if v in ("1", "true"):
            return raw_value, 1
        if v in ("0", "false"):
            return raw_value, 0
        try:
            num = int(raw_value)
            return raw_value, 1 if num != 0 else 0
        except ValueError:
            logger.warning(f"[PARSER] Valeur BOOL invalide, conservée brute : {raw_value!r}")
            return raw_value, None

    if dt in ("INT", "DINT", "WORD"):
        try:
            num = int(raw_value)
            return raw_value, num
        except ValueError:
            logger.warning(f"[PARSER] Valeur {dt} invalide, conservée brute : {raw_value!r}")
            return raw_value, None

    if dt in ("LREAL", "REAL", "FLOAT"):
        try:
            num = float(raw_value.replace(",", "."))
            return raw_value, num
        except ValueError:
            logger.warning(f"[PARSER] Valeur {dt} invalide, conservée brute : {raw_value!r}")
            return raw_value, None

    # Type inconnu : valeur brute conservée
    return raw_value, None


def _convert_timestamp(
    raw_timestamp: str,
) -> tuple[Optional[str], Optional[int], Optional[int]]:
    """
    Conversion DD/MM/YYYY HH:MM:SS → ISO 8601 (YYYY-MM-DDTHH:MM:SS).
    Extrait aussi hour_of_day et day_of_week (0 = lundi, 6 = dimanche).
    Retourne (None, None, None) si le timestamp est invalide.
    """
    raw_timestamp = raw_timestamp.strip()
    try:
        dt = datetime.strptime(raw_timestamp, "%d/%m/%Y %H:%M:%S")
    except ValueError:
        logger.warning(f"[PARSER] Timestamp invalide ignoré : {raw_timestamp!r}")
        return None, None, None

    iso_ts = dt.strftime("%Y-%m-%dT%H:%M:%S")
    return iso_ts, dt.hour, dt.weekday()


def parse_lines(
    lines: List[str],
    event_codes: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Transforme les lignes brutes du FileReader en objets enrichis.

    Args:
        lines       : lignes au format canonique "Tag: X | Valeur: Y | Date: Z"
        event_codes : référentiel chargé depuis t_event_codes (via database.py)

    Returns:
        Liste de dicts prêts pour validation et feature engineering.
    """
    results: List[Dict[str, Any]] = []

    for raw_line in lines:

        # Contrat unique depuis line_format.py — remplace _parse_raw_line
        fields = extract_fields(raw_line)
        if fields is None:
            logger.warning(f"[PARSER] Ligne malformée ignorée : {raw_line!r}")
            continue

        tag, raw_value, raw_timestamp = fields

        # Recherche dans le référentiel event_codes
        # Normalement déjà filtré par FileReader, mais on sécurise
        meta = event_codes.get(tag)
        if meta is None:
            logger.warning(f"[PARSER] Tag sans référentiel ignoré : {tag}")
            continue

        # data_type lu depuis SQL — correctement chargé dans database.py
        data_type = (meta.get("data_type") or "BOOL").upper()

        # Conversion valeur
        interpreted_raw, numeric_value = _convert_value(raw_value, data_type)

        # Conversion timestamp
        iso_ts, hour_of_day, day_of_week = _convert_timestamp(raw_timestamp)
        if iso_ts is None:
            continue

        results.append({
            "tag":                  tag,
            "raw_value":            interpreted_raw,
            "value":                numeric_value,
            "data_type":            data_type,
            "event_code":           meta.get("event_code"),
            "event_type":           meta.get("event_type"),
            "severity":             meta.get("severity"),
            "label_default":        meta.get("label_default"),
            "timestamp":            iso_ts,
            "ligne": meta.get("ligne", "GL"),
            "hour_of_day":          hour_of_day,
            "day_of_week":          day_of_week,
            "machine_id":           "RG250",
            "predicted_criticality": None,
        })

    if results:
        logger.info(f"[PARSER] {len(results)} ligne(s) parsée(s) et enrichie(s)")

    return results
