"""
app/parsing/line_format.py

Contrat unique du format de ligne dans tout le pipeline.
Toutes les lignes produites par FileReader ont exactement ce format :

    "Tag: M01024 | Value: 1 | Date: 27/03/2026 11:30:12"

Un seul endroit à corriger si le format évolue.
"""

import re
from typing import Optional

# Format canonique produit par FileReader._read_new_lines_xml
LINE_FORMAT = "Tag: {tag} | Value: {value} | Date: {date}"

# Regex compilée une seule fois
_LINE_PATTERN = re.compile(
    r"^Tag:\s*(?P<tag>\S+)\s*\|\s*Value:\s*(?P<value>[^|]*?)\s*\|\s*Date:\s*(?P<date>.+)$"
)


def extract_tag(line: str) -> Optional[str]:
    """
    Extrait le tag depuis une ligne au format canonique.

    Returns:
        Le tag (ex: 'M01024') ou None si la ligne est malformée.
    """
    match = _LINE_PATTERN.match(line.strip())
    if not match:
        return None
    return match.group("tag")


def extract_fields(line: str) -> Optional[tuple[str, str, str]]:
    """
    Extrait (tag, value, date) depuis une ligne au format canonique.

    Returns:
        Tuple (tag, value, date) ou None si la ligne est malformée.
    """
    match = _LINE_PATTERN.match(line.strip())
    if not match:
        return None
    return match.group("tag"), match.group("value"), match.group("date")


def build_line(tag: str, value: str, date: str) -> str:
    """
    Construit une ligne au format canonique.
    Utilisé uniquement par FileReader — centralisé ici pour cohérence.
    """
    return f"Tag: {tag} | Value: {value} | Date: {date}"
