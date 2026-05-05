"""
Router - Enrichissement et routage vers le batch manager.

Rôle:
    Reçoit l'objet classifié depuis le pipeline principal.
    Calcule le shift et envoie au batch_manager.

Fonctionnalités principales:
    - Calcul shift depuis hour_of_day via get_shift()
    - Routage transparent vers batch_manager
    - Logging objets routés avec shift calculé
    - Rejet silencieux des objets sans event_type

Points d'implémentation clés:
    - Ne mute pas l'objet original — travaille sur copie
    - get_shift() depuis core/utils.py
    - batch_manager singleton depuis writer/batch_manager.py
    - Appelé depuis main.py après classification ML
"""

import logging
from typing import Dict, Any

from app.core.utils import get_shift
from app.writer.batch_manager import batch_manager

logger = logging.getLogger(__name__)


def route(obj: Dict[str, Any]) -> None:
    """
    Enrichit l'objet avec le shift et l'envoie au batch_manager.

    Args:
        obj : objet classifié depuis le pipeline
    """
    if not obj.get("event_type"):
        logger.debug(f"[ROUTER] Objet sans event_type ignoré : {obj.get('tag')}")
        return

    # Travail sur copie — ne pas muter l'objet original
    enriched = obj.copy()

    # Calcul shift depuis hour_of_day
    hour = enriched.get("hour_of_day", 0)
    enriched["shift"] = get_shift(hour)

    logger.debug(
        f"[ROUTER] {enriched.get('tag')} | "
        f"event_type={enriched.get('event_type')} | "
        f"shift={enriched['shift']}"
    )

    batch_manager.add(enriched)