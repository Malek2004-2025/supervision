"""
Mapping event_code vers entiers pour ML
Chargé depuis la table event_codes au démarrage
"""
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class EventCodeMapper:
    """
    Maintient le mapping event_code → entier
    Chargé depuis SQL au démarrage
    """
    
    def __init__(self):
        self._mapping: Dict[str, int] = {}
        self._reverse_mapping: Dict[int, str] = {}

    def _reset(self) -> None:
        self._mapping.clear()
        self._reverse_mapping.clear()
    
    def load_from_dict(self, event_codes: Dict[str, Dict]):
        """
        Charge le mapping depuis le dict event_codes (déjà en mémoire)
        
        Args:
            event_codes: dict retourné par database.load_event_codes()
        """
        try:
            self._reset()

            # Créer mapping séquentiel par ordre alphabétique
            sorted_codes = sorted(event_codes.keys())
            
            for idx, tag in enumerate(sorted_codes, start=1):
                event_code = event_codes[tag].get('event_code', tag)
                self._mapping[event_code] = idx
                self._reverse_mapping[idx] = event_code
            
            logger.info(f"[EVENT_CODE_MAPPER] Loaded {len(self._mapping)} event codes")
            
        except Exception as e:
            logger.error(f"[EVENT_CODE_MAPPER] Failed to load mapping: {e}")
            raise

    def load_from_mapping(self, event_code_mapping: Dict[str, int]) -> None:
        """
        Charge directement un mapping event_code -> entier.
        Utilisé pour réinjecter le mapping sauvegardé avec le modèle.
        """
        try:
            self._reset()

            for event_code, encoded in event_code_mapping.items():
                self._mapping[event_code] = int(encoded)
                self._reverse_mapping[int(encoded)] = event_code

            logger.info(
                f"[EVENT_CODE_MAPPER] Loaded direct mapping: {len(self._mapping)} event codes"
            )

        except Exception as e:
            logger.error(f"[EVENT_CODE_MAPPER] Failed to load direct mapping: {e}")
            raise
    
    def encode(self, event_code: str) -> int:
        """
        Convertit event_code en entier
        Retourne 0 si inconnu (fallback)
        """
        return self._mapping.get(event_code, 0)
    
    def decode(self, code: int) -> str:
        """
        Convertit entier en event_code
        """
        return self._reverse_mapping.get(code, "UNKNOWN")
    
    def exists(self, event_code: str) -> bool:
        """
        Vérifie si event_code existe
        """
        return event_code in self._mapping


# Instance globale singleton
event_code_mapper = EventCodeMapper()