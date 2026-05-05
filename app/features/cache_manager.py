"""
Manager de cache - Mémoire court terme variables.

Rôle:
    Maintient les dernières valeurs observées pour chaque tag.
    Fournit accès rapide et calcul de features simples (delta, ratio).

Fonctionnalités principales:
    - Cache clé-valeur par tag
    - Timestamp dernière mise à jour
    - Calcul delta (changement valeur)
    - Calcul ratio (rapports entre variables)
    - TTL configurable (expiration entrées)

Points d'implémentation clés:
    - LRU via OrderedDict (O(1) au lieu de list.remove O(n))
    - _last_known : dernière valeur vue par tag sans TTL
    - maybe_prefetch() : timer interne 5 secondes, appelé depuis main.py
    - Cache miss loggé en debug (pas warning)
"""

import logging
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from app.core.constants import (
    CACHE_MAX_SIZE,
    CACHE_TTL_SECONDS,
    ML_REQUIRED_TAGS,
    PREFETCH_ENABLED,
    PREFETCH_INTERVAL_SECONDS,
)

logger = logging.getLogger(__name__)


class TagValue:
    """Structure pour stocker une valeur tag avec métadonnées."""

    def __init__(self, tag: str, value: Any, timestamp: datetime, data_type: str):
        self.tag = tag
        self.value = value
        self.timestamp = timestamp
        self.data_type = data_type
        self.ttl_expiry = timestamp + timedelta(seconds=CACHE_TTL_SECONDS)

    def is_expired(self) -> bool:
        return datetime.now() > self.ttl_expiry

    def age_seconds(self) -> float:
        return (datetime.now() - self.timestamp).total_seconds()


class CacheManager:
    """
    Tag Value Cache avec LRU eviction et Active Prefetch.

    _cache      : valeurs avec TTL — expirables, LRU eviction
    _last_known : dernière valeur vue par tag, sans TTL
                  Source du prefetch quand un tag expire entre deux lectures PME.
    """

    def __init__(self):
        # OrderedDict pour LRU O(1) — move_to_end + popitem(last=False)
        self._cache: OrderedDict[str, TagValue] = OrderedDict()
        self._max_size = CACHE_MAX_SIZE

        # Dernière valeur connue par tag — pas de TTL, pas d'eviction
        # Grandit uniquement jusqu'au nombre de tags uniques vus
        self._last_known: Dict[str, TagValue] = {}

        # Statistiques
        self._hits = 0
        self._misses = 0
        self._expirations = 0
        self._prefetch_count = 0

        # Timer prefetch interne
        self._last_prefetch: float = 0.0
        self._prefetch_interval = PREFETCH_INTERVAL_SECONDS

    # =========================================================================
    # SET / GET
    # =========================================================================

    def set(self, tag: str, value: Any, timestamp: datetime, data_type: str) -> None:
        """
        Ajoute ou met à jour un tag dans le cache.
        Met aussi à jour _last_known (sans TTL).
        """
        tag_value = TagValue(tag, value, timestamp, data_type)

        # LRU eviction si cache plein et tag nouveau
        if tag not in self._cache and len(self._cache) >= self._max_size:
            self._evict_lru()

        # Stocker dans cache principal
        self._cache[tag] = tag_value

        # LRU : déplacer en fin (most recently used)
        self._cache.move_to_end(tag)

        # Mettre à jour last_known — toujours, sans TTL
        self._last_known[tag] = tag_value

        logger.debug(f"[CACHE] SET {tag} = {value}")

    def get(self, tag: str) -> Optional[Any]:
        """
        Récupère valeur depuis cache.
        - Tag absent → None (debug, pas warning)
        - Tag expiré → retourne valeur stale + log warning
        - Tag frais → retourne valeur
        """
        if tag not in self._cache:
            self._misses += 1
            logger.debug(f"[CACHE MISS] {tag}")
            return None

        tag_value = self._cache[tag]

        # LRU : déplacer en fin (most recently used)
        self._cache.move_to_end(tag)

        if tag_value.is_expired():
            self._expirations += 1
            logger.warning(
                f"[CACHE EXPIRED] {tag} age: {tag_value.age_seconds():.1f}s "
                "(returning stale value)"
            )
            self._hits += 1
            return tag_value.value

        self._hits += 1
        return tag_value.value

    def get_with_metadata(self, tag: str) -> Optional[TagValue]:
        """
        Récupère TagValue complet (valeur + métadonnées).
        Utilisé par FeatureAssembler pour détecter staleness.
        """
        return self._cache.get(tag)

    # =========================================================================
    # LRU EVICTION
    # =========================================================================

    def _evict_lru(self) -> None:
        """
        Éviction LRU : supprime le tag le moins récemment utilisé.
        OrderedDict.popitem(last=False) → O(1).
        """
        if not self._cache:
            return
        lru_tag, _ = self._cache.popitem(last=False)
        logger.debug(f"[CACHE EVICT] LRU evicted: {lru_tag}")

    # =========================================================================
    # ACTIVE PREFETCH
    # =========================================================================

    def maybe_prefetch(self) -> None:
        """
        Point d'entrée prefetch appelé depuis main.py à chaque cycle.
        Le CacheManager décide lui-même si l'intervalle est écoulé.
        Ne fait rien si PREFETCH_ENABLED=False ou intervalle non écoulé.
        """
        if not PREFETCH_ENABLED:
            return

        now = time.time()
        if (now - self._last_prefetch) < self._prefetch_interval:
            return

        self._last_prefetch = now
        self._run_prefetch()

    def _run_prefetch(self) -> None:
        """
        Parcourt ML_REQUIRED_TAGS.
        Pour chaque tag absent ou expiré dans _cache :
            → recopie depuis _last_known avec TTL frais
        """
        refreshed: List[str] = []
        unavailable: List[str] = []

        for tag in ML_REQUIRED_TAGS:
            # Tag frais dans le cache → rien à faire
            if tag in self._cache and not self._cache[tag].is_expired():
                continue

            # Tag absent ou expiré → chercher dans last_known
            if tag in self._last_known:
                last = self._last_known[tag]
                # Remettre en cache avec timestamp now → TTL reset
                self.set(
                    tag=tag,
                    value=last.value,
                    timestamp=datetime.now(),
                    data_type=last.data_type,
                )
                refreshed.append(tag)
            else:
                # Jamais vu depuis le démarrage
                unavailable.append(tag)

        if refreshed:
            self._prefetch_count += len(refreshed)
            logger.debug(
                f"[PREFETCH] Refreshed {len(refreshed)}/{len(ML_REQUIRED_TAGS)} "
                f"ML tags: {refreshed}"
            )

        if unavailable:
            logger.debug(
                f"[PREFETCH] {len(unavailable)} tags jamais vus depuis démarrage: "
                f"{unavailable}"
            )

    # =========================================================================
    # CLEANUP
    # =========================================================================

    def cleanup_expired(self) -> None:
        """
        Supprime tags expirés du cache principal.
        Appelé périodiquement depuis main.py.
        _last_known n'est jamais nettoyé — c'est voulu.
        """
        expired_tags = [
            tag for tag, tv in self._cache.items()
            if tv.is_expired()
        ]
        for tag in expired_tags:
            del self._cache[tag]

        if expired_tags:
            logger.debug(
                f"[CACHE CLEANUP] {len(expired_tags)} tag(s) expirés supprimés"
            )

    # =========================================================================
    # STATS
    # =========================================================================

    def get_stats(self) -> dict:
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0
        return {
            "cache_size":       len(self._cache),
            "max_size":         self._max_size,
            "last_known_size":  len(self._last_known),
            "hits":             self._hits,
            "misses":           self._misses,
            "hit_rate":         f"{hit_rate:.1f}%",
            "expirations":      self._expirations,
            "prefetch_total":   self._prefetch_count,
        }


# Instance globale singleton
cache_manager = CacheManager()
