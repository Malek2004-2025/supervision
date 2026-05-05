"""
app/features/tag_history_manager.py

Historique générique par tag PLC — Time Series multi-tags.

Rôle :
    Maintient un buffer glissant horodaté pour n'importe quel tag PLC.
    Calcule régression linéaire, variance, moyenne glissante et z-score
    pour alimenter les scénarios de maintenance prédictive.

Différence avec history_manager.py existant :
    - history_manager gère uniquement la vitesse machine (R00303)
    - tag_history_manager gère n'importe quel tag avec fenêtre configurable
    - Ajoute variance, z-score, moyenne mobile en plus de la pente

Pattern :
    - Singleton global (même pattern que cache_manager, history_manager)
    - Régression recalculée uniquement dans add() — pas à chaque lecture
    - cleanup_expired() appelé périodiquement depuis main.py
    - Fenêtre configurable par tag (en secondes)

Usage depuis un scénario :
    tag_history_manager.add("R00360", value, timestamp, window_seconds=1800)
    stats = tag_history_manager.get_stats_for("R00360")
    stats.slope       # pente °C/seconde
    stats.mean        # moyenne glissante
    stats.variance    # variance
    stats.zscore      # z-score du dernier point
    stats.count       # nombre de points dans la fenêtre
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)

# Fenêtre par défaut si non spécifiée : 30 minutes
DEFAULT_WINDOW_SECONDS = 1800

# Nombre minimum de points pour calculer régression et variance
MIN_POINTS_REGRESSION = 3
MIN_POINTS_STATS = 2

# Limite maximale de points par tag pour éviter croissance mémoire illimitée
MAX_POINTS_PER_TAG = 500


@dataclass
class TagStats:
    """
    Résultat statistique calculé pour un tag sur sa fenêtre glissante.
    Retourné par get_stats_for() — lecture pure, aucun calcul dedans.
    """
    tag: str
    count: int                          # nombre de points dans la fenêtre
    mean: float = 0.0                   # moyenne glissante
    variance: float = 0.0              # variance
    std: float = 0.0                   # écart-type
    slope: float = 0.0                 # pente régression (unité/seconde)
    slope_per_minute: float = 0.0      # pente par minute (plus lisible)
    zscore_last: float = 0.0           # z-score du dernier point
    last_value: Optional[float] = None  # dernière valeur observée
    last_timestamp: Optional[datetime] = None  # timestamp dernier point
    window_seconds: int = DEFAULT_WINDOW_SECONDS
    enough_data: bool = False           # True si assez de points pour stats fiables


@dataclass
class _TagBuffer:
    """
    Buffer interne pour un tag — non exposé à l'extérieur.
    """
    window_seconds: int
    points: List[Tuple[datetime, float]] = field(default_factory=list)

    # Résultats mis en cache — recalculés dans add() uniquement
    cached_slope: float = 0.0
    cached_mean: float = 0.0
    cached_variance: float = 0.0
    cached_std: float = 0.0
    cached_zscore_last: float = 0.0


class TagHistoryManager:
    """
    Gestionnaire d'historique time series pour tous les tags PLC.

    Chaque tag a son propre buffer glissant avec fenêtre configurable.
    Les calculs (pente, variance, z-score) sont mis en cache et
    recalculés uniquement lors de l'ajout d'un nouveau point.

    Thread safety : non — même hypothèse que les autres managers du projet
    (boucle asyncio single-thread).
    """

    def __init__(self):
        # Un buffer par tag : { "R00360": _TagBuffer(...) }
        self._buffers: Dict[str, _TagBuffer] = {}

    # =========================================================================
    # AJOUT DE POINTS
    # =========================================================================

    def add(
        self,
        tag: str,
        value: float,
        timestamp: datetime,
        window_seconds: int = DEFAULT_WINDOW_SECONDS,
    ) -> None:
        """
        Ajoute un point pour un tag et recalcule les statistiques.

        Args:
            tag            : nom du tag PLC (ex: "R00360")
            value          : valeur numérique
            timestamp      : datetime du point
            window_seconds : taille de la fenêtre glissante en secondes.
                             Utilisée uniquement à la création du buffer.
                             Les appels suivants utilisent la fenêtre initiale.
        """
        # Créer le buffer si première fois qu'on voit ce tag
        if tag not in self._buffers:
            self._buffers[tag] = _TagBuffer(window_seconds=window_seconds)
            logger.debug(
                f"[TAG_HISTORY] Nouveau buffer créé : {tag} "
                f"(fenêtre={window_seconds}s)"
            )

        buf = self._buffers[tag]

        # Ajouter le point
        buf.points.append((timestamp, float(value)))

        # Tri chronologique (nécessaire si points arrivent légèrement désordonnés)
        buf.points.sort(key=lambda x: x[0])

        # Nettoyage fenêtre temporelle
        cutoff = timestamp - timedelta(seconds=buf.window_seconds)
        buf.points = [(ts, v) for ts, v in buf.points if ts >= cutoff]

        # Limite nombre de points (protection mémoire)
        if len(buf.points) > MAX_POINTS_PER_TAG:
            buf.points = buf.points[-MAX_POINTS_PER_TAG:]

        # Recalcul statistiques — uniquement ici
        self._recompute(buf)

        logger.debug(
            f"[TAG_HISTORY] {tag} = {value} | "
            f"points={len(buf.points)} | "
            f"slope={buf.cached_slope:.6f}/s | "
            f"mean={buf.cached_mean:.3f} | "
            f"zscore={buf.cached_zscore_last:.2f}"
        )

    # =========================================================================
    # LECTURE DES STATISTIQUES
    # =========================================================================

    def get_stats_for(self, tag: str) -> Optional[TagStats]:
        """
        Retourne les statistiques calculées pour un tag.
        Lecture pure — aucun calcul ici.

        Returns:
            TagStats si le tag a au moins 1 point, None sinon.
        """
        if tag not in self._buffers:
            return None

        buf = self._buffers[tag]

        if not buf.points:
            return None

        last_ts, last_val = buf.points[-1]
        count = len(buf.points)

        return TagStats(
            tag=tag,
            count=count,
            mean=buf.cached_mean,
            variance=buf.cached_variance,
            std=buf.cached_std,
            slope=buf.cached_slope,
            slope_per_minute=buf.cached_slope * 60.0,
            zscore_last=buf.cached_zscore_last,
            last_value=last_val,
            last_timestamp=last_ts,
            window_seconds=buf.window_seconds,
            enough_data=(count >= MIN_POINTS_REGRESSION),
        )

    def get_last_value(self, tag: str) -> Optional[float]:
        """
        Retourne uniquement la dernière valeur connue pour un tag.
        Raccourci rapide sans construire TagStats complet.
        """
        if tag not in self._buffers or not self._buffers[tag].points:
            return None
        return self._buffers[tag].points[-1][1]

    def has_enough_data(self, tag: str, min_points: int = MIN_POINTS_REGRESSION) -> bool:
        """
        Vérifie si un tag a assez de points pour des stats fiables.
        Utilisé dans les scénarios pour éviter les fausses alertes au démarrage.
        """
        if tag not in self._buffers:
            return False
        return len(self._buffers[tag].points) >= min_points

    def get_points(self, tag: str) -> List[Tuple[datetime, float]]:
        """
        Retourne la liste brute des points pour un tag.
        Utile pour des calculs personnalisés dans un scénario.
        """
        if tag not in self._buffers:
            return []
        return list(self._buffers[tag].points)

    # =========================================================================
    # CALCULS INTERNES — recalculés dans add() uniquement
    # =========================================================================

    def _recompute(self, buf: _TagBuffer) -> None:
        """
        Recalcule toutes les statistiques pour un buffer.
        Appelé uniquement depuis add().
        """
        points = buf.points
        n = len(points)

        if n == 0:
            buf.cached_slope = 0.0
            buf.cached_mean = 0.0
            buf.cached_variance = 0.0
            buf.cached_std = 0.0
            buf.cached_zscore_last = 0.0
            return

        values = np.array([v for _, v in points], dtype=float)

        # Moyenne
        buf.cached_mean = float(np.mean(values))

        # Variance et écart-type
        if n >= MIN_POINTS_STATS:
            buf.cached_variance = float(np.var(values, ddof=1))
            buf.cached_std = float(np.std(values, ddof=1))
        else:
            buf.cached_variance = 0.0
            buf.cached_std = 0.0

        # Z-score du dernier point
        if buf.cached_std > 1e-9:
            buf.cached_zscore_last = float(
                (values[-1] - buf.cached_mean) / buf.cached_std
            )
        else:
            buf.cached_zscore_last = 0.0

        # Régression linéaire
        if n >= MIN_POINTS_REGRESSION:
            buf.cached_slope = self._compute_slope(points)
        else:
            buf.cached_slope = 0.0

    def _compute_slope(self, points: List[Tuple[datetime, float]]) -> float:
        """
        Calcule la pente de régression linéaire.
        Unité : valeur / seconde.

        Returns:
            Pente ou 0.0 si calcul impossible.
        """
        try:
            t0 = points[0][0]

            X = np.array([
                (ts - t0).total_seconds()
                for ts, _ in points
            ]).reshape(-1, 1)

            Y = np.array([v for _, v in points], dtype=float)

            model = LinearRegression()
            model.fit(X, Y)

            return float(model.coef_[0])

        except Exception as e:
            logger.error(f"[TAG_HISTORY] Régression échouée : {e}")
            return 0.0

    # =========================================================================
    # CLEANUP
    # =========================================================================

    def cleanup_expired(self, reference_time: Optional[datetime] = None) -> None:
        """
        Nettoyage périodique des points expirés pour tous les tags.
        Appelé depuis main.py à chaque cycle de nettoyage.

        Args:
            reference_time : temps de référence (datetime.now() si None)
        """
        now = reference_time or datetime.now()
        total_removed = 0

        for tag, buf in self._buffers.items():
            cutoff = now - timedelta(seconds=buf.window_seconds)
            before = len(buf.points)
            buf.points = [(ts, v) for ts, v in buf.points if ts >= cutoff]
            removed = before - len(buf.points)

            if removed > 0:
                total_removed += removed
                # Recalcul si on a supprimé des points
                self._recompute(buf)

        if total_removed > 0:
            logger.debug(
                f"[TAG_HISTORY CLEANUP] {total_removed} point(s) expirés "
                f"supprimés sur {len(self._buffers)} tag(s)"
            )

    def clear_tag(self, tag: str) -> None:
        """
        Supprime complètement l'historique d'un tag.
        Utile pour réinitialiser après un changement de format/recette.
        """
        if tag in self._buffers:
            del self._buffers[tag]
            logger.debug(f"[TAG_HISTORY] Buffer supprimé : {tag}")

    # =========================================================================
    # STATS
    # =========================================================================

    def get_stats(self) -> dict:
        """Retourne les statistiques globales du manager."""
        total_points = sum(len(b.points) for b in self._buffers.values())
        return {
            "tags_tracked": len(self._buffers),
            "total_points": total_points,
            "tags": list(self._buffers.keys()),
        }


# Instance globale singleton — même pattern que cache_manager, history_manager
tag_history_manager = TagHistoryManager()